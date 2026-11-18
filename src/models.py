import json
import os
import queue
import subprocess
import threading

# Everything must run locally: forbid Hugging Face hub traffic.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from pathlib import Path

import numpy as np
import pyaudio
import torch
torch.set_num_threads(4)      # stop torch CPU ops (mel STFT, generate bookkeeping) from saturating every core
from PyQt6.QtCore import QObject, pyqtSignal
from ultralytics import YOLO
from silero_vad import load_silero_vad, get_speech_timestamps

import onnxruntime as ort
from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
from transformers import AutoProcessor

_HERE = Path(__file__).resolve().parent

# onnxruntime-gpu needs the CUDA 13 libraries shipped by the venv's nvidia-* wheels.
# Torch loads most of them, but e.g. libcurand is only pulled in by this call.
if "CUDAExecutionProvider" in ort.get_available_providers():
    ort.preload_dlls()

KEV_WORKER = _HERE / "kev_worker.py"


class Detector:
    """Loads an ONNX model. Two separate entry points: confidence & annotated frame."""

    def __init__(self, onnx_path=None, conf=0.25):
        self.model = YOLO(str(onnx_path or _HERE / "yolo26n.onnx"))
        self.conf = conf
        self._last_result = None       # cache so we don't run inference twice per frame

    def detect(self, frame):
        """Runs inference once and caches it for both getters."""
        self._last_result = self.model.predict(frame, conf=self.conf, verbose=False)[0]

    def get_phone_confidence(self):
        """Extracts highest confidence for class 67 only, or None."""
        if self._last_result is None:
            return None
        phone_conf = None
        for cls_id, conf in zip(self._last_result.boxes.cls.tolist(),
                                self._last_result.boxes.conf.tolist()):
            if int(cls_id) == 67 and (phone_conf is None or conf > phone_conf):
                phone_conf = conf
        return phone_conf

    def get_annotated_frame(self):
        """Returns the BGR frame with YOLO boxes drawn."""
        return self._last_result.plot() if self._last_result is not None else None


SAMPLE_RATE = 16000
CHUNK = 512                 # samples per PyAudio read (~32 ms)
CHUNK_SECONDS = 9           # fixed 9 s chunks, no overlap
MIN_SPEECH_SECONDS = 0.5    # chunks where silero finds less speech than this are skipped
MAX_NEW_TOKENS = 128


def _pick_provider(preferred=None):
    available = ort.get_available_providers()
    candidates = [preferred] if preferred else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    for provider in candidates:
        if provider in available:
            return provider
    return available[0]


class AudioPipeline(QObject):
    text_ready = pyqtSignal(str, str, str)  # (language, source text, english), worker thread

    def __init__(self, model_dir=None, provider=None):
        super().__init__()
        model_dir = Path(model_dir) if model_dir else _HERE / "whisper-small-fp16"

        # Whisper runs through ONNX Runtime instead of faster-whisper/ctranslate2.
        session_options = ort.SessionOptions()
        session_options.log_severity_level = 3      # errors only; hide EP fallback noise
        self._whisper = ORTModelForSpeechSeq2Seq.from_pretrained(
            str(model_dir),
            subfolder="onnx",
            export=False,
            local_files_only=True,                  # model is shipped in ./whisper-small-fp16
            provider=_pick_provider(provider),
            session_options=session_options,
            use_io_binding=False,
        )
        # Everything runs on the provider's device (cuda:0 when the CUDA EP is picked):
        # inputs are moved onto that device before generate, so the whole decode loop,
        # logits processors included, works with CUDA tensors.
        self._device = self._whisper.device
        self._processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)

        # silero VAD trims non-speech out of each window (kev-listen's vad_filter=True)
        self._vad_model = load_silero_vad()

        # capture thread and asr thread are separate, so audio keeps flowing while
        # whisper thinks: capture queues full 9 s chunks, asr drains them.
        self._running = False
        self._queue = queue.Queue(maxsize=4)        # filled 9 s chunks
        self._capture_thread = None
        self._thread = None

    def _capture_loop(self):
        p = pyaudio.PyAudio()
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK,
        )
        partial, filled = [], 0
        try:
            while self._running:
                raw = stream.read(CHUNK, exception_on_overflow=False)
                partial.append(raw)
                filled += len(raw)
                if filled >= SAMPLE_RATE * CHUNK_SECONDS:
                    chunk, partial, filled = b"".join(partial), [], 0
                    try:
                        self._queue.put_nowait(chunk)
                    except queue.Full:
                        # transcription fell behind: drop the oldest chunk, keep recent
                        try:
                            self._queue.get_nowait()
                        except queue.Empty:
                            pass
                        self._queue.put_nowait(chunk)
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()

    def _asr_loop(self):
        while self._running:
            try:
                chunk = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if not self._running:
                break
            result = self._process_window(chunk)
            if result:
                self.text_ready.emit(*result)

    def _process_window(self, raw: bytes):
        """One window: silero trims non-speech, whisper transcribes + translates.

        Same recipe as whisper_test.py / kev-listen (vad_filter=True,
        condition_on_previous_text=False, transcribe first / translate only non-en).
        """
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        timestamps = get_speech_timestamps(
            torch.from_numpy(audio), self._vad_model, sampling_rate=SAMPLE_RATE
        )
        if not timestamps:
            return None                             # pure silence/noise in this window
        speech = np.concatenate([audio[t["start"]:t["end"]] for t in timestamps])
        if speech.size < SAMPLE_RATE * MIN_SPEECH_SECONDS:
            return None                             # not enough speech to bother whisper

        features = self._processor(
            speech, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features.to(self._device)
        language = self._detect_language(features)          # e.g. '<|uk|>'

        source_text = self._generate(features, "transcribe")
        if not source_text:
            return None
        if language == "<|en|>":
            return "en", source_text, source_text
        en_text = self._generate(features, "translate")
        if not en_text:
            return None
        return language, source_text, en_text

    def _generate(self, features, task):
        """One whisper decode pass; every window is independent (no text carryover)."""
        generated = self._whisper.generate(
            features,
            task=task,
            num_beams=1,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        return self._processor.batch_decode(generated, skip_special_tokens=True)[0].strip()

    def _detect_language(self, features):
        """Whisper language detection: one decoder pass, argmax over lang tokens."""
        lang_id = int(self._whisper.detect_language(features)[0])
        return self._processor.tokenizer.decode([lang_id], skip_special_tokens=False)

    def start(self):
        if self._running:
            return
        self._running = True
        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread = threading.Thread(target=self._asr_loop, daemon=True)
        self._capture_thread.start()
        self._thread.start()

    def stop(self):
        self._running = False


class KevClassifier(QObject):
    """Labels transcribed utterances with the local kev-0.5b model.

    Decoupled from the audio pipeline: callers feed transcriptions into submit(),
    a worker thread drains the queue through the kev subprocess, and label_ready
    carries (text, label) back to the GUI thread.
    """

    label_ready = pyqtSignal(str, str)    # (text, label), emitted from the worker thread

    def __init__(self):
        super().__init__()
        # kev-0.5b runs in its own interpreter (src/kev_worker.py over pipes, no server).
        self._proc = None
        self._queue = queue.Queue()
        self._running = False
        self._thread = None

    def _ask_kev(self, text):
        """Ask the local kev-0.5b model whether the utterance is productive, unproductive or neutral."""
        if self._proc is None or self._proc.poll() is not None:
            # kev needs its own interpreter (Python 3.13, torch 2.8, transformers 5.x);
            # importing kev_use from anything else execv's the process away.
            kev_python = _HERE / "kev-source" / ".venv" / "bin" / "python"
            self._proc = subprocess.Popen(
                [str(kev_python), str(KEV_WORKER)],
                cwd=_HERE,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,             # line-buffered both ways
            )
        try:
            self._proc.stdin.write(json.dumps({"content": text}) + "\n")
            self._proc.stdin.flush()
            reply = json.loads(self._proc.stdout.readline())
        except Exception:
            self._proc.kill()          # worker wedged or died; respawn next time
            self._proc = None
            return ""                  # transcription still shown, just unlabelled
        return str(reply.get("label", ""))

    def _run(self):
        while self._running or not self._queue.empty():
            try:
                text = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            self.label_ready.emit(text, self._ask_kev(text))

    def submit(self, text):
        """Queue a transcription for labelling; labels arrive via label_ready."""
        self._queue.put(text)

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass
            self._proc = None
