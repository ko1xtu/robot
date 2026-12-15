import gc
import json
import os
import queue
import subprocess
import sys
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

# The question kev-0.5b answers about every utterance — edit freely.
# Tuned for the 0.5B model: one short instruction, terse non-overlapping criteria.
# Measured on a 22-utterance battery: 20/22 (the previous prose version: 16/20).
KEV_QUESTION = {
    "type": "choice",
    "instructions": "Classify this sentence said at work.",
    "criteria": {
        "productive": (
            "work talk: tasks, code, bugs, plans, deadlines, meetings, reports; "
            "math, studying, science"
        ),
        "unproductive": (
            "gossip like 'did you hear about Anna and her boyfriend', stories about "
            "people's lives, vacations, chatted for hours, wasting time, slacking off, "
            "complaining, venting"
        ),
        "neutral": (
            "greetings, short questions like 'how was your weekend', quick replies "
            "like 'ok', 'yeah, I saw it', 'I'm gonna go eat', 'oh hi Samantha', "
            "incoherent lines"
        ),
    },
}
KEV_QUESTION_ID = "productivity"
KEV_RECYCLE_ASKS = 360      # restart the worker about hourly (1 utterance per 10 s chunk),
                            # which resets torch's allocator before fragmentation can creep

# kev-0.5b needs its own interpreter (Python 3.13 + torch 2.8 + transformers 5.x
# in kev-source/.venv); kev_use execv's the process onto that venv when imported,
# so the app cannot call it in-process. The worker is therefore a child process
# running this script with `python -c`: one JSON object per line on stdin
# (`{"content": ...}`), one per line on stdout (`{"label": ...}`).
KEV_WORKER_SRC = r'''
import json, os, signal, sys
import torch
import kev_use

question = json.loads(os.environ["KEV_QUESTION"])
qid = os.environ["KEV_QUESTION_ID"]
# fp16 on CUDA: same 20/22 on the sanity battery as fp32, ~1.3 GB instead of ~2.3 GB,
# ~10 ms per utterance. CPU falls back to fp32 so this still runs without a GPU.
device = "cuda" if torch.cuda.is_available() else "cpu"
kev = kev_use.load(device=device, dtype="fp16" if device == "cuda" else "fp32")
# The parent owns shutdown (it closes stdin). Ignore Ctrl+C here so a terminal
# interrupt does not print a KeyboardInterrupt traceback from this worker.
signal.signal(signal.SIGINT, signal.SIG_IGN)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    if line in ('"quit"', "quit"):
        break
    try:
        msg = json.loads(line)
    except json.JSONDecodeError as e:
        print(json.dumps({"error": f"bad request: {e}"}), flush=True)
        continue
    content = msg.get("content")
    if not content:
        print(json.dumps({"error": "empty content"}), flush=True)
        continue
    try:
        a = kev.ask(content, {qid: question})[qid]
        print(json.dumps({"label": str(a.result),
                          "confidence": a.confidence,
                          "probabilities": a.probabilities}), flush=True)
    except Exception as e:   # keep the loop alive, the caller decides what to do
        print(json.dumps({"error": repr(e)}), flush=True)
'''


class Detector:
    """Loads an ONNX model. Two separate entry points: confidence & annotated frame."""

    def __init__(self, onnx_path=None, conf=0.25):
        self.model = YOLO(str(onnx_path or _HERE / "yolo26n.onnx"))
        self.conf = conf
        self._last_result = None       # cache so we don't run inference twice per frame
        self._lock = threading.Lock()  # detect() may run in a worker thread
        self._device = (
            "cuda:0" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
        )

    def detect(self, frame):
        """Runs inference once and caches it. Fixed 640x640 input, so no arena pulses."""
        result = self.model.predict(
            frame, conf=self.conf, verbose=False, device=self._device
        )[0]
        with self._lock:
            self._last_result = result

    def annotate(self, frame):
        """Draws the last detection onto a live frame without re-running the model."""
        with self._lock:
            result = self._last_result
        if result is None:
            return frame
        return result.plot(img=frame.copy())

    def get_phone_confidence(self):
        """Extracts highest confidence for class 67 only, or None."""
        with self._lock:
            result = self._last_result
        if result is None:
            return None
        phone_conf = None
        for cls_id, conf in zip(result.boxes.cls.tolist(),
                                result.boxes.conf.tolist()):
            if int(cls_id) == 67 and (phone_conf is None or conf > phone_conf):
                phone_conf = conf
        return phone_conf

    def get_annotated_frame(self):
        """Returns the BGR frame with YOLO boxes drawn."""
        with self._lock:
            result = self._last_result
        return result.plot() if result is not None else None


SAMPLE_RATE = 16000
CHUNK = 512                 # samples per PyAudio read (~32 ms)
CHUNK_SECONDS = 10          # fixed 10 s chunks, no overlap
MIN_SPEECH_SECONDS = 0.5    # chunks where silero finds less speech than this are skipped
MAX_NEW_TOKENS = 128

# whisper runs as three ORT sessions (encoder, decoder, decoder_with_past), each
# with its own CUDA arena. ORT's default kNextPowerOfTwo growth made those arenas
# balloon to ~2.5 GB during a single decode; a per-session cap with exact-size
# growth keeps all three near their weights (~730 MB total) instead. 640 MB was
# too tight: a 128-token decode could hit the cap by a few hundred KB and fail
# with a bfc_arena "Available memory is smaller than requested" error.
WHISPER_GPU_LIMIT_MB = 1024


def _is_gpu_oom(exc):
    """True for ONNX Runtime CUDA allocation failures (not for other errors)."""
    text = str(exc).lower()
    return ("bfc_arena" in text or "available memory" in text
            or "out of memory" in text or "cuda failure" in text)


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
        self._model_dir = Path(model_dir) if model_dir else _HERE / "whisper-small-fp16"
        self._processor = AutoProcessor.from_pretrained(
            str(self._model_dir), local_files_only=True
        )

        self._provider = _pick_provider(provider)
        try:
            self._whisper = self._load_whisper(self._provider)
        except Exception as exc:
            # A busy GPU can also fail while the sessions are being created.
            if self._provider != "CUDAExecutionProvider" or not _is_gpu_oom(exc):
                raise
            print(f"whisper: GPU load failed ({exc}); falling back to CPU",
                  file=sys.stderr, flush=True)
            self._provider = "CPUExecutionProvider"
            self._whisper = self._load_whisper(self._provider)

        # Everything runs on the provider's device (cuda:0 when the CUDA EP is picked):
        # inputs are moved onto that device before generate, so the whole decode loop,
        # logits processors included, works with CUDA tensors.
        self._device = self._whisper.device

        # silero VAD trims non-speech out of each window (kev-listen's vad_filter=True).
        # It stays on CPU on purpose: ~0.3 GB of host RAM and zero VRAM.
        self._vad_model = load_silero_vad()

        # capture thread and asr thread are separate, so audio keeps flowing while
        # whisper thinks: capture queues full 9 s chunks, asr drains them.
        self._running = False
        self._queue = queue.Queue(maxsize=4)        # filled 9 s chunks
        self._capture_thread = None
        self._thread = None

    def _load_whisper(self, provider):
        # Whisper runs through ONNX Runtime instead of faster-whisper/ctranslate2.
        session_options = ort.SessionOptions()
        session_options.log_severity_level = 3      # errors only; hide EP fallback noise
        provider_options = {}
        if provider == "CUDAExecutionProvider":
            # Cap each session's arena and grow it exactly as requested (the default
            # doubles on every extension, which is what made GPU use pulse up to ~2.5 GB).
            provider_options = {
                "gpu_mem_limit": WHISPER_GPU_LIMIT_MB * 1024 * 1024,
                "arena_extend_strategy": "kSameAsRequested",
            }
        return ORTModelForSpeechSeq2Seq.from_pretrained(
            str(self._model_dir),
            subfolder="onnx",
            export=False,
            local_files_only=True,                  # model is shipped in ./whisper-small-fp16
            provider=provider,
            provider_options=provider_options,
            session_options=session_options,
            use_io_binding=False,
        )

    def _fallback_to_cpu(self, exc):
        """Reload whisper on CPU after the CUDA arena runs out of memory."""
        if self._provider != "CUDAExecutionProvider":
            raise exc
        print(f"whisper: GPU decode failed ({exc}); falling back to CPU",
              file=sys.stderr, flush=True)
        old, self._whisper = self._whisper, None
        del old
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._provider = "CPUExecutionProvider"
        self._whisper = self._load_whisper(self._provider)
        self._device = self._whisper.device

    def _capture_loop(self):
        p = pyaudio.PyAudio()
        try:
            stream = p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK,
            )
        except Exception as e:
            p.terminate()
            print(f"microphone unavailable: {e}", flush=True)
            self._running = False
            return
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
        except Exception as e:
            print(f"audio capture stopped: {e}", flush=True)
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
            try:
                result = self._process_window(chunk)
            except Exception as exc:
                # Never let one bad window kill the ASR thread (the GUI would
                # silently stop receiving transcriptions).
                print(f"transcription failed: {exc}", file=sys.stderr, flush=True)
                continue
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
        ).input_features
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
        for attempt in range(2):
            try:
                generated = self._whisper.generate(
                    features.to(self._device),
                    task=task,
                    num_beams=1,
                    max_new_tokens=MAX_NEW_TOKENS,
                )
                break
            except Exception as exc:
                # The CUDA arena can still run dry (other models share the GPU).
                # Switch to CPU once and retry the same window instead of killing
                # the ASR thread.
                if attempt or not _is_gpu_oom(exc):
                    raise
                self._fallback_to_cpu(exc)
        return self._processor.batch_decode(generated, skip_special_tokens=True)[0].strip()

    def _detect_language(self, features):
        """Whisper language detection: one decoder pass, argmax over lang tokens."""
        for attempt in range(2):
            try:
                lang_id = int(
                    self._whisper.detect_language(features.to(self._device))[0]
                )
                return self._processor.tokenizer.decode(
                    [lang_id], skip_special_tokens=False
                )
            except Exception as exc:
                if attempt or not _is_gpu_oom(exc):
                    raise
                self._fallback_to_cpu(exc)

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
        # kev-0.5b runs in its own interpreter (KEV_WORKER_SRC below, pipes, no server).
        self._proc = None
        self._asks = 0                 # replies since this worker was spawned
        self._queue = queue.Queue()
        self._running = False
        self._thread = None

    def _spawn(self):
        # kev needs its own interpreter (Python 3.13, torch 2.8, transformers 5.x);
        # importing kev_use from the app's interpreter execv's onto that venv, so
        # the worker is a subprocess running the embedded script below.
        kev_python = _HERE / "kev-source" / ".venv" / "bin" / "python"
        self._proc = subprocess.Popen(
            [str(kev_python), "-c", KEV_WORKER_SRC],
            cwd=_HERE,
            env={**os.environ,
                 "KEV_QUESTION": json.dumps(KEV_QUESTION),
                 "KEV_QUESTION_ID": KEV_QUESTION_ID},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,             # line-buffered both ways
        )
        self._asks = 0

    def _stop_proc(self):
        """Gracefully retires the worker; the next ask spawns a fresh one."""
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()          # EOF -> worker's stdin loop ends
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=3)
            except Exception:
                pass
        finally:
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass

    def ask(self, text):
        """Ask the local kev-0.5b model about the utterance.

        Returns the worker's reply: {"label", "confidence", "probabilities"} or
        {} if the worker failed (the transcription is still shown, just unlabelled).
        """
        # Long runs: recycle before torch's caching allocator can fragment. Because the
        # model lives in a subprocess, this is a clean restart with no leftovers.
        if (self._proc is not None and self._proc.poll() is None
                and self._asks >= KEV_RECYCLE_ASKS):
            self._stop_proc()
        if self._proc is None or self._proc.poll() is not None:
            self._spawn()
        try:
            self._proc.stdin.write(json.dumps({"content": text}) + "\n")
            self._proc.stdin.flush()
            reply = json.loads(self._proc.stdout.readline())
        except Exception:
            self._stop_proc()          # worker wedged or died; respawn next time
            return {}
        self._asks += 1
        return reply

    def _run(self):
        while self._running or not self._queue.empty():
            try:
                text = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            reply = self.ask(text)
            self.label_ready.emit(text, str(reply.get("label", "")))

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
        self._stop_proc()
