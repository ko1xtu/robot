"""Minimal whisper test: whisper-small (fp32) + silero VAD trim.

Modes:
  (default) chunk processing: fixed 2 s windows, transcribed as they fill
  --window  sliding window: last 9 s transcribed every 3 s (kev-listen style)

Both modes: silero VAD trims non-speech out of the audio before whisper sees it,
transcribe runs first, translate only when the source language isn't English.
Prints source + English. Ctrl+C to quit.

Run:  venv/bin/python whisper_test.py [--window]
"""

import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np
import pyaudio
import torch
torch.set_num_threads(4)

import onnxruntime as ort
from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
from transformers import AutoProcessor
from silero_vad import load_silero_vad, get_speech_timestamps


SAMPLE_RATE = 16000
CHUNK = 512                 # samples per PyAudio read (~32 ms)
CHUNK_SECONDS = 9          # chunk mode: fixed 9 s windows, no overlap
WINDOW_SECONDS = 9          # window mode: seconds of audio per transcription
HOP_SECONDS = 3             # window mode: fresh transcription every 3 s
MIN_SPEECH_SECONDS = 0.5    # windows where silero finds less speech are skipped
MAX_NEW_TOKENS = 128

_HERE = Path(__file__).resolve().parent
MODEL_DIR = _HERE / "whisper-small-fp16"    # fp16: half of fp32's size, identical transcripts, faster on CUDA

# onnxruntime-gpu needs the CUDA 13 libraries from the venv's nvidia-* wheels.
if "CUDAExecutionProvider" in ort.get_available_providers():
    ort.preload_dlls()


def _pick_provider():
    available = ort.get_available_providers()
    for provider in ("CUDAExecutionProvider", "CPUExecutionProvider"):
        if provider in available:
            return provider
    return available[0]


session_options = ort.SessionOptions()
session_options.log_severity_level = 3      # errors only; hide EP fallback noise
model = ORTModelForSpeechSeq2Seq.from_pretrained(
    str(MODEL_DIR),
    subfolder="onnx",
    export=False,
    local_files_only=True,                  # model is shipped in ./whisper-small-fp32
    provider=_pick_provider(),
    session_options=session_options,
    use_io_binding=False,
)
device = model.device                       # cuda:0 when the CUDA EP is picked
processor = AutoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True)
vad_model = load_silero_vad()


def _detect_language(features):
    lang_id = int(model.detect_language(features)[0])
    return processor.tokenizer.decode([lang_id], skip_special_tokens=False)   # '<|uk|>' style


def _generate(features, task):
    """One whisper decode pass; every window is independent (no text carryover)."""
    generated = model.generate(
        features,
        task=task,
        num_beams=1,
        max_new_tokens=MAX_NEW_TOKENS,
    )
    return processor.batch_decode(generated, skip_special_tokens=True)[0].strip()


def process_window(audio_f32: np.ndarray):
    """(language, source text, english) for one window, or None when there's no speech.

    silero trims non-speech out of the audio first (the vad_filter=True equivalent).
    """
    timestamps = get_speech_timestamps(
        torch.from_numpy(audio_f32), vad_model, sampling_rate=SAMPLE_RATE
    )
    if not timestamps:
        return None                             # pure silence/noise in this window
    speech = np.concatenate([audio_f32[t["start"]:t["end"]] for t in timestamps])
    if speech.size < SAMPLE_RATE * MIN_SPEECH_SECONDS:
        return None                             # not enough speech to bother whisper

    features = processor(speech, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
    features = features.to(device)
    language = _detect_language(features)

    source_text = _generate(features, "transcribe")
    if not source_text:
        return None
    if language == "<|en|>":
        return "en", source_text, source_text

    en_text = _generate(features, "translate")
    if not en_text:
        return None
    return language, source_text, en_text


def _print_result(result):
    language, source, en = result
    language = language.strip("<|>")
    if language == "en" or not source or source == en:
        print(f"  en: {en}", flush=True)
    else:
        print(f"  {language}: {source}", flush=True)
        print(f"  en: {en}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", action="store_true",
                        help="sliding 9 s/3 s window instead of fixed 2 s chunks")
    args = parser.parse_args()
    mode = "sliding window" if args.window else f"{CHUNK_SECONDS}s chunks"

    p = pyaudio.PyAudio()
    stream = p.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=SAMPLE_RATE,
        input=True,
        frames_per_buffer=CHUNK,
    )
    print(f"listening ({mode}, silero-trimmed, gated, Ctrl+C to quit) ...")
    ring = deque(maxlen=WINDOW_SECONDS)
    partial, filled = [], 0
    last_run = 0.0
    try:
        while True:
            raw = stream.read(CHUNK, exception_on_overflow=False)
            partial.append(raw)
            filled += len(raw)

            if args.window:
                if filled >= SAMPLE_RATE * 2:   # one full second of s16le bytes
                    ring.append(b"".join(partial))
                    partial, filled = [], 0
                if len(ring) < WINDOW_SECONDS or time.time() - last_run < HOP_SECONDS:
                    continue
                last_run = time.time()
                window = b"".join(ring)
            else:
                if filled < SAMPLE_RATE * CHUNK_SECONDS:
                    continue
                window = b"".join(partial)
                partial, filled = [], 0

            audio = np.frombuffer(window, dtype=np.int16).astype(np.float32) / 32768.0
            result = process_window(audio)
            if result:
                _print_result(result)
    except KeyboardInterrupt:
        pass
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()
        print("done")


if __name__ == "__main__":
    main()
