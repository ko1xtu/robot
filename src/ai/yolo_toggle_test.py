"""Measure what YOLO costs by running detection on, off, then on again.

Runs three phases: detect -> skip -> detect. In the "off" phase the camera
keeps running but ``Detector.detect()`` is never called.

    python yolo_toggle_test.py
    python yolo_toggle_test.py --camera 1 --seconds 60
    python yolo_toggle_test.py --camera -1              # synthetic frames
    python yolo_toggle_test.py --interval 0             # detect every frame

The output is one line per phase: frames, YOLO runs, average inference time,
CPU usage, and process RSS.
"""

import argparse
import time
from dataclasses import dataclass

import cv2
import numpy as np

from models import Detector


def rss_mb():
    """Current resident memory on Linux, or 0.0 if /proc is unavailable."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


@dataclass
class PhaseStats:
    seconds: float = 0.0
    frames: int = 0
    yolo_runs: int = 0
    yolo_time: float = 0.0
    phone_hits: int = 0
    cpu_seconds: float = 0.0
    rss_mb: float = 0.0


def run_phase(detector, cap, synthetic_frame, seconds, interval, enabled):
    """Run one measurement phase; return its counters."""
    stats = PhaseStats(rss_mb=rss_mb())

    started = time.perf_counter()
    cpu_started = time.process_time()
    next_detect = 0.0

    while time.perf_counter() - started < seconds:
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                break
        else:
            frame = synthetic_frame

        stats.frames += 1
        now = time.perf_counter()
        if now >= next_detect:
            if enabled:
                before = time.perf_counter()
                detector.detect(frame)
                stats.yolo_time += time.perf_counter() - before
                stats.yolo_runs += 1
                if detector.get_phone_confidence() is not None:
                    stats.phone_hits += 1
            # Off phase: skip YOLO entirely.
            next_detect = now + interval if interval > 0 else now

        # Synthetic frames would otherwise spin millions of times per second.
        if cap is None:
            time.sleep(1.0 / 30.0)

    stats.seconds = time.perf_counter() - started
    stats.cpu_seconds = time.process_time() - cpu_started
    stats.rss_mb = rss_mb()
    return stats


def print_phase(name, stats):
    avg_ms = 1000.0 * stats.yolo_time / stats.yolo_runs if stats.yolo_runs else 0.0
    cpu_pct = 100.0 * stats.cpu_seconds / stats.seconds if stats.seconds else 0.0
    print(
        f"{name:<13} {stats.seconds:5.1f}s  "
        f"frames={stats.frames:<5d}  yolo={stats.yolo_runs:<4d}  "
        f"avg={avg_ms:6.1f}ms  phone_hits={stats.phone_hits:<3d}  "
        f"cpu={cpu_pct:5.1f}%  rss={stats.rss_mb:6.0f}MB",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description="YOLO on/off/on benchmark")
    p.add_argument("--camera", type=int, default=0,
                   help="camera index, or -1 for synthetic frames")
    p.add_argument("--seconds", type=float, default=60.0,
                   help="duration of each phase (default: 60)")
    p.add_argument("--interval", type=float, default=5.0,
                   help="seconds between YOLO runs; 0 = every frame (default: 5)")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    args = p.parse_args()

    cap = None
    frame = None
    if args.camera >= 0:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            cap.release()
            cap = None
            print(f"camera {args.camera}: unavailable, using synthetic frames",
                  flush=True)
    if cap is None:
        frame = np.zeros((args.height, args.width, 3), dtype=np.uint8)
        cv2.putText(frame, "synthetic", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    detector = Detector()
    try:
        print(f"camera={'off' if cap is None else args.camera}  "
              f"phase={args.seconds:g}s  interval={args.interval:g}s  "
              f"rss_start={rss_mb():.0f}MB",
              flush=True)

        # First inference includes kernel/allocator setup; keep it out of ON #1.
        warmup = np.zeros((args.height, args.width, 3), dtype=np.uint8)
        before = time.perf_counter()
        detector.detect(warmup)
        warmup_ms = 1000.0 * (time.perf_counter() - before)
        print(f"warmup        {warmup_ms:6.1f}ms", flush=True)

        on1 = run_phase(detector, cap, frame, args.seconds, args.interval, True)
        print_phase("YOLO ON #1", on1)

        off = run_phase(detector, cap, frame, args.seconds, args.interval, False)
        print_phase("YOLO OFF", off)

        on2 = run_phase(detector, cap, frame, args.seconds, args.interval, True)
        print_phase("YOLO ON #2", on2)
    finally:
        if cap is not None:
            cap.release()


if __name__ == "__main__":
    main()
