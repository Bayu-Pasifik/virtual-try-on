"""Measure MediaPipe pose / segmenter speed on CPU at 1280x720.

Usage: .venv\\Scripts\\python.exe -m scripts.bench_pose [--camera N] [--frames 150]
Uses live webcam frames when available, otherwise a synthetic frame.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core import paths  # noqa: E402
from app.core.tracking import create_pose, create_segmenter  # noqa: E402


def grab_frames(camera: int, n: int) -> tuple[list[np.ndarray], str]:
    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
    frames: list[np.ndarray] = []
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        for _ in range(n):
            ok, img = cap.read()
            if ok:
                frames.append(img)
    cap.release()
    if frames:
        h, w = frames[0].shape[:2]
        return frames, f"webcam {camera} ({w}x{h})"
    return [np.full((720, 1280, 3), 128, np.uint8)] * n, "synthetic 1280x720"


def bench(task, frames, segment: bool) -> tuple[list[float], int]:
    times, detected = [], 0
    for i, img in enumerate(frames):
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        t0 = time.perf_counter()
        if segment:
            task.segment_for_video(mp_img, i * 33)
        else:
            res = task.detect_for_video(mp_img, i * 33)
            detected += bool(res.pose_landmarks)
        times.append((time.perf_counter() - t0) * 1000)
    return times[5:], detected  # skip warm-up


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--image", help="benchmark on a still image letterboxed to 1280x720")
    args = ap.parse_args()
    paths.init()
    if args.image:
        from app.core.capture import StaticSource
        frames, src = [StaticSource(cv2.imread(args.image)).image] * args.frames, f"image {args.image}"
    else:
        frames, src = grab_frames(args.camera, args.frames)
    print(f"source: {src}, frames: {len(frames)}")
    md = paths.mediapipe_dir()
    for name, factory, seg in (
        ("pose full", lambda: create_pose(md / "pose_landmarker_full.task"), False),
        ("pose lite", lambda: create_pose(md / "pose_landmarker_lite.task"), False),
        ("segmenter multiclass", lambda: create_segmenter(md / "selfie_multiclass_256x256.tflite"), True),
    ):
        task = factory()
        t, det = bench(task, frames, seg)
        task.close()
        mean = statistics.mean(t)
        p95 = sorted(t)[int(len(t) * 0.95)]
        extra = "" if seg else f", pose found {det}/{len(frames)}"
        print(f"{name:22s} mean {mean:6.1f} ms  p95 {p95:6.1f} ms  ~{1000 / mean:5.1f} FPS{extra}")


if __name__ == "__main__":
    main()
