"""Download MediaPipe model files into <data>/models/mediapipe/.

Usage: .venv\\Scripts\\python.exe -m scripts.download_models [--force]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core import paths  # noqa: E402

BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "pose_landmarker_full.task": f"{BASE}/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "pose_landmarker_lite.task": f"{BASE}/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "selfie_multiclass_256x256.tflite": f"{BASE}/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
}


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(1 << 16):
                f.write(chunk)
    tmp.replace(dest)


def ensure_models(force: bool = False) -> list[Path]:
    paths.init()
    out_dir = paths.mediapipe_dir()
    result = []
    for name, url in MODELS.items():
        dest = out_dir / name
        if force or not dest.is_file() or dest.stat().st_size == 0:
            print(f"download {name} ...", flush=True)
            download(url, dest)
        print(f"ok {dest} ({dest.stat().st_size // 1024} KB)")
        result.append(dest)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ensure_models(ap.parse_args().force)
