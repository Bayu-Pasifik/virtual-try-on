"""MediaPipe model files: location, presence check, download (used on first run)."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import httpx

from app.core import paths

BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "pose_landmarker_full.task": f"{BASE}/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "pose_landmarker_lite.task": f"{BASE}/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "selfie_multiclass_256x256.tflite": f"{BASE}/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
}


def missing() -> list[str]:
    d = paths.mediapipe_dir()
    return [n for n in MODELS if not (d / n).is_file() or (d / n).stat().st_size == 0]


def download(url: str, dest: Path, progress: Callable[[int, int], None] | None = None) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(1 << 16):
                f.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
    tmp.replace(dest)


def ensure(force: bool = False, progress: Callable[[str, int, int], None] | None = None) -> list[Path]:
    """Download any missing model; returns all model paths."""
    d = paths.mediapipe_dir()
    out = []
    for name, url in MODELS.items():
        dest = d / name
        if force or name in missing():
            download(url, dest, (lambda a, b, n=name: progress(n, a, b)) if progress else None)
        out.append(dest)
    return out
