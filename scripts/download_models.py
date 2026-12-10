"""Download MediaPipe model files into <data>/models/mediapipe/.

Usage: .venv/Scripts/python.exe -m scripts.download_models [--force]
(The app also downloads them on first run.)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core import models, paths  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    paths.init()
    for p in models.ensure(ap.parse_args().force, lambda n, a, b: None):
        print(f"ok {p} ({p.stat().st_size // 1024} KB)")
