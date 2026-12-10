"""Measure per-frame render cost (warp + blend + occlusion, QImage conversion) at 1280x720.

Usage: .venv\\Scripts\\python.exe -m scripts.bench_render
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core import paths  # noqa: E402
from app.core.renderer import GarmentRenderer  # noqa: E402
from app.ui.main_window import load_garment_file  # noqa: E402
from app.ui.video_view import bgr_to_qimage  # noqa: E402

FIXTURE = paths.app_root() / "tests" / "fixtures" / "tshirt_flatlay.png"


def body(scale: float) -> np.ndarray:
    """Torso centred in a 1280x720 frame; scale 1.0 = shoulders 240 px apart."""
    lms = np.zeros((33, 4), np.float32)
    lms[:, 3] = 1.0
    c = np.array([640, 380])
    for i, (x, y) in {11: (120, -150), 12: (-120, -150), 23: (100, 160), 24: (-100, 160),
                      13: (60, -40), 15: (-40, 40), 14: (-150, 0), 16: (-180, 120)}.items():
        lms[i, :2] = c + np.array([x, y]) * scale
    return lms


def run(scale: float, occlusion: bool, n: int = 200) -> tuple[float, float]:
    r = GarmentRenderer()
    r.set_garment(load_garment_file(str(FIXTURE)))
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (720, 1280, 3), np.uint8)
    mask = rng.choice(np.array([0, 2, 4], np.uint8), (216, 384))
    lms = body(scale)
    rt, qt = [], []
    for i in range(n):
        frame = base.copy()
        t0 = time.perf_counter()
        r.render(frame, lms, i / 30, mask if occlusion else None)
        t1 = time.perf_counter()
        bgr_to_qimage(frame)
        t2 = time.perf_counter()
        rt.append((t1 - t0) * 1000)
        qt.append((t2 - t1) * 1000)
    return statistics.mean(rt[10:]), statistics.mean(qt[10:])


def main() -> None:
    for scale in (0.6, 1.0, 1.5):
        for occ in (False, True):
            r, q = run(scale, occ)
            print(f"torso scale {scale:3.1f} occlusion {str(occ):5s}  render {r:5.2f} ms  qimage {q:5.2f} ms")


if __name__ == "__main__":
    main()
