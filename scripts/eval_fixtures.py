"""T1.5.7: run the garment pipeline on the 10 real photos and render each onto a test person.

Usage: .venv\\Scripts\\python.exe -m scripts.eval_fixtures [--person tests\\fixtures\\person_pose.jpg]
Writes data/logs/eval_fixtures.png (contact sheet) and prints one line per photo.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core import paths  # noqa: E402
from app.core.renderer import Garment, GarmentRenderer  # noqa: E402
from app.garment import ingest  # noqa: E402
from app.garment.anchors import detect_pose_image  # noqa: E402
from app.garment.cutout import Cutout  # noqa: E402
from app.garment.service import prepare  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def tile(img: np.ndarray, label: str, w: int = 260, h: int = 300) -> np.ndarray:
    if img.shape[2] == 4:
        a = img[..., 3:] / 255.0
        img = (img[..., :3] * a + 235 * (1 - a)).astype(np.uint8)
    s = min(w / img.shape[1], (h - 24) / img.shape[0])
    r = cv2.resize(img, (max(int(img.shape[1] * s), 1), max(int(img.shape[0] * s), 1)))
    out = np.full((h, w, 3), 40, np.uint8)
    y, x = 24 + (h - 24 - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    cv2.putText(out, label, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def torso_crop(frame: np.ndarray, lms: np.ndarray) -> np.ndarray:
    """Crop around shoulders..hips with margin, so the overlay fills the tile."""
    pts = lms[[11, 12, 13, 14, 23, 24], :2]
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    m = 0.25 * max(x1 - x0, y1 - y0)
    h, w = frame.shape[:2]
    return frame[max(int(y0 - m), 0):min(int(y1 + m), h), max(int(x0 - m), 0):min(int(x1 + m), w)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", default=str(ROOT / "tests" / "fixtures" / "person_pose.jpg"))
    args = ap.parse_args()
    paths.init()
    items = json.loads((ROOT / "tests" / "real" / "manifest.json").read_text(encoding="utf-8"))["items"]
    src_dir = paths.data_dir() / "real_fixtures"
    person = cv2.flip(cv2.imread(args.person), 1)  # the app shows a mirrored frame
    lms = detect_pose_image(person, paths.mediapipe_dir() / "pose_landmarker_full.task")
    cutout = Cutout()
    rows, correct = [], 0
    for it in items:
        f = src_dir / f"{it['name']}.jpg"
        try:
            res = prepare(ingest.Source("file", value=str(f)), cutout)
        except Exception as e:
            print(f"{it['name']:24s} FAILED {type(e).__name__}: {e}")
            rows.append([tile(cv2.imread(str(f)), it["name"]), tile(np.zeros((10, 10, 3), np.uint8), "failed"),
                         tile(person, "-")])
            continue
        ok = res.gtype == it["kind"]
        correct += ok
        vis = res.garment.copy()
        for k, (x, y) in res.anchors.items():
            cv2.circle(vis, (int(x), int(y)), max(4, vis.shape[1] // 80), (0, 200, 0, 255), -1)
        r = GarmentRenderer()
        r.set_garment(Garment(res.garment, res.anchors))
        for i in range(12):  # past the fade-in, so the tile shows full opacity
            frame = person.copy()
            r.render(frame, lms, i / 30)
        print(f"{it['name']:24s} expected {it['kind']:7s} got {res.gtype:7s} {'OK ' if ok else 'BAD'} "
              f"{res.backend:16s} {res.seconds:5.2f} s  sleeves {len(r._split.sleeves) if r._split else 0}")
        rows.append([tile(cv2.imread(str(f)), it["name"]),
                     tile(vis, f"{res.gtype} / {res.backend}"),
                     tile(torso_crop(frame, lms), "render")])
    print(f"classification {correct}/{len(items)}")
    sheet = np.vstack([np.hstack(r) for r in rows])
    halves = np.hstack([sheet[:sheet.shape[0] // 2], sheet[sheet.shape[0] // 2:]])
    out = paths.logs_dir() / "eval_fixtures.png"
    cv2.imwrite(str(out), halves)
    print("sheet:", out)


if __name__ == "__main__":
    main()
