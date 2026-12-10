"""T2.2: one CatVTON HD snapshot on a still photo; prints time and VRAM, saves the result.

Usage: .venv/Scripts/python.exe -m scripts.bench_hd [--person P] [--garment G] [--steps 30] [--with-birefnet]
--with-birefnet keeps BiRefNet loaded in VRAM at the same time (the app's worst case).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.core import paths  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--person", default=str(ROOT / "tests" / "fixtures" / "person_pose.jpg"))
    ap.add_argument("--garment", default="flat_blue_tee_floor.jpg", help="file in data/real_fixtures or a path")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--with-birefnet", action="store_true")
    args = ap.parse_args()
    paths.init()
    import mediapipe as mp
    import torch

    from app.core.tracking import create_segmenter, vision
    from app.garment import ingest
    from app.garment.anchors import detect_pose_image
    from app.garment.cutout import Cutout
    from app.garment.service import prepare
    from app.hd.catvton import CatVTON, upper_body_mask
    from app.hd.service import save_result

    g = Path(args.garment)
    if not g.is_file():
        g = paths.data_dir() / "real_fixtures" / args.garment
    cut = Cutout()
    garment = prepare(ingest.Source("file", value=str(g)), cut).garment
    if not args.with_birefnet:
        cut._birefnet = None
        torch.cuda.empty_cache()
    person = cv2.imread(args.person)
    lms = detect_pose_image(person, paths.mediapipe_dir() / "pose_landmarker_full.task")
    with create_segmenter(paths.mediapipe_dir() / "selfie_multiclass_256x256.tflite", vision.RunningMode.IMAGE) as seg:
        cm = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                  data=cv2.cvtColor(person, cv2.COLOR_BGR2RGB))).category_mask.numpy_view().copy()
    mask = upper_body_mask(cm.reshape(cm.shape[:2]), lms, (person.shape[1], person.shape[0]))

    model = CatVTON()
    t = time.perf_counter()
    model.load()
    load_s = time.perf_counter() - t
    print(f"load {load_s:.1f} s, VRAM after load {torch.cuda.memory_allocated() / 2**30:.2f} GB", flush=True)
    res = model(person, garment, mask, steps=args.steps)          # first run (cudnn autotune)
    res = model(person, garment, mask, steps=args.steps)
    out = save_result(np.hstack([person, res.image]))
    print(f"steps {args.steps}: {res.seconds:.1f} s, peak VRAM {res.peak_vram_gb:.2f} GB "
          f"(birefnet loaded: {args.with_birefnet}) -> {out}")
