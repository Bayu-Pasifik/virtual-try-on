"""Draw synthetic flat-lay garment PNGs with known anchors, for tests and demos.

Usage: .venv\\Scripts\\python.exe -m scripts.make_sample_garment
Writes tests/fixtures/tshirt_flatlay.png (+ .json) and tests/fixtures/flatlay/<kind>.png (+ .json).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

# Wearer's left is image right. Order LS, RS, RH, LH (see app.core.mapping).
KINDS = {
    #             canvas    body x0,x1  top  hem  sleeve: (out_x, down_y, len)  neck w
    "tshirt":     dict(size=(800, 900), body=(215, 585), top=110, hem=860, sleeve="short", neck=70),
    "longsleeve": dict(size=(900, 1000), body=(280, 620), top=120, hem=940, sleeve="long", neck=60),
    "tank":       dict(size=(600, 850), body=(150, 450), top=90, hem=800, sleeve="none", neck=80),
    "oversized":  dict(size=(1000, 900), body=(220, 780), top=120, hem=840, sleeve="short", neck=90),
    "crop":       dict(size=(800, 600), body=(220, 580), top=80, hem=540, sleeve="short", neck=65),
}


def garment_polygon(k: dict) -> tuple[np.ndarray, dict]:
    (bx0, bx1), top, hem, neck = k["body"], k["top"], k["hem"], k["neck"]
    cx = (bx0 + bx1) // 2
    bw = bx1 - bx0
    h = hem - top
    shoulder_drop = int(0.05 * bw)
    neck_l, neck_r = cx - neck, cx + neck
    pts = [[neck_l, top - shoulder_drop], [cx, top - shoulder_drop + 35], [neck_r, top - shoulder_drop]]
    armpit = top + int(0.22 * h)
    if k["sleeve"] == "short":
        right = [[bx1, top], [bx1 + int(0.45 * bw), top + int(0.17 * h)],
                 [bx1 + int(0.30 * bw), top + int(0.31 * h)], [bx1 + 5, armpit]]
    elif k["sleeve"] == "long":
        right = [[bx1, top], [bx1 + int(0.25 * bw), top + int(0.15 * h)],
                 [bx1 + int(0.24 * bw), hem - int(0.05 * h)], [bx1 + int(0.10 * bw), hem - int(0.05 * h)],
                 [bx1 + int(0.06 * bw), armpit + int(0.05 * h)], [bx1 + 2, armpit + int(0.08 * h)]]
    else:  # tank: strap then armhole curve back to body edge
        right = [[cx + neck + 25, top - shoulder_drop], [cx + neck + 25, top + 10],
                 [bx1 - 10, armpit - int(0.05 * h)], [bx1, armpit]]
    left = [[2 * cx - x, y] for x, y in reversed(right)]
    poly = pts + right + [[bx1, hem], [bx0, hem]] + left
    if k["sleeve"] == "none":
        # Tanks have no shoulder seam; the anchor convention is the torso edge at strap height.
        anchors = {"LS": [bx1, top + 10], "RS": [bx0, top + 10]}
    else:
        anchors = {"LS": [bx1, top + int(0.025 * h)], "RS": [bx0, top + int(0.025 * h)]}
    anchors.update({"RH": [bx0, hem], "LH": [bx1, hem]})
    return np.array(poly, np.int32), anchors


def draw(kind: str, color=(60, 60, 200)) -> tuple[np.ndarray, dict]:
    k = KINDS[kind]
    w, h = k["size"]
    poly, anchors = garment_polygon(k)
    img = np.zeros((h, w, 4), np.uint8)
    img[..., :3] = color
    bx0, bx1 = k["body"]
    y = k["top"] + int(0.35 * (k["hem"] - k["top"]))
    cv2.rectangle(img, (bx0, y), (bx1, y + 45), (240, 240, 240, 255), -1)
    cv2.putText(img, "VTO", ((bx0 + bx1) // 2 - 95, y + 160), cv2.FONT_HERSHEY_DUPLEX, 3,
                (255, 255, 255, 255), 6, cv2.LINE_AA)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [poly], 255, cv2.LINE_AA)
    img[..., 3] = mask
    return img, anchors


def write(img: np.ndarray, anchors: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    out.with_suffix(".json").write_text(json.dumps({"anchors": anchors}, indent=2), encoding="utf-8")
    print("wrote", out)


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
    write(*draw("tshirt"), root / "tshirt_flatlay.png")
    colors = [(60, 60, 200), (40, 120, 40), (200, 200, 200), (30, 30, 30), (180, 120, 60)]
    for kind, color in zip(KINDS, colors):
        write(*draw(kind, color), root / "flatlay" / f"{kind}.png")


if __name__ == "__main__":
    main()
