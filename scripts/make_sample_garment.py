"""Draw a synthetic flat-lay T-shirt PNG (with known anchors) for tests and demos.

Usage: .venv\\Scripts\\python.exe -m scripts.make_sample_garment [out.png]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

W, H = 800, 900
# Wearer's left is image right. Order LS, RS, RH, LH (see app.core.mapping).
ANCHORS = {"LS": [585, 130], "RS": [215, 130], "RH": [225, 860], "LH": [575, 860]}


def draw_tshirt(color=(60, 60, 200)) -> np.ndarray:
    """BGRA image of a short-sleeve T-shirt on a transparent background."""
    img = np.zeros((H, W, 4), np.uint8)
    body = np.array([
        [330, 70], [360, 95], [400, 105], [440, 95], [470, 70],   # neckline
        [585, 110], [760, 250], [700, 360], [590, 300],           # left sleeve (image right)
        [575, 860], [225, 860],                                   # hem
        [210, 300], [100, 360], [40, 250], [215, 110],            # right sleeve (image left)
    ], np.int32)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [body], 255, cv2.LINE_AA)
    img[..., :3] = color
    # chest stripe + collar so orientation and warping are visible
    cv2.rectangle(img, (215, 380), (585, 430), (240, 240, 240, 255), -1)
    cv2.putText(img, "VTO", (330, 560), cv2.FONT_HERSHEY_DUPLEX, 3, (255, 255, 255, 255), 6, cv2.LINE_AA)
    cv2.polylines(img, [body[:5]], False, (30, 30, 120, 255), 10, cv2.LINE_AA)
    img[..., 3] = mask
    return img


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tests/fixtures/tshirt_flatlay.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), draw_tshirt())
    out.with_suffix(".json").write_text(json.dumps({"anchors": ANCHORS}, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
