"""Arm/hand occlusion: redraw skin pixels near the arms on top of the garment.

All work happens inside the garment ROI with uint8 masks to stay within the frame budget.
"""
from __future__ import annotations

import cv2
import numpy as np

from app.core.mapping import L_ELBOW, L_WRIST, R_ELBOW, R_WRIST

SEG_BODY_SKIN = 2
HAND_POINTS = {L_WRIST: (17, 19, 21), R_WRIST: (18, 20, 22)}  # pinky, index, thumb

Roi = tuple[int, int, int, int]  # x0, y0, x1, y1


def arm_region(lms: np.ndarray, size: tuple[int, int], radius: float,
               min_vis: float = 0.5, offset: tuple[int, int] = (0, 0)) -> np.ndarray:
    """uint8 mask (h, w) of capsules around forearms and hands; offset = ROI origin."""
    w, h = size
    ox, oy = offset
    region = np.zeros((h, w), np.uint8)
    r = max(int(radius), 1)

    def pt(i):
        return int(lms[i, 0]) - ox, int(lms[i, 1]) - oy

    for elbow, wrist in ((L_ELBOW, L_WRIST), (R_ELBOW, R_WRIST)):
        pts = [i for i in (elbow, wrist, *HAND_POINTS[wrist]) if lms[i, 3] >= min_vis]
        for i in pts:
            cv2.circle(region, pt(i), r, 255, -1)
        if elbow in pts and wrist in pts:
            cv2.line(region, pt(elbow), pt(wrist), 255, 2 * r)
    return region


def occlusion_alpha(category_mask: np.ndarray, lms: np.ndarray, size: tuple[int, int],
                    torso_h: float, radius_frac: float = 0.15, blur: int = 7,
                    roi: Roi | None = None) -> np.ndarray:
    """uint8 alpha for roi (default: whole frame); 255 where the real frame covers the garment."""
    w, h = size
    x0, y0, x1, y1 = roi or (0, 0, w, h)
    mh, mw = category_mask.shape[:2]
    # Nearest-neighbour lookup of only the ROI pixels (same rule as cv2.INTER_NEAREST).
    xs = np.minimum((np.arange(x0, x1) * mw) // w, mw - 1)
    ys = np.minimum((np.arange(y0, y1) * mh) // h, mh - 1)
    skin = (category_mask[ys[:, None], xs[None, :]] == SEG_BODY_SKIN).astype(np.uint8) * 255
    skin &= arm_region(lms, (x1 - x0, y1 - y0), radius_frac * torso_h, offset=(x0, y0))
    if blur > 1:
        k = blur | 1
        skin = cv2.GaussianBlur(skin, (k, k), 0)
    return skin


def apply(composited: np.ndarray, original: np.ndarray, alpha: np.ndarray,
          roi: Roi | None = None) -> None:
    """In place: composited = original*a + composited*(1-a) inside roi; alpha is roi-sized uint8."""
    x0, y0, x1, y1 = roi or (0, 0, composited.shape[1], composited.shape[0])
    if not alpha.any():
        return
    a = alpha[..., None].astype(np.uint16)
    c = composited[y0:y1, x0:x1]
    o = original[y0:y1, x0:x1]
    c[:] = ((o.astype(np.uint16) * a + c.astype(np.uint16) * (255 - a) + 127) // 255).astype(np.uint8)
