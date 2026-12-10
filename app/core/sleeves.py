"""Sleeves (M1.5): split a garment into torso + two sleeves and pose each sleeve on the upper arm.

Each sleeve is first carried by the torso homography H (as if rigidly attached), then rotated
about its shoulder pivot so its axis follows the user's shoulder->elbow vector:
    M = T(p') . R(theta) . T(-p') . H
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.core.mapping import L_ELBOW, L_SHOULDER, R_ELBOW, R_SHOULDER

SEAM_FEATHER = 10  # px of overlap/ramp into the torso at the armhole


@dataclass
class Sleeve:
    image: np.ndarray        # BGRA crop holding only this sleeve
    offset: np.ndarray       # (2,) crop origin in garment px
    pivot: np.ndarray        # (2,) shoulder pivot in garment px
    end: np.ndarray          # (2,) centre of the sleeve opening in garment px

    @property
    def to_garment(self) -> np.ndarray:
        """3x3 translation from crop px to garment px."""
        return np.array([[1, 0, self.offset[0]], [0, 1, self.offset[1]], [0, 0, 1]], np.float64)


@dataclass
class SplitGarment:
    torso: np.ndarray                 # BGRA with sleeves removed
    sleeves: dict[str, Sleeve]        # "L" / "R" (wearer's side)


def _sleeve_axis_end(mask: np.ndarray, pivot: np.ndarray) -> np.ndarray:
    """Centre of the far end of a sleeve: mean of the 10% of pixels farthest from the pivot."""
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    d = np.linalg.norm(pts - pivot, axis=1)
    far = pts[d >= np.quantile(d, 0.9)]
    return far.mean(0)


MAX_PIVOT_DROP = 0.08  # armhole pivot depth below the seam top, fraction of shoulder-to-hem height


def split_sleeves(bgra: np.ndarray, anchors: dict, min_area_frac: float = 0.01) -> SplitGarment:
    """Sleeves = opaque pixels outside the torso side lines (LS->LH, RS->RH) plus a margin.

    Works for flat-lays (torso edges roughly straight). Tanks yield no sleeves.
    """
    h, w = bgra.shape[:2]
    alpha = bgra[..., 3]
    opaque = alpha > 127
    xs = np.arange(w)[None, :]
    ys_col = np.arange(h, dtype=np.float32)[:, None]
    hem_y = min(anchors["LH"][1], anchors["RH"][1])
    rows = ys_col < hem_y
    margin = 0.03 * (anchors["LS"][0] - anchors["RS"][0])
    torso_h = (anchors["LH"][1] + anchors["RH"][1] - anchors["LS"][1] - anchors["RS"][1]) / 2

    def side_line(top, bottom, outward):
        # x of the torso side at every row, pushed outward by the margin
        t = np.clip((ys_col - top[1]) / max(bottom[1] - top[1], 1.0), 0, 1)
        return top[0] + (bottom[0] - top[0]) * t + outward * margin

    lx = side_line(anchors["LS"], anchors["LH"], +1)   # L = image right
    rx = side_line(anchors["RS"], anchors["RH"], -1)
    total = opaque.sum()
    torso = bgra.copy()
    sleeves: dict[str, Sleeve] = {}
    for side, outside, edge in (("L", xs > lx, lx), ("R", xs < rx, rx)):
        region = opaque & outside & rows
        n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8))
        if n_lab <= 1:
            continue
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[best, cv2.CC_STAT_AREA] < min_area_frac * total:
            continue
        sleeve_mask = labels == best
        dist_out = (xs - edge) if side == "L" else (edge - xs)          # >0 outside the torso
        dist_out = np.broadcast_to(dist_out, alpha.shape)
        # Armhole pivot: middle of the seam where the sleeve meets the torso edge. A sleeve
        # hanging along the body (worn photo, arms down) touches the torso far below the
        # armhole, so the pivot is capped at MAX_PIVOT_DROP of the torso height below the top.
        seam_rows = np.nonzero(sleeve_mask & (dist_out <= 3))[0]
        if len(seam_rows) == 0:
            continue
        top = float(seam_rows.min())
        py = min((top + seam_rows.max()) / 2, top + MAX_PIVOT_DROP * torso_h)
        pivot = np.array([float(edge[int(py), 0]), py], np.float32)
        # The torso keeps a SEAM_FEATHER px stub; the sleeve fades in across that stub.
        ramp = np.clip(dist_out / SEAM_FEATHER, 0, 1)
        s_alpha = np.where(sleeve_mask, alpha * ramp, 0).astype(np.uint8)
        bx, by, bw, bh = cv2.boundingRect(s_alpha)
        s_img = bgra[by:by + bh, bx:bx + bw].copy()
        s_img[..., 3] = s_alpha[by:by + bh, bx:bx + bw]
        torso[..., 3][sleeve_mask & (dist_out > SEAM_FEATHER)] = 0
        sleeves[side] = Sleeve(s_img, np.array([bx, by], np.float32), pivot,
                               _sleeve_axis_end(sleeve_mask, pivot))
    return SplitGarment(torso, sleeves)


def _apply_h(H: np.ndarray, p: np.ndarray) -> np.ndarray:
    v = H @ np.array([p[0], p[1], 1.0])
    return v[:2] / v[2]


def sleeve_transform(H: np.ndarray, sleeve: Sleeve, lms: np.ndarray, side: str,
                     min_vis: float = 0.5) -> np.ndarray:
    """3x3 matrix mapping sleeve-crop px to frame px (torso H only, if the arm is unseen)."""
    sh, el = (L_SHOULDER, L_ELBOW) if side == "L" else (R_SHOULDER, R_ELBOW)
    if lms[sh, 3] < min_vis or lms[el, 3] < min_vis:
        return H @ sleeve.to_garment
    p = _apply_h(H, sleeve.pivot)
    e = _apply_h(H, sleeve.end)
    arm = lms[el, :2].astype(np.float64) - lms[sh, :2]
    cur = e - p
    if np.linalg.norm(arm) < 1e-3 or np.linalg.norm(cur) < 1e-3:
        return H @ sleeve.to_garment
    theta = np.arctan2(arm[1], arm[0]) - np.arctan2(cur[1], cur[0])
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s, p[0] - c * p[0] + s * p[1]],
                    [s, c, p[1] - s * p[0] - c * p[1]],
                    [0, 0, 1]])
    return rot @ H @ sleeve.to_garment
