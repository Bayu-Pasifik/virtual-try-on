"""Map pose landmarks to garment target points on the frame.

Anchor naming follows MediaPipe: "L" is the wearer's left. In a front-facing image the
wearer's left side is on the image's right. Point order everywhere: LS, RS, RH, LH
(a closed quad, as cv2.getPerspectiveTransform expects consistent ordering).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
TORSO = (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
ANCHOR_ORDER = ("LS", "RS", "RH", "LH")


@dataclass
class MappingParams:
    shoulder_pad: float = 0.12   # fraction of shoulder width, pushed outward
    shoulder_up: float = 0.05    # fraction of torso height, pushed toward head
    hip_pad: float = 0.10        # fraction of hip width, pushed outward
    hip_down: float = 0.05       # fraction of torso height, pushed toward feet
    scale: float = 1.0           # uniform scale about the quad centre
    offset_y: float = 0.0        # fraction of torso height along the torso axis (+ = down)
    width_mul: float = 1.0       # extra horizontal scale along the shoulder line


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.zeros_like(v)


def torso_visible(lms: np.ndarray | None, min_vis: float = 0.5) -> bool:
    return lms is not None and bool(np.all(lms[list(TORSO), 3] >= min_vis))


def target_points(lms: np.ndarray, p: MappingParams | None = None) -> np.ndarray:
    """lms: (33, >=2) pixel landmarks. Returns float32 (4, 2) in LS, RS, RH, LH order."""
    p = p or MappingParams()
    s_l, s_r = lms[L_SHOULDER, :2].astype(np.float64), lms[R_SHOULDER, :2].astype(np.float64)
    h_l, h_r = lms[L_HIP, :2].astype(np.float64), lms[R_HIP, :2].astype(np.float64)
    mid_s, mid_h = (s_l + s_r) / 2, (h_l + h_r) / 2
    torso_h = np.linalg.norm(mid_s - mid_h)
    down = _unit(mid_h - mid_s)
    up = -down

    out_s = _unit(s_l - s_r)  # from RS toward LS
    out_h = _unit(h_l - h_r)
    sw, hw = np.linalg.norm(s_l - s_r), np.linalg.norm(h_l - h_r)

    ls = s_l + out_s * p.shoulder_pad * sw + up * p.shoulder_up * torso_h
    rs = s_r - out_s * p.shoulder_pad * sw + up * p.shoulder_up * torso_h
    lh = h_l + out_h * p.hip_pad * hw + down * p.hip_down * torso_h
    rh = h_r - out_h * p.hip_pad * hw + down * p.hip_down * torso_h
    quad = np.array([ls, rs, rh, lh])

    centre = quad.mean(axis=0)
    rel = quad - centre
    across = out_s if sw > 1e-6 else np.array([1.0, 0.0])
    a = rel @ across
    rel = rel + np.outer(a * (p.width_mul - 1.0), across)
    quad = centre + rel * p.scale + down * p.offset_y * torso_h
    return quad.astype(np.float32)
