"""Per-frame garment overlay: smoothing -> mapping -> warp -> composite."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from app.core import occlusion
from app.core.mapping import (ANCHOR_ORDER, L_HIP, L_SHOULDER, R_HIP, R_SHOULDER, TORSO,
                               MappingParams, target_points, torso_visible)
from app.core.one_euro import OneEuroFilter
from app.core.warp import blend, warp_to_roi


@dataclass
class Garment:
    image: np.ndarray            # BGRA
    anchors: dict[str, list[float]]  # LS, RS, RH, LH in garment pixels

    @property
    def src_points(self) -> np.ndarray:
        return np.array([self.anchors[k] for k in ANCHOR_ORDER], np.float32)


@dataclass
class RenderStats:
    composite_ms: float = 0.0
    drawn: bool = False
    extra: dict = field(default_factory=dict)


class GarmentRenderer:
    def __init__(self, params: MappingParams | None = None):
        self.params = params or MappingParams()
        self.garment: Garment | None = None
        self.filter = OneEuroFilter(min_cutoff=1.0, beta=0.007, d_cutoff=1.0)
        self.stats = RenderStats()
        self.occlusion_enabled = True

    def set_garment(self, garment: Garment | None) -> None:
        self.garment = garment

    def smoothed_landmarks(self, lms: np.ndarray, t: float) -> np.ndarray:
        out = lms.copy()
        idx = list(TORSO)
        out[idx, :2] = self.filter(lms[idx, :2], t).astype(np.float32)
        return out

    def render(self, frame: np.ndarray, lms: np.ndarray | None, t: float,
               seg_mask: np.ndarray | None = None) -> np.ndarray:
        """Draws the garment onto frame in place and returns it.

        seg_mask: multiclass category mask (any size) aligned with frame; enables arm occlusion.
        """
        self.stats = RenderStats()
        if self.garment is None or not torso_visible(lms):
            return frame
        t0 = time.perf_counter()
        smooth = self.smoothed_landmarks(lms, t)
        dst = target_points(smooth, self.params)
        h, w = frame.shape[:2]
        warped = warp_to_roi(self.garment.image, self.garment.src_points, dst, (w, h))
        if warped is not None:
            x0, y0, x1, y1 = warped.roi
            use_occ = self.occlusion_enabled and seg_mask is not None
            original = frame[y0:y1, x0:x1].copy() if use_occ else None
            blend(frame, warped)
            if use_occ:
                mid_s = (smooth[L_SHOULDER, :2] + smooth[R_SHOULDER, :2]) / 2
                mid_h = (smooth[L_HIP, :2] + smooth[R_HIP, :2]) / 2
                torso_h = float(np.linalg.norm(mid_s - mid_h))
                alpha = occlusion.occlusion_alpha(seg_mask, smooth, (w, h), torso_h, roi=warped.roi)
                occlusion.apply(frame[y0:y1, x0:x1], original, alpha)
                self.stats.extra["occluded_px"] = int((alpha > 127).sum())
        self.stats.composite_ms = (time.perf_counter() - t0) * 1000
        self.stats.drawn = warped is not None
        return frame
