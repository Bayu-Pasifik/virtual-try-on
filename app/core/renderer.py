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


HINT_STEP_BACK = "Mundur sedikit, pastikan bahu dan pinggang terlihat"


class GarmentRenderer:
    GRACE = 0.3      # s the last pose is kept when the torso is lost
    FADE_OUT = 0.3   # s to fade from 1 to 0 after the grace period
    FADE_IN = 0.15   # s to fade back in

    def __init__(self, params: MappingParams | None = None):
        self.params = params or MappingParams()
        self.garment: Garment | None = None
        self.filter = OneEuroFilter(min_cutoff=1.0, beta=0.007, d_cutoff=1.0)
        self.stats = RenderStats()
        self.occlusion_enabled = True
        self.opacity = 0.0
        self.hint: str | None = None
        self._last_lms: np.ndarray | None = None
        self._last_seen: float | None = None
        self._last_t: float | None = None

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
        dt = 0.0 if self._last_t is None else max(t - self._last_t, 0.0)
        self._last_t = t
        if self.garment is None:
            self.hint = None
            return frame
        if torso_visible(lms):
            smooth = self.smoothed_landmarks(lms, t)
            self._last_lms, self._last_seen = smooth, t
            # Fade in; start at 25% so the garment shows on the very first tracked frame.
            self.opacity = min(1.0, max(self.opacity, 0.25) + dt / self.FADE_IN)
            self.hint = None
        else:
            lost_for = float("inf") if self._last_seen is None else t - self._last_seen
            self.hint = HINT_STEP_BACK if lost_for > self.GRACE else None
            if lost_for > self.GRACE:
                self.opacity = max(0.0, self.opacity - dt / self.FADE_OUT)
            if self._last_lms is None or self.opacity <= 0.0:
                self.filter.reset()
                self._last_lms = None
                return frame
            smooth = self._last_lms
        if self.opacity <= 0.0:
            return frame
        t0 = time.perf_counter()
        dst = target_points(smooth, self.params)
        h, w = frame.shape[:2]
        warped = warp_to_roi(self.garment.image, self.garment.src_points, dst, (w, h))
        if warped is not None:
            x0, y0, x1, y1 = warped.roi
            use_occ = self.occlusion_enabled and seg_mask is not None
            original = frame[y0:y1, x0:x1].copy() if use_occ else None
            blend(frame, warped, self.opacity)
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
