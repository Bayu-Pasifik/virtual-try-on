"""Per-frame garment overlay: smoothing -> mapping -> warp -> composite."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from app.core.mapping import ANCHOR_ORDER, TORSO, MappingParams, target_points, torso_visible
from app.core.one_euro import OneEuroFilter
from app.core.warp import composite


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

    def set_garment(self, garment: Garment | None) -> None:
        self.garment = garment

    def smoothed_landmarks(self, lms: np.ndarray, t: float) -> np.ndarray:
        out = lms.copy()
        idx = list(TORSO)
        out[idx, :2] = self.filter(lms[idx, :2], t).astype(np.float32)
        return out

    def render(self, frame: np.ndarray, lms: np.ndarray | None, t: float) -> np.ndarray:
        """Draws the garment onto frame in place and returns it."""
        self.stats = RenderStats()
        if self.garment is None or not torso_visible(lms):
            return frame
        t0 = time.perf_counter()
        smooth = self.smoothed_landmarks(lms, t)
        dst = target_points(smooth, self.params)
        warped = composite(frame, self.garment.image, self.garment.src_points, dst)
        self.stats.composite_ms = (time.perf_counter() - t0) * 1000
        self.stats.drawn = warped is not None
        return frame
