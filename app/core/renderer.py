"""Per-frame garment overlay: smoothing -> mapping -> warp -> composite."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.core import occlusion
from app.core.mapping import (ANCHOR_ORDER, L_ELBOW, L_HIP, L_SHOULDER, R_ELBOW, R_HIP,
                               R_SHOULDER, TORSO, MappingParams, target_points, torso_visible)
from app.core.one_euro import OneEuroFilter
from app.core.sleeves import SplitGarment, sleeve_transform, split_sleeves
from app.core.warp import WarpedGarment, blend, homography, warp_with_h


def shading_factor(region_bgr: np.ndarray, strength: float = 0.25) -> np.ndarray:
    """float32 (h, w) multiplier from the frame's low-frequency luminance around its mean.

    Folds and side lighting on the real shirt darken/brighten the overlay a little.
    """
    h, w = region_bgr.shape[:2]
    small = cv2.resize(cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY), (max(w // 8, 1), max(h // 8, 1)),
                       interpolation=cv2.INTER_AREA).astype(np.float32)
    small = cv2.GaussianBlur(small, (0, 0), 3)
    rel = small / max(float(small.mean()), 1.0)
    f = 1.0 - strength + strength * np.clip(rel, 0.5, 1.5)
    return cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)


def shade_layer(layer: WarpedGarment, factor: np.ndarray, roi_origin: tuple[int, int]) -> WarpedGarment:
    x0, y0, x1, y1 = layer.roi
    fx, fy = roi_origin
    f = factor[y0 - fy:y1 - fy, x0 - fx:x1 - fx, None]
    out = layer.rgba.copy()
    out[..., :3] = np.clip(out[..., :3].astype(np.float32) * f, 0, 255).astype(np.uint8)
    return WarpedGarment(layer.x0, layer.y0, out)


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
        self.sleeves_enabled = True
        self.shading_enabled = False
        self.shading_strength = 0.25
        self._split: SplitGarment | None = None
        self.opacity = 0.0
        self.hint: str | None = None
        self._last_lms: np.ndarray | None = None
        self._last_seen: float | None = None
        self._last_t: float | None = None

    def set_garment(self, garment: Garment | None) -> None:
        self.garment = garment
        self._split = None
        if garment is not None:
            try:
                split = split_sleeves(garment.image, garment.anchors)
                self._split = split if split.sleeves else None
            except (KeyError, ValueError):
                self._split = None

    def smoothed_landmarks(self, lms: np.ndarray, t: float) -> np.ndarray:
        out = lms.copy()
        idx = [*TORSO, L_ELBOW, R_ELBOW]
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
        H = homography(self.garment.src_points, dst)
        split = self._split if self.sleeves_enabled else None
        layers = []
        if split is not None:
            for side, sleeve in split.sleeves.items():
                layers.append(warp_with_h(sleeve.image, sleeve_transform(H, sleeve, smooth, side), (w, h)))
            layers.append(warp_with_h(split.torso, H, (w, h)))
        else:
            layers.append(warp_with_h(self.garment.image, H, (w, h)))
        layers = [lay for lay in layers if lay is not None]
        if layers:
            x0 = min(lay.roi[0] for lay in layers)
            y0 = min(lay.roi[1] for lay in layers)
            x1 = max(lay.roi[2] for lay in layers)
            y1 = max(lay.roi[3] for lay in layers)
            use_occ = self.occlusion_enabled and seg_mask is not None
            original = frame[y0:y1, x0:x1].copy() if use_occ or self.shading_enabled else None
            if self.shading_enabled:
                factor = shading_factor(original, self.shading_strength)
                layers = [shade_layer(lay, factor, (x0, y0)) for lay in layers]
            for lay in layers:          # sleeves first, torso on top hides the seam
                blend(frame, lay, self.opacity)
            warped_roi = (x0, y0, x1, y1)
            if use_occ:
                mid_s = (smooth[L_SHOULDER, :2] + smooth[R_SHOULDER, :2]) / 2
                mid_h = (smooth[L_HIP, :2] + smooth[R_HIP, :2]) / 2
                torso_h = float(np.linalg.norm(mid_s - mid_h))
                alpha = occlusion.occlusion_alpha(seg_mask, smooth, (w, h), torso_h, roi=warped_roi)
                # A sleeve covers its own arm: arm skin must not punch holes in sleeves.
                for lay in layers[:-1] if split is not None else []:
                    lx0, ly0, lx1, ly1 = lay.roi
                    sub = alpha[ly0 - y0:ly1 - y0, lx0 - x0:lx1 - x0]
                    np.copyto(sub, 0, where=lay.rgba[..., 3] > 127)
                occlusion.apply(frame[y0:y1, x0:x1], original, alpha)
                self.stats.extra["occluded_px"] = int((alpha > 127).sum())
        self.stats.composite_ms = (time.perf_counter() - t0) * 1000
        self.stats.drawn = bool(layers)
        return frame
