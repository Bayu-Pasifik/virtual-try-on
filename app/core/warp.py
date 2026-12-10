"""Homography warp of an RGBA garment into a frame ROI and alpha compositing."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class WarpedGarment:
    x0: int
    y0: int
    rgba: np.ndarray  # (h, w, 4) uint8, ROI-sized

    @property
    def roi(self) -> tuple[int, int, int, int]:
        h, w = self.rgba.shape[:2]
        return self.x0, self.y0, self.x0 + w, self.y0 + h


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    return cv2.getPerspectiveTransform(np.asarray(src, np.float32), np.asarray(dst, np.float32))


def warp_to_roi(garment: np.ndarray, src_pts: np.ndarray, dst_pts: np.ndarray,
                frame_size: tuple[int, int]) -> WarpedGarment | None:
    """Warp the whole garment image so src_pts land on dst_pts; render only its frame ROI.

    garment: (h, w, 4) RGBA (or BGRA; channels are passed through). frame_size: (width, height).
    Returns None if the garment falls outside the frame or the homography is degenerate.
    """
    return warp_with_h(garment, homography(src_pts, dst_pts), frame_size)


def warp_with_h(garment: np.ndarray, H: np.ndarray,
                frame_size: tuple[int, int]) -> WarpedGarment | None:
    """Warp the whole garment by a 3x3 matrix H into its frame ROI (see warp_to_roi)."""
    fw, fh = frame_size
    gh, gw = garment.shape[:2]
    corners = np.array([[0, 0, 1], [gw, 0, 1], [gw, gh, 1], [0, gh, 1]], np.float64).T
    proj = H @ corners
    if np.any(proj[2] <= 1e-6):  # corner behind the projection plane: flipped quad
        return None
    pts = (proj[:2] / proj[2]).T
    x0 = max(int(np.floor(pts[:, 0].min() + 1e-3)), 0)
    y0 = max(int(np.floor(pts[:, 1].min() + 1e-3)), 0)
    x1 = min(int(np.ceil(pts[:, 0].max() - 1e-3)), fw)
    y1 = min(int(np.ceil(pts[:, 1].max() - 1e-3)), fh)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    out = cv2.warpPerspective(garment, shift @ H, (x1 - x0, y1 - y0),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(0, 0, 0, 0))
    return WarpedGarment(x0, y0, out)


def alpha_mix(dst: np.ndarray, src: np.ndarray, alpha: np.ndarray) -> None:
    """In place: dst = src*a + dst*(1-a), a = alpha/255. Same-size HxWx3 / HxW uint8 arrays.

    Uses OpenCV saturating ops (SIMD, multi-threaded): ~20x faster than uint16 numpy math.
    """
    a3 = cv2.merge((alpha, alpha, alpha))
    fg = cv2.multiply(src, a3, scale=1 / 255)
    bg = cv2.multiply(dst, cv2.bitwise_not(a3), scale=1 / 255)
    cv2.add(fg, bg, dst=dst)


def blend(frame: np.ndarray, warped: WarpedGarment, opacity: float = 1.0,
          rgba_is_bgr: bool = True) -> None:
    """Alpha-blend in place. Garment colour channels must match frame order (BGR by default)."""
    x0, y0, x1, y1 = warped.roi
    roi = frame[y0:y1, x0:x1]
    g = warped.rgba
    color = np.ascontiguousarray(g[..., :3] if rgba_is_bgr else g[..., 2::-1])
    a = np.ascontiguousarray(g[..., 3])
    if opacity < 1.0:
        a = cv2.convertScaleAbs(a, alpha=max(opacity, 0.0))
    if roi.flags["C_CONTIGUOUS"]:
        alpha_mix(roi, color, a)
    else:  # frame slice: work on a contiguous copy, then write back
        tmp = np.ascontiguousarray(roi)
        alpha_mix(tmp, color, a)
        roi[:] = tmp


def composite(frame: np.ndarray, garment_bgra: np.ndarray, src_pts: np.ndarray,
              dst_pts: np.ndarray, opacity: float = 1.0) -> WarpedGarment | None:
    h, w = frame.shape[:2]
    warped = warp_to_roi(garment_bgra, src_pts, dst_pts, (w, h))
    if warped is not None and opacity > 0:
        blend(frame, warped, opacity)
    return warped
