"""Garment background removal: BiRefNet fp16 on CUDA (lazy, kept in VRAM), rembg CPU fallback.

Output: BGRA uint8 cropped to the alpha bounding box with 4% padding.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

BIREFNET_REPO = "ZhengPeng7/BiRefNet"
INPUT_SIZE = 1024
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class CutoutResult:
    image: np.ndarray   # BGRA, cropped
    backend: str        # "birefnet-cuda", "birefnet-cpu", "rembg" or "existing-alpha"
    ms: float
    offset: tuple[int, int] = (0, 0)  # crop origin in source pixels: src = crop + offset


def crop_to_alpha(bgra: np.ndarray, pad_frac: float = 0.04,
                  threshold: int = 8) -> tuple[np.ndarray, tuple[int, int]]:
    """Crop to the bounding box of alpha > threshold, add transparent padding around it.

    Returns (image, offset) where source_xy = crop_xy + offset.
    """
    ys, xs = np.nonzero(bgra[..., 3] > threshold)
    if len(xs) == 0:
        return bgra, (0, 0)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    crop = bgra[y0:y1, x0:x1]
    pad = int(round(max(x1 - x0, y1 - y0) * pad_frac))
    out = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    return out, (x0 - pad, y0 - pad)


def has_useful_alpha(bgra: np.ndarray) -> bool:
    """True if the image already carries a cutout (enough fully transparent pixels)."""
    return bgra.ndim == 3 and bgra.shape[2] == 4 and float((bgra[..., 3] < 16).mean()) > 0.05


class BiRefNet:
    def __init__(self, device: str | None = None):
        import torch
        from transformers import AutoModelForImageSegmentation

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForImageSegmentation.from_pretrained(BIREFNET_REPO, trust_remote_code=True)
        model.eval().to(self.device)
        self.half = self.device == "cuda"
        if self.half:
            model.half()
        self.model = model

    def mask(self, bgr: np.ndarray) -> np.ndarray:
        """uint8 alpha (h, w) for a BGR image."""
        torch = self.torch
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        if self.half:
            x = x.half()
        with torch.inference_mode():
            pred = self.model(x)[-1].sigmoid().float()
        m = (pred[0, 0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)


class Cutout:
    """Thread-safe, lazily loaded background remover."""

    def __init__(self, prefer_gpu: bool = True):
        self.prefer_gpu = prefer_gpu
        self._lock = threading.Lock()
        self._birefnet: BiRefNet | None = None
        self._rembg = None
        self.load_error: str | None = None

    def _get_birefnet(self) -> BiRefNet | None:
        if self._birefnet is None and self.load_error is None:
            try:
                import torch
                if self.prefer_gpu and not torch.cuda.is_available():
                    raise RuntimeError("CUDA not available")
                self._birefnet = BiRefNet()
            except Exception as e:  # torch/transformers missing, no GPU, download failed
                self.load_error = f"{type(e).__name__}: {e}"
        return self._birefnet

    def _rembg_mask(self, bgr: np.ndarray) -> np.ndarray:
        from rembg import new_session, remove
        if self._rembg is None:
            self._rembg = new_session("isnet-general-use")
        rgba = remove(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), session=self._rembg)
        return np.asarray(rgba)[..., 3]

    def alpha(self, image: np.ndarray) -> tuple[np.ndarray, str]:
        """Full-size uint8 foreground alpha for a BGR/BGRA image, and the backend used."""
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if has_useful_alpha(image):
            return image[..., 3].copy(), "existing-alpha"
        bgr = np.ascontiguousarray(image[..., :3])
        with self._lock:
            model = self._get_birefnet()
            if model is not None:
                return model.mask(bgr), f"birefnet-{model.device}"
            return self._rembg_mask(bgr), "rembg"

    def __call__(self, image: np.ndarray) -> CutoutResult:
        """image: BGR or BGRA. Returns a cropped BGRA cutout."""
        t0 = time.perf_counter()
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        alpha, backend = self.alpha(image)
        bgra = np.dstack([image[..., :3], alpha])
        crop, offset = crop_to_alpha(bgra)
        return CutoutResult(crop, backend, (time.perf_counter() - t0) * 1000, offset)
