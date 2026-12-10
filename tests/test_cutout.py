import time

import cv2
import numpy as np
import pytest

from app.core import paths
from app.garment.cutout import Cutout, crop_to_alpha, has_useful_alpha

FIX = paths.app_root() / "tests" / "fixtures"


def test_crop_to_alpha_pads_and_reports_offset():
    img = np.zeros((300, 400, 4), np.uint8)
    img[100:200, 150:250] = (1, 2, 3, 255)
    out, (ox, oy) = crop_to_alpha(img, pad_frac=0.1)
    assert out.shape == (120, 120, 4)
    assert (ox, oy) == (140, 90)
    # a source pixel maps back through the offset
    assert tuple(out[150 - oy, 200 - ox]) == (1, 2, 3, 255)
    assert out[0, 0, 3] == 0


def test_crop_empty_alpha_returns_input():
    img = np.zeros((10, 10, 4), np.uint8)
    out, off = crop_to_alpha(img)
    assert out is img and off == (0, 0)


def test_has_useful_alpha():
    assert not has_useful_alpha(np.zeros((10, 10, 3), np.uint8))
    full = np.full((10, 10, 4), 255, np.uint8)
    assert not has_useful_alpha(full)
    full[:3] = 0
    assert has_useful_alpha(full)


def test_existing_alpha_skips_models():
    img = cv2.imread(str(FIX / "flatlay" / "tshirt.png"), cv2.IMREAD_UNCHANGED)
    c = Cutout()
    res = c(img)
    assert res.backend == "existing-alpha"
    assert c._birefnet is None and c._rembg is None
    assert res.image.shape[2] == 4


def _gpu_available():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@pytest.mark.skipif(not _gpu_available(), reason="needs torch with CUDA")
def test_birefnet_on_gpu_removes_background():
    """Flat-lay shirt composited on a busy background: BiRefNet must recover the shirt."""
    g = cv2.imread(str(FIX / "flatlay" / "tshirt.png"), cv2.IMREAD_UNCHANGED)
    rng = np.random.default_rng(0)
    bg = cv2.GaussianBlur(rng.integers(150, 255, g.shape[:2] + (3,), np.uint8), (31, 31), 0)
    a = g[..., 3:] / 255.0
    photo = (g[..., :3] * a + bg * (1 - a)).astype(np.uint8)  # BGR, no alpha

    c = Cutout()
    t0 = time.perf_counter()
    res = c(photo)
    first = time.perf_counter() - t0
    assert res.backend == "birefnet-cuda", c.load_error
    t0 = time.perf_counter()
    c(photo)
    warm = time.perf_counter() - t0
    print(f"BiRefNet first call {first:.1f} s (load), warm {warm * 1000:.0f} ms")

    alpha = np.zeros(g.shape[:2], np.uint8)
    h, w = res.image.shape[:2]
    ox, oy = res.offset
    alpha[oy:oy + h, ox:ox + w] = res.image[..., 3]  # crop never exceeds the source here
    truth = g[..., 3] > 127
    pred = alpha > 127
    iou = (truth & pred).sum() / (truth | pred).sum()
    assert iou > 0.9, f"IoU {iou:.3f}"
    assert warm < 1.0
