import numpy as np

from app.core.warp import WarpedGarment, blend, composite, warp_to_roi

SRC = np.array([[80, 10], [20, 10], [20, 90], [80, 90]], np.float32)  # LS, RS, RH, LH


def solid_garment(w=100, h=100, color=(0, 0, 255), alpha=255):
    g = np.zeros((h, w, 4), np.uint8)
    g[..., :3] = color
    g[..., 3] = alpha
    return g


def test_identity_translation():
    dst = SRC + [200, 100]
    w = warp_to_roi(solid_garment(), SRC, dst, (640, 480))
    assert (w.x0, w.y0) == (200, 100)
    assert w.rgba.shape[:2] == (100, 100)
    assert w.rgba[50, 50, 3] == 255


def test_roi_clipped_to_frame():
    dst = SRC + [600, 440]
    w = warp_to_roi(solid_garment(), SRC, dst, (640, 480))
    x0, y0, x1, y1 = w.roi
    assert x1 <= 640 and y1 <= 480 and (x0, y0) == (600, 440)


def test_outside_frame_returns_none():
    assert warp_to_roi(solid_garment(), SRC, SRC + [2000, 2000], (640, 480)) is None


def test_scaled_mapping_doubles_roi():
    dst = SRC * 2 + [10, 10]
    w = warp_to_roi(solid_garment(), SRC, dst, (640, 480))
    assert abs(w.rgba.shape[1] - 200) <= 2 and abs(w.rgba.shape[0] - 200) <= 2


def test_blend_opaque_and_transparent():
    frame = np.full((50, 50, 3), 100, np.uint8)
    g = solid_garment(10, 10, color=(0, 0, 255))
    g[:, 5:, 3] = 0
    blend(frame, WarpedGarment(20, 20, g))
    assert tuple(frame[22, 22]) == (0, 0, 255)
    assert tuple(frame[22, 27]) == (100, 100, 100)
    assert tuple(frame[0, 0]) == (100, 100, 100)


def test_blend_half_alpha_and_opacity():
    frame = np.full((10, 10, 3), 0, np.uint8)
    blend(frame, WarpedGarment(0, 0, solid_garment(10, 10, (200, 200, 200), 255)), opacity=0.5)
    assert abs(int(frame[5, 5, 0]) - 100) <= 1


def test_composite_in_place():
    frame = np.zeros((480, 640, 3), np.uint8)
    w = composite(frame, solid_garment(color=(0, 255, 0)), SRC, SRC + [100, 100])
    assert w is not None
    assert tuple(frame[150, 150]) == (0, 255, 0)
    assert tuple(frame[10, 10]) == (0, 0, 0)
