import numpy as np
import pytest

from app.core import paths
from app.core.mapping import target_points
from app.core.renderer import GarmentRenderer
from app.core.sleeves import _apply_h, sleeve_transform, split_sleeves
from app.core.warp import homography
from app.ui.main_window import load_garment_file

FLAT = paths.app_root() / "tests" / "fixtures" / "flatlay"


def body(elbow_l=(900, 250), elbow_r=(380, 250)):
    lms = np.zeros((33, 4), np.float32)
    lms[:, 3] = 1
    lms[11, :2], lms[12, :2] = (760, 250), (520, 250)
    lms[23, :2], lms[24, :2] = (740, 560), (540, 560)
    lms[13, :2], lms[14, :2] = elbow_l, elbow_r
    return lms


@pytest.mark.parametrize("kind,expect", [("tshirt", 2), ("longsleeve", 2), ("oversized", 2),
                                         ("crop", 2), ("tank", 0)])
def test_split_finds_sleeves(kind, expect):
    g = load_garment_file(str(FLAT / f"{kind}.png"))
    sp = split_sleeves(g.image, g.anchors)
    assert len(sp.sleeves) == expect
    for side, sl in sp.sleeves.items():
        # sleeve lies outside the torso on its own side; L = image right
        assert (sl.end[0] > sl.pivot[0]) == (side == "L")
        # the sleeve was removed from the torso layer (beyond the seam stub)
        far = sl.end.astype(int)
        assert sp.torso[far[1], far[0], 3] == 0


def test_sleeve_follows_upper_arm():
    g = load_garment_file(str(FLAT / "tshirt.png"))
    sp = split_sleeves(g.image, g.anchors)
    for elbows in (((900, 250), (380, 250)),       # arms out horizontally
                   ((800, 420), (480, 420))):      # arms down along the body
        lms = body(*elbows)
        H = homography(g.src_points, target_points(lms))
        for side, sl in sp.sleeves.items():
            M = sleeve_transform(H, sl, lms, side)
            p = _apply_h(M, sl.pivot - sl.offset)
            e = _apply_h(M, sl.end - sl.offset)
            sh, el = (11, 13) if side == "L" else (12, 14)
            arm = lms[el, :2] - lms[sh, :2]
            cos = np.dot(e - p, arm) / (np.linalg.norm(e - p) * np.linalg.norm(arm))
            assert cos > 0.999                                   # same direction as the arm
            assert np.allclose(p, _apply_h(H, sl.pivot), atol=1e-6)  # pivot stays on the torso


def test_hidden_elbow_keeps_rigid_sleeve():
    g = load_garment_file(str(FLAT / "tshirt.png"))
    sp = split_sleeves(g.image, g.anchors)
    lms = body()
    lms[13, 3] = 0.1
    H = homography(g.src_points, target_points(lms))
    sl = sp.sleeves["L"]
    assert np.allclose(sleeve_transform(H, sl, lms, "L"), H @ sl.to_garment)


def test_renderer_draws_sleeves_along_arms():
    g = load_garment_file(str(FLAT / "tshirt.png"))
    r = GarmentRenderer()
    r.set_garment(g)
    frame = np.zeros((720, 1280, 3), np.uint8)
    lms = body(elbow_l=(1000, 250), elbow_r=(280, 250))   # arms straight out
    r.render(frame, lms, 0.0)
    assert frame[255, 860].any() and frame[255, 420].any()  # cloth over both upper arms
    r2 = GarmentRenderer()
    r2.sleeves_enabled = False
    r2.set_garment(g)
    f2 = np.zeros_like(frame)
    r2.render(f2, lms, 0.0)
    assert not f2[255, 860].any()                            # rigid sleeves point down instead
