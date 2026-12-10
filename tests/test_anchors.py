import json

import cv2
import numpy as np
import pytest

from app.core import paths
from app.garment.anchors import AnchorError, scan_flatlay

FLATLAY = paths.app_root() / "tests" / "fixtures" / "flatlay"
KINDS = ["tshirt", "longsleeve", "tank", "oversized", "crop"]


def load(kind):
    img = cv2.imread(str(FLATLAY / f"{kind}.png"), cv2.IMREAD_UNCHANGED)
    truth = json.loads((FLATLAY / f"{kind}.json").read_text())["anchors"]
    return img, truth


@pytest.mark.parametrize("kind", KINDS)
def test_flatlay_anchors_within_5_percent(kind):
    img, truth = load(kind)
    found = scan_flatlay(img)
    width = truth["LS"][0] - truth["RS"][0]
    for k in ("LS", "RS", "RH", "LH"):
        err = np.hypot(found[k][0] - truth[k][0], found[k][1] - truth[k][1])
        assert err <= 0.05 * width, f"{kind} {k}: found {found[k]} truth {truth[k]} err {err:.1f}"


def test_anchor_order_and_side_convention():
    found = scan_flatlay(load("tshirt")[0])
    assert list(found) == ["LS", "RS", "RH", "LH"]
    assert found["LS"][0] > found["RS"][0]   # wearer's left is image right
    assert found["LH"][1] > found["LS"][1]   # hem below shoulders


def test_scanner_is_translation_invariant():
    img, _ = load("tshirt")
    shifted = cv2.copyMakeBorder(img, 50, 0, 120, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    a, b = scan_flatlay(img), scan_flatlay(shifted)
    for k in a:
        assert np.allclose(np.array(b[k]) - a[k], [120, 50], atol=2)


def test_errors():
    with pytest.raises(AnchorError):
        scan_flatlay(np.zeros((100, 100, 3), np.uint8))
    with pytest.raises(AnchorError):
        scan_flatlay(np.zeros((100, 100, 4), np.uint8))
