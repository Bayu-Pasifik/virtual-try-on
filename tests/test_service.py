import cv2
import numpy as np
import pytest

from app.core import paths
from app.garment import ingest
from app.garment.cutout import Cutout
from app.garment.service import prepare

FIX = paths.app_root() / "tests" / "fixtures"


class FullAlphaCutout(Cutout):
    """Stand-in for BiRefNet: everything is foreground (lets tests run without a GPU)."""

    def alpha(self, image):
        return np.full(image.shape[:2], 255, np.uint8), "test-full"


def _models():
    if not (paths.mediapipe_dir() / "pose_landmarker_full.task").is_file():
        pytest.skip("models not downloaded")


def test_flatlay_path():
    _models()
    res = prepare(ingest.Source("file", value=str(FIX / "flatlay" / "tshirt.png")), Cutout())
    assert res.gtype == "flatlay" and res.backend == "existing-alpha"
    assert set(res.anchors) == {"LS", "RS", "RH", "LH"}


def test_worn_photo_path():
    _models()
    res = prepare(ingest.Source("file", value=str(FIX / "person_pose.jpg")), FullAlphaCutout())
    assert res.gtype == "worn"
    h, w = res.garment.shape[:2]
    a = res.anchors
    assert a["LS"][0] > a["RS"][0] and a["LH"][1] > a["LS"][1]
    # anchors land on the cropped garment (pads may push them slightly outside)
    for x, y in a.values():
        assert -0.2 * w < x < 1.2 * w and -0.2 * h < y < 1.2 * h
    # skin, sky and sea are gone: only a minority of the crop stays opaque
    assert 0.2 < (res.garment[..., 3] > 127).mean() < 0.9


def test_no_worn_detection_forces_flatlay():
    _models()
    img = cv2.imread(str(FIX / "flatlay" / "tshirt.png"), cv2.IMREAD_UNCHANGED)
    res = prepare(ingest.Source("image", image=img), Cutout(), detect_worn=False)
    assert res.gtype == "flatlay"
