import cv2
import numpy as np
import pytest

from app.core import paths
from app.hd.catvton import garment_on_white, resize_and_crop, resize_and_pad, upper_body_mask

SAMPLE = paths.app_root() / "tests" / "fixtures" / "person_pose.jpg"


def test_resize_and_crop_keeps_aspect_and_box():
    img = np.zeros((720, 1280, 3), np.uint8)
    out, box = resize_and_crop(img, (768, 1024))
    assert out.shape == (1024, 768, 3)
    x0, y0, x1, y1 = box
    assert (y0, y1) == (0, 720) and abs((x1 - x0) / 720 - 0.75) < 0.01 and x0 == (1280 - (x1 - x0)) // 2


def test_resize_and_pad_white():
    out = resize_and_pad(np.zeros((100, 400, 3), np.uint8), (768, 1024))
    assert out.shape == (1024, 768, 3)
    assert tuple(out[0, 0]) == (255, 255, 255) and tuple(out[512, 384]) == (0, 0, 0)


def test_garment_on_white():
    g = np.zeros((2, 2, 4), np.uint8)
    g[0, 0] = (10, 20, 30, 255)
    out = garment_on_white(g)
    assert tuple(out[0, 0]) == (10, 20, 30) and tuple(out[1, 1]) == (255, 255, 255)


def test_upper_body_mask_on_photo():
    paths.init()
    md = paths.mediapipe_dir()
    if not (md / "pose_landmarker_full.task").is_file():
        pytest.skip("models not downloaded")
    from app.garment.anchors import detect_pose_image
    from app.core.tracking import create_segmenter, vision
    import mediapipe as mp

    img = cv2.imread(str(SAMPLE))
    lms = detect_pose_image(img, md / "pose_landmarker_full.task")
    with create_segmenter(md / "selfie_multiclass_256x256.tflite", vision.RunningMode.IMAGE) as seg:
        cm = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                  data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))).category_mask.numpy_view().copy()
    cm = cm.reshape(cm.shape[:2])
    m = upper_body_mask(cm, lms, (img.shape[1], img.shape[0]))
    chest = ((lms[11, :2] + lms[12, :2]) / 2 * 0.6 + (lms[23, :2] + lms[24, :2]) / 2 * 0.4).astype(int)
    assert m[chest[1], chest[0]] == 255                       # torso is repainted
    assert m[int(lms[0, 1]), int(lms[0, 0])] == 0             # face stays
    assert m[int(lms[27, 1]), int(lms[27, 0])] == 0           # ankle stays
    assert 0.02 < (m > 0).mean() < 0.4
