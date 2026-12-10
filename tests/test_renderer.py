import json

import numpy as np

from app.core import paths
from app.core.renderer import Garment, GarmentRenderer
from app.ui.main_window import load_garment_file

FIXTURE = paths.app_root() / "tests" / "fixtures" / "tshirt_flatlay.png"


def body_lms(vis=1.0):
    lms = np.zeros((33, 4), np.float32)
    lms[:, 3] = vis
    lms[11, :2], lms[12, :2], lms[23, :2], lms[24, :2] = (760, 250), (520, 250), (740, 560), (540, 560)
    return lms


def test_fixture_loads_with_anchors():
    g = load_garment_file(str(FIXTURE))
    assert g.image.shape[2] == 4
    assert g.src_points.shape == (4, 2)
    meta = json.loads(FIXTURE.with_suffix(".json").read_text())
    assert set(meta["anchors"]) == {"LS", "RS", "RH", "LH"}


def test_garment_drawn_on_torso():
    r = GarmentRenderer()
    r.set_garment(load_garment_file(str(FIXTURE)))
    frame = np.zeros((720, 1280, 3), np.uint8)
    r.render(frame, body_lms(), 0.0)
    assert r.stats.drawn
    assert frame[400, 640].any()      # torso centre covered
    assert not frame[50, 50].any()    # far away untouched


def test_nothing_drawn_without_pose_or_garment():
    frame = np.zeros((720, 1280, 3), np.uint8)
    r = GarmentRenderer()
    r.render(frame, body_lms(), 0.0)
    assert not frame.any()
    r.set_garment(Garment(np.full((10, 10, 4), 255, np.uint8),
                          {"LS": [9, 0], "RS": [0, 0], "RH": [0, 9], "LH": [9, 9]}))
    r.render(frame, None, 0.0)
    r.render(frame, body_lms(vis=0.1), 0.1)
    assert not frame.any()



def test_arm_skin_drawn_over_garment():
    r = GarmentRenderer()
    r.set_garment(load_garment_file(str(FIXTURE)))
    lms = body_lms()
    lms[13, :2], lms[15, :2] = (600, 350), (700, 400)  # forearm across the chest
    frame = np.full((720, 1280, 3), 77, np.uint8)
    mask = np.zeros((216, 384), np.uint8)
    mask[:] = 4  # clothes
    x0, x1 = int(600 * 384 / 1280), int(700 * 384 / 1280)
    y0, y1 = int(340 * 216 / 720), int(410 * 216 / 720)
    mask[y0:y1, x0:x1] = 2  # body skin where the forearm is
    r.render(frame, lms, 0.0, mask)
    assert r.stats.extra["occluded_px"] > 1000
    assert tuple(frame[375, 650]) == (77, 77, 77)    # forearm shows the real frame
    assert tuple(frame[480, 640]) != (77, 77, 77)    # rest of torso shows garment


def test_occlusion_disabled_keeps_garment():
    r = GarmentRenderer()
    r.occlusion_enabled = False
    r.set_garment(load_garment_file(str(FIXTURE)))
    frame = np.full((720, 1280, 3), 77, np.uint8)
    r.render(frame, body_lms(), 0.0, np.full((216, 384), 2, np.uint8))
    assert "occluded_px" not in r.stats.extra
