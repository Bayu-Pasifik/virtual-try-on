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


def _render_seq(r, seq):
    """seq: list of (t, visible). Returns list of (opacity, drawn, hint)."""
    out = []
    for t, vis in seq:
        frame = np.zeros((720, 1280, 3), np.uint8)
        r.render(frame, body_lms() if vis else None, t)
        out.append((r.opacity, frame.any(), r.hint))
    return out


def test_fade_in_then_grace_then_fade_out_with_hint():
    r = GarmentRenderer()
    r.set_garment(load_garment_file(str(FIXTURE)))
    seq = [(i / 30, True) for i in range(10)]                 # 0.0-0.3 s visible
    seq += [(0.3 + i / 30, False) for i in range(1, 25)]      # lost for 0.8 s
    res = _render_seq(r, seq)
    assert 0 < res[0][0] < 1 and res[0][1]                    # first frame drawn, partly faded
    assert res[9][0] == 1.0                                   # fully in after 150 ms
    grace = res[10:18]                                        # lost < 0.3 s
    assert all(o == 1.0 and drawn and hint is None for o, drawn, hint in grace)
    later = res[19:]
    assert all(h is not None for _, _, h in later)            # hint after 300 ms
    assert later[-1][0] == 0.0 and not later[-1][1]           # gone after fade
    opacities = [o for o, _, _ in res[10:]]
    assert opacities == sorted(opacities, reverse=True)       # monotonic fade


def test_hint_clears_when_torso_returns():
    r = GarmentRenderer()
    r.set_garment(load_garment_file(str(FIXTURE)))
    res = _render_seq(r, [(0, False), (1.0, False), (1.033, True)])
    assert res[1][2] is not None
    assert res[2][2] is None and res[2][1]


def test_shading_follows_frame_luminance():
    from app.core.renderer import shading_factor
    region = np.zeros((200, 200, 3), np.uint8)
    region[:, :100] = 60     # shadow side
    region[:, 100:] = 180    # lit side
    f = shading_factor(region, 0.25)
    assert f[100, 20] < 1.0 < f[100, 180]
    assert 0.75 <= f.min() and f.max() <= 1.25


def test_shading_darkens_garment_in_shadow():
    g = load_garment_file(str(FIXTURE))
    frame = np.full((720, 1280, 3), 180, np.uint8)
    frame[:, :640] = 50
    plain, shaded = frame.copy(), frame.copy()
    r = GarmentRenderer()
    r.set_garment(g)
    r.render(plain, body_lms(), 0.0)
    r2 = GarmentRenderer()
    r2.shading_enabled = True
    r2.set_garment(g)
    r2.render(shaded, body_lms(), 0.0)
    left, right = (slice(400, 420), slice(560, 580)), (slice(400, 420), slice(700, 720))
    assert shaded[left].mean() < plain[left].mean()
    assert shaded[right].mean() > plain[right].mean()
