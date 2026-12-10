import numpy as np

from app.core.mapping import MappingParams, target_points, torso_visible


def make_lms(ls=(700, 200), rs=(500, 200), lh=(680, 500), rh=(520, 500), vis=1.0):
    lms = np.zeros((33, 4), np.float32)
    lms[:, 3] = vis
    lms[11, :2], lms[12, :2], lms[23, :2], lms[24, :2] = ls, rs, lh, rh
    return lms


def test_zero_pad_returns_landmarks():
    p = MappingParams(shoulder_pad=0, shoulder_up=0, hip_pad=0, hip_down=0)
    q = target_points(make_lms(), p)
    assert np.allclose(q, [[700, 200], [500, 200], [520, 500], [680, 500]])


def test_default_pads_push_outward_and_up_down():
    q = target_points(make_lms())
    ls, rs, rh, lh = q
    assert ls[0] > 700 and rs[0] < 500          # shoulders wider
    assert ls[1] < 200 and rs[1] < 200          # raised toward head
    assert lh[0] > 680 and rh[0] < 520          # hips wider
    assert lh[1] > 500 and rh[1] > 500          # lowered toward feet
    assert np.isclose(ls[0] - 700, 0.12 * 200)  # pad = 12% of shoulder width


def test_symmetric_body_gives_symmetric_quad():
    q = target_points(make_lms())
    cx = 600
    assert np.isclose(q[0, 0] - cx, cx - q[1, 0])
    assert np.isclose(q[3, 0] - cx, cx - q[2, 0])


def test_scale_and_offset():
    base = target_points(make_lms())
    big = target_points(make_lms(), MappingParams(scale=2.0))
    assert np.allclose(big.mean(0), base.mean(0), atol=1e-3)
    assert np.isclose(np.ptp(big[:, 0]), 2 * np.ptp(base[:, 0]), rtol=1e-4)
    moved = target_points(make_lms(), MappingParams(offset_y=0.1))
    assert np.allclose(moved[:, 1] - base[:, 1], 30.0, atol=1e-3)  # 0.1 * torso 300
    assert np.allclose(moved[:, 0], base[:, 0], atol=1e-3)


def test_width_mul_only_widens():
    base = target_points(make_lms())
    wide = target_points(make_lms(), MappingParams(width_mul=1.5))
    assert np.allclose(wide[:, 1], base[:, 1], atol=1e-3)
    assert np.isclose(np.ptp(wide[:, 0]), 1.5 * np.ptp(base[:, 0]), rtol=1e-4)


def test_rotated_body_follows_rotation():
    th = np.deg2rad(30)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pts = {k: rot @ (np.array(v) - 600) + 600 for k, v in
           dict(ls=(700, 200), rs=(500, 200), lh=(680, 500), rh=(520, 500)).items()}
    q_rot = target_points(make_lms(**pts))
    q = target_points(make_lms())
    assert np.allclose(q_rot, (rot @ (q - 600).T).T + 600, atol=1e-2)


def test_torso_visible():
    assert torso_visible(make_lms())
    lms = make_lms()
    lms[23, 3] = 0.2
    assert not torso_visible(lms)
    assert not torso_visible(None)
