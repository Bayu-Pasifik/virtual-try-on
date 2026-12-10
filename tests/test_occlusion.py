import numpy as np

from app.core import occlusion


def lms_with_arm(elbow=(100, 100), wrist=(100, 200), vis=1.0):
    lms = np.zeros((33, 4), np.float32)
    lms[13, :2], lms[15, :2] = elbow, wrist
    lms[13, 3] = lms[15, 3] = vis
    return lms


def test_arm_region_covers_forearm_only():
    reg = occlusion.arm_region(lms_with_arm(), (300, 300), radius=10)
    assert reg[150, 100] == 255
    assert reg[150, 130] == 0
    assert reg[10, 250] == 0


def test_invisible_landmarks_ignored():
    reg = occlusion.arm_region(lms_with_arm(vis=0.1), (300, 300), radius=10)
    assert reg.max() == 0


def test_alpha_requires_skin_and_arm():
    mask = np.zeros((300, 300), np.uint8)
    mask[:, :] = occlusion.SEG_BODY_SKIN  # skin everywhere (e.g. neck/chest)
    a = occlusion.occlusion_alpha(mask, lms_with_arm(), (300, 300), torso_h=100, blur=0)
    assert a[150, 100] == 255
    assert a[150, 250] == 0  # skin far from arm stays under garment
    mask[:] = 4  # clothes
    a = occlusion.occlusion_alpha(mask, lms_with_arm(), (300, 300), torso_h=100, blur=0)
    assert a.max() == 0


def test_alpha_resizes_low_res_mask():
    mask = np.full((64, 64), occlusion.SEG_BODY_SKIN, np.uint8)
    a = occlusion.occlusion_alpha(mask, lms_with_arm(), (300, 300), torso_h=100)
    assert a.shape == (300, 300)


def test_apply_restores_original_where_alpha():
    comp = np.zeros((10, 10, 3), np.uint8)
    orig = np.full((10, 10, 3), 200, np.uint8)
    alpha = np.zeros((10, 10), np.uint8)
    alpha[2:4, 2:4] = 255
    alpha[6, 6] = 128
    occlusion.apply(comp, orig, alpha)
    assert tuple(comp[3, 3]) == (200, 200, 200)
    assert tuple(comp[0, 0]) == (0, 0, 0)
    assert comp[6, 6, 0] == 100


def test_roi_alpha_matches_full_frame_alpha():
    rng = np.random.default_rng(1)
    mask = (rng.random((216, 384)) > 0.5).astype(np.uint8) * 2
    lms = lms_with_arm(elbow=(500, 300), wrist=(640, 380))
    full = occlusion.occlusion_alpha(mask, lms, (1280, 720), torso_h=300, blur=0)
    roi = (430, 250, 777, 501)
    part = occlusion.occlusion_alpha(mask, lms, (1280, 720), torso_h=300, blur=0, roi=roi)
    assert part.shape == (251, 347)
    ref = full[250:501, 430:777]
    assert np.mean(part != ref) < 0.01  # only rounding at mask cell borders
