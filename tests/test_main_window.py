"""UI smoke test on a still image (offscreen Qt). Skips if models or sample image are missing."""
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from app.core import paths  # noqa: E402

SAMPLE = paths.app_root() / "tests" / "fixtures" / "person_pose.jpg"  # MediaPipe sample asset


def _pump(app, seconds):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


@pytest.mark.skipif(not SAMPLE.is_file(), reason="sample image not downloaded")
def test_window_renders_mirror_and_model_switch():
    paths.init()
    if not (paths.mediapipe_dir() / "pose_landmarker_lite.task").is_file():
        pytest.skip("models not downloaded")
    from PySide6.QtWidgets import QApplication

    from app.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow(image=str(SAMPLE))
    win.show()
    try:
        _pump(app, 3)
        t = win.inference.latest.get()
        assert t is not None and t.landmarks is not None
        assert win.view.message is None
        nose_mirrored = float(t.landmarks[0, 0])

        win.mirror_box.setChecked(False)
        _pump(app, 1.5)
        t2 = win.inference.latest.get()
        assert t2.extra["mirrored"] is False
        nose = float(t2.landmarks[0, 0])
        assert abs(nose - nose_mirrored) > 40              # person is off-centre
        assert abs((1280 - nose) - nose_mirrored) < 15    # same point, flipped frame

        win.pose_box.setCurrentText("lite")
        _pump(app, 2)
        assert win.inference.pose_model.name == "pose_landmarker_lite.task"
        assert win.inference.error is None
        assert win.render_rate.fps > 10
    finally:
        win.close()


@pytest.mark.skipif(not SAMPLE.is_file(), reason="sample image not downloaded")
def test_segment_thread_finds_person():
    import cv2
    import numpy as np

    from app.core.capture import StaticSource
    from app.core.tracking import SEG_CLOTHES, SegmentThread

    paths.init()
    model = paths.mediapipe_dir() / "selfie_multiclass_256x256.tflite"
    if not model.is_file():
        pytest.skip("models not downloaded")
    src = StaticSource(cv2.imread(str(SAMPLE)))
    seg = SegmentThread(src.latest, model)
    src.start()
    seg.start()
    try:
        end = time.time() + 5
        while seg.latest.get() is None and time.time() < end:
            time.sleep(0.05)
        res = seg.latest.get()
        assert res is not None, seg.error
        assert res.mask.shape == (216, 384)
        counts = np.bincount(res.mask.ravel(), minlength=6)
        assert counts[SEG_CLOTHES] > 200 and counts[2] > 200  # clothes and body skin found
    finally:
        seg.stop()
        src.stop()
        seg.join(2)
