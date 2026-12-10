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
        end = time.time() + 15
        while (win.inference.latest.get() is None or win.inference.latest.get().landmarks is None)                 and time.time() < end:
            _pump(app, 0.1)
        _pump(app, 1)
        t = win.inference.latest.get()
        assert t is not None and t.landmarks is not None
        assert win.view.message is None
        nose_mirrored = float(t.landmarks[0, 0])

        win.mirror_box.setChecked(False)
        end = time.time() + 10
        while win.inference.latest.get().extra["mirrored"] and time.time() < end:
            _pump(app, 0.1)
        t2 = win.inference.latest.get()
        assert t2.extra["mirrored"] is False
        nose = float(t2.landmarks[0, 0])
        assert abs(nose - nose_mirrored) > 40              # person is off-centre
        assert abs((1280 - nose) - nose_mirrored) < 15    # same point, flipped frame

        win.pose_box.setCurrentText("lite")
        end = time.time() + 10
        while win.inference.pose_model.name != "pose_landmarker_lite.task" and time.time() < end:
            _pump(app, 0.1)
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


def _window(app):
    from app.ui.main_window import MainWindow
    win = MainWindow(image=str(SAMPLE))
    win.show()
    return win


def _wait(app, cond, seconds=10):
    end = time.time() + seconds
    while not cond() and time.time() < end:
        app.processEvents()
        time.sleep(0.01)
    return cond()


@pytest.mark.skipif(not SAMPLE.is_file(), reason="sample image not downloaded")
def test_drop_paste_file_url_set_garment(tmp_path):
    from PySide6.QtCore import QMimeData, QUrl
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    paths.init()
    app = QApplication.instance() or QApplication([])
    flat = paths.app_root() / "tests" / "fixtures" / "flatlay" / "tshirt.png"
    win = _window(app)
    try:
        # 1) drop of a local file
        md = QMimeData()
        md.setUrls([QUrl.fromLocalFile(str(flat))])
        win.view.dropped.emit(md)
        assert _wait(app, lambda: win.renderer.garment is not None), win.status.text()
        assert win.last_prepared.backend == "existing-alpha"
        assert "Siap" in win.status.text()

        # 2) Ctrl+V with a path typed into the URL box
        win.renderer.set_garment(None)
        win.url_edit.setText(str(flat))
        win.url_edit.returnPressed.emit()
        assert _wait(app, lambda: win.renderer.garment is not None)

        # 3) clipboard text that is not an image
        QGuiApplication.clipboard().setText("hello")
        win._on_mime(QGuiApplication.clipboard().mimeData())
        assert "Tidak ada gambar" in win.status.text()

        # 4) broken URL reports an error, app keeps running
        win.url_edit.setText("https://127.0.0.1:9/none.png")
        win.url_edit.returnPressed.emit()
        assert _wait(app, lambda: "Gagal" in win.status.text())
        assert not win.view.busy
    finally:
        win.close()


@pytest.mark.skipif(not SAMPLE.is_file(), reason="sample image not downloaded")
def test_wardrobe_add_switch_adjust_delete():
    from PySide6.QtCore import QMimeData, QUrl
    from PySide6.QtWidgets import QApplication

    paths.init()
    app = QApplication.instance() or QApplication([])
    flat = paths.app_root() / "tests" / "fixtures" / "flatlay"
    win = _window(app)
    try:
        for name in ("tshirt", "tank"):
            md = QMimeData()
            md.setUrls([QUrl.fromLocalFile(str(flat / f"{name}.png"))])
            n = win.panel.list.count()
            win.view.dropped.emit(md)
            assert _wait(app, lambda: win.panel.list.count() == n + 1)
        ids = win.panel.ids()
        assert win.current_id == ids[-1]                  # newest is selected
        win.panel.step(1)                                  # wraps to the first
        assert win.current_id == ids[0]
        g0 = win.renderer.garment.image.shape

        win.panel.sliders["scale"].setValue(win.panel.sliders["scale"].maximum())
        assert win.renderer.params.scale == pytest.approx(1.4)
        assert win.wardrobe.get(ids[0]).userAdjust["scale"] == pytest.approx(1.4)
        win.panel.step(1)
        assert win.renderer.params.scale == pytest.approx(1.0)   # other item keeps its own
        win.panel.step(-1)
        assert win.renderer.params.scale == pytest.approx(1.4)
        assert win.renderer.garment.image.shape == g0

        win.delete_garment(ids[0])
        assert win.panel.ids() == ids[1:]
        assert win.current_id == ids[1]
        for i in list(win.panel.ids()):
            win.delete_garment(i)
        assert win.renderer.garment is None and win.current_id == ""
    finally:
        win.close()


@pytest.mark.skipif(not SAMPLE.is_file(), reason="sample image not downloaded")
def test_screenshot_settings_persist():
    import cv2
    from PySide6.QtWidgets import QApplication

    paths.init()
    app = QApplication.instance() or QApplication([])
    win = _window(app)
    try:
        win.skeleton_box.setChecked(True)
        assert _wait(app, lambda: win.last_composed is not None and win._lms is not None)
        out = win.screenshot()
        assert out.is_file() and out.parent == paths.screenshots_dir()
        shot = cv2.imread(str(out))
        assert shot.shape == (720, 1280, 3)
        # Skeleton colour (0,255,128) must not be in the saved image.
        assert not ((shot[..., 0] < 20) & (shot[..., 1] > 240) & (abs(shot[..., 2].astype(int) - 128) < 15)).any()
        win.mirror_box.setChecked(False)
        win.pose_box.setCurrentText("lite")
    finally:
        win.close()
    from app.core.settings import Settings
    s = Settings(paths.settings_file())
    assert s["mirror"] is False and s["pose"] == "lite" and s["skeleton"] is True
    win2 = _window(app)
    try:
        assert not win2.mirror_box.isChecked() and win2.pose_box.currentText() == "lite"
        win2.mirror_box.setChecked(True)
        win2.pose_box.setCurrentText("full")
        win2.skeleton_box.setChecked(False)
    finally:
        win2.close()


@pytest.mark.skipif(not SAMPLE.is_file(), reason="sample image not downloaded")
def test_relocate_data_from_window(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from app.ui import main_window as mw

    app = QApplication.instance() or QApplication([])
    calls = {}
    monkeypatch.setattr(mw.paths, "relocate_data", lambda new: calls.setdefault("new", new) or new)
    win = _window(app)
    win._restart = lambda: calls.setdefault("restart", True)
    try:
        assert win.relocate_data(str(tmp_path / "x"))
        assert calls["new"] == tmp_path / "x" and calls["restart"]
        assert not win.capture.is_alive() and not win.inference.is_alive()
    finally:
        win.close()


def test_anchor_editor_returns_moved_points():
    import cv2
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication

    from app.ui.anchor_editor import AnchorEditor

    app = QApplication.instance() or QApplication([])
    img = cv2.imread(str(paths.app_root() / "tests" / "fixtures" / "flatlay" / "tshirt.png"),
                     cv2.IMREAD_UNCHANGED)
    anchors = {"LS": [585, 130], "RS": [215, 130], "RH": [225, 860], "LH": [575, 860]}
    dlg = AnchorEditor(img, anchors)
    assert dlg.anchors() == {k: [float(x), float(y)] for k, (x, y) in anchors.items()}
    dlg.handles["LS"].setPos(QPointF(600, 140))
    dlg.handles["LH"].setPos(QPointF(5000, -20))          # dragged off the image: clamped
    out = dlg.anchors()
    assert out["LS"] == [600.0, 140.0]
    assert out["LH"] == [800.0, 0.0]
    assert dlg.quad.polygon().at(0) == QPointF(600, 140)
    app.processEvents()


@pytest.mark.skipif(not SAMPLE.is_file(), reason="sample image not downloaded")
def test_edit_anchors_saves_to_wardrobe():
    from PySide6.QtCore import QMimeData, QUrl
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    win = _window(app)
    try:
        md = QMimeData()
        md.setUrls([QUrl.fromLocalFile(str(paths.app_root() / "tests" / "fixtures" / "flatlay" / "crop.png"))])
        n = win.panel.list.count()
        win.view.dropped.emit(md)
        assert _wait(app, lambda: win.panel.list.count() == n + 1)

        class FakeDialog:
            def __init__(self, img, anchors, parent):
                self.a = {k: [x + 1, y + 2] for k, (x, y) in anchors.items()}

            def exec(self):
                return True

            def anchors(self):
                return self.a

        before = win.wardrobe.get(win.current_id).anchors
        assert win.edit_anchors(FakeDialog)
        after = win.wardrobe.get(win.current_id).anchors
        assert after["LS"] == [before["LS"][0] + 1, before["LS"][1] + 2]
        assert win.renderer.garment.anchors == after
    finally:
        win.close()


@pytest.mark.skipif(not SAMPLE.is_file(), reason="sample image not downloaded")
def test_hd_snapshot_flow_with_fake_model():
    """UI wiring of T2.3/T2.4 without the 4 GB model: the fake returns the input tinted."""
    from PySide6.QtCore import QMimeData, QUrl
    from PySide6.QtWidgets import QApplication

    from app.hd.catvton import HDResult
    from app.hd.service import gallery

    class FakeModel:
        def __call__(self, frame, garment, mask, steps=30, progress=None):
            assert mask.shape == frame.shape[:2] and mask.max() == 255
            for i in range(steps):
                progress(i + 1, steps)
            out = frame.copy()
            out[mask > 0] = (0, 0, 255)
            return HDResult(out, 0.1, 0.0)

    app = QApplication.instance() or QApplication([])
    win = _window(app)
    win._headless = True
    win.hd._model = FakeModel()
    try:
        md = QMimeData()
        md.setUrls([QUrl.fromLocalFile(str(paths.app_root() / "tests" / "fixtures" / "flatlay" / "tshirt.png"))])
        n = win.panel.list.count()
        win.view.dropped.emit(md)
        assert _wait(app, lambda: win.panel.list.count() == n + 1)
        assert _wait(app, lambda: win._lms is not None and win._last_seg is not None, 15)
        before = len(gallery())
        assert win.hd_snapshot()
        assert _wait(app, lambda: win.last_hd is not None, 15), win.status.text()
        assert "HD selesai" in win.status.text()
        assert len(gallery()) == before + 1 and win.last_hd.path.is_file()
        assert win.hd_btn.isEnabled()
    finally:
        win.close()


REAL_PHOTO = paths.app_root() / "data" / "real_fixtures" / "flat_blue_tee_floor.jpg"


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not REAL_PHOTO.is_file() or not _cuda(), reason="needs real fixtures + CUDA")
def test_real_photo_prepared_in_worker_ui_stays_live():
    """T1.13: BiRefNet runs on the worker pool; the render timer keeps ticking meanwhile."""
    from PySide6.QtCore import QMimeData, QUrl
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    win = _window(app)
    try:
        win.renderer.set_garment(None)             # the window may start with the last wardrobe item
        win.last_prepared = None
        md = QMimeData()
        md.setUrls([QUrl.fromLocalFile(str(REAL_PHOTO))])
        t0 = time.time()
        win.view.dropped.emit(md)
        assert win.view.busy                        # loading indicator on immediately
        gaps, last = [], time.perf_counter()
        while win.last_prepared is None and time.time() - t0 < 120:
            app.processEvents()
            now = time.perf_counter()
            gaps.append(now - last)
            last = now
            time.sleep(0.005)
        assert win.renderer.garment is not None, win.status.text()
        assert win.last_prepared.backend == "birefnet-cuda"
        assert not win.view.busy
        # UI thread never blocked for long while the model loaded and ran
        assert max(gaps) < 0.5, f"UI blocked {max(gaps):.2f} s"
    finally:
        win.close()
