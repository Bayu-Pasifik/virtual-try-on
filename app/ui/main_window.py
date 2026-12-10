"""Main window: camera controls, video view, render loop."""
from __future__ import annotations

import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QMainWindow,
                               QVBoxLayout, QWidget)

from app.core import paths
from app.core.capture import CaptureThread, StaticSource, list_cameras
from app.core.renderer import Garment, GarmentRenderer
from app.core.tracking import InferenceThread, RateMeter, SegmentThread, draw_skeleton
from app.ui.video_view import VideoView

DARK_QSS = """
QWidget { background: #1b1b1f; color: #e6e6e6; font-family: 'Segoe UI'; font-size: 10pt; }
QComboBox, QPushButton { background: #2a2a30; border: 1px solid #3a3a42; padding: 4px 8px; border-radius: 4px; }
QCheckBox::indicator { width: 14px; height: 14px; }
"""


def load_garment_file(path: str) -> Garment:
    """PNG with alpha + sibling .json holding {"anchors": {...}}."""
    import json
    from pathlib import Path

    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        raise ValueError(f"{path}: needs a PNG with alpha channel")
    meta = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
    return Garment(img, meta["anchors"])


class MainWindow(QMainWindow):
    def __init__(self, camera_index: int = 0, pose_variant: str = "full",
                 image: str | None = None, garment: str | None = None):
        super().__init__()
        self.setWindowTitle("Virtual Try-On")
        self.resize(1280, 800)
        self.setStyleSheet(DARK_QSS)

        self.view = VideoView()
        self.camera_box = QComboBox()
        cams = [] if image else (list_cameras() or [camera_index])
        for i in cams:
            self.camera_box.addItem(f"Kamera {i}", i)
        if camera_index in cams:
            self.camera_box.setCurrentIndex(cams.index(camera_index))
        self.mirror_box = QCheckBox("Mirror")
        self.mirror_box.setChecked(True)
        self.skeleton_box = QCheckBox("Skeleton")
        self.skeleton_box.setChecked(garment is None)
        self.pose_box = QComboBox()
        self.pose_box.addItems(["full", "lite"])
        self.pose_box.setCurrentText(pose_variant)
        self.status = QLabel("")

        bar = QHBoxLayout()
        for w in (QLabel("Kamera:"), self.camera_box, self.mirror_box, self.skeleton_box,
                  QLabel("Pose:"), self.pose_box):
            bar.addWidget(w)
        bar.addStretch(1)
        bar.addWidget(self.status)
        root = QVBoxLayout()
        root.addLayout(bar)
        root.addWidget(self.view, 1)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)

        if image:
            self.camera_box.addItem("Gambar", -1)
            self.capture = StaticSource(cv2.imread(image))
        else:
            self.capture = CaptureThread(self.camera_box.currentData() if cams else camera_index)
        self.capture.start()
        self.inference = InferenceThread(
            self.capture.latest,
            pose_model=self._pose_path(pose_variant),
            seg_model=None,
            mirror=True,
        )
        self.inference.start()
        self.segmenter = SegmentThread(
            self.capture.latest, paths.mediapipe_dir() / "selfie_multiclass_256x256.tflite")
        self.segmenter.start()

        self.camera_box.currentIndexChanged.connect(
            lambda _: self.capture.switch_camera(self.camera_box.currentData()))
        self.mirror_box.toggled.connect(self._set_mirror)
        self.pose_box.currentTextChanged.connect(
            lambda v: self.inference.set_pose_model(self._pose_path(v)))
        QShortcut(QKeySequence("M"), self, activated=self.mirror_box.toggle)

        self.renderer = GarmentRenderer()
        if garment:
            self.renderer.set_garment(load_garment_file(garment))

        self.render_rate = RateMeter()
        self._last_index = -1
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.render)
        self.timer.start(16)

    @staticmethod
    def _pose_path(variant: str):
        return paths.mediapipe_dir() / f"pose_landmarker_{variant}.task"

    def _set_mirror(self, on: bool) -> None:
        self.inference.mirror = on
        self.segmenter.mirror = on

    def compose(self, frame, tracking):
        """Build the displayed image: mirrored frame + garment (+ debug skeleton)."""
        img = cv2.flip(frame.image, 1) if self.mirror_box.isChecked() else frame.image.copy()
        lms = None
        if tracking is not None and tracking.extra.get("mirrored") == self.mirror_box.isChecked():
            lms = tracking.landmarks
        seg = self.segmenter.latest.get()
        mask = seg.mask if seg is not None and seg.mirrored == self.mirror_box.isChecked() else None
        self.renderer.render(img, lms, tracking.timestamp if tracking else frame.timestamp, mask)
        if lms is not None and self.skeleton_box.isChecked():
            draw_skeleton(img, lms)
        return img

    def render(self) -> None:
        frame = self.capture.latest.get()
        if self.inference.error:
            self.view.message = self.inference.error
        elif self.capture.error:
            self.view.message = self.capture.error
        else:
            self.view.message = self.renderer.hint
        if frame is None or frame.index == self._last_index:
            self.view.update()
            return
        self._last_index = frame.index
        tracking = self.inference.latest.get()
        self.view.set_frame(self.compose(frame, tracking))
        self.render_rate.tick()
        lines = [f"Render {self.render_rate.fps:5.1f} FPS",
                 f"Pose   {self.inference.rate.fps:5.1f} FPS"]
        if tracking is not None:
            lines.append(f"Pose   {tracking.pose_ms:5.1f} ms ({self.pose_box.currentText()})")
        seg = self.segmenter.latest.get()
        if seg is not None:
            lines.append(f"Seg    {self.segmenter.rate.fps:5.1f} FPS {seg.seg_ms:5.1f} ms")
        if self.renderer.garment is not None:
            lines.append(f"Warp   {self.renderer.stats.composite_ms:5.1f} ms")
        self.view.overlay_lines = lines

    def closeEvent(self, e):
        self.timer.stop()
        self.segmenter.stop()
        self.inference.stop()
        self.capture.stop()
        self.inference.join(timeout=2)
        self.segmenter.join(timeout=2)
        self.capture.join(timeout=2)
        super().closeEvent(e)
