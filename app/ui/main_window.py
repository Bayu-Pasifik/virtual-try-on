"""Main window: camera controls, video view, render loop."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import cv2
from PySide6.QtCore import QProcess, Qt, QTimer
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout,
                               QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton,
                               QVBoxLayout, QWidget)

from app.core import paths
from app.core.capture import CaptureThread, StaticSource, list_cameras
from app.core.renderer import Garment, GarmentRenderer
from app.core.settings import Settings
from app.core.tracking import InferenceThread, RateMeter, SegmentThread, draw_skeleton
from app.garment import ingest
from app.garment.service import GarmentService, PrepareResult
from app.garment.wardrobe import Wardrobe
from app.ui.wardrobe_panel import WardrobePanel
from app.ui.video_view import VideoView

DARK_QSS = """
QWidget { background: #1b1b1f; color: #e6e6e6; font-family: 'Segoe UI'; font-size: 10pt; }
QComboBox, QPushButton { background: #2a2a30; border: 1px solid #3a3a42; padding: 4px 8px; border-radius: 4px; }
QCheckBox::indicator { width: 14px; height: 14px; }
QLineEdit { background: #2a2a30; border: 1px solid #3a3a42; padding: 4px; border-radius: 4px; }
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


def hd_available() -> bool:
    """HD snapshot needs torch + diffusers; the packaged CPU build ships without them."""
    import importlib.util
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "diffusers"))


class MainWindow(QMainWindow):
    def __init__(self, camera_index: int | None = None, pose_variant: str | None = None,
                 image: str | None = None, garment: str | None = None):
        super().__init__()
        self.settings = Settings(paths.settings_file())
        camera_index = self.settings["camera"] if camera_index is None else camera_index
        pose_variant = pose_variant or self.settings["pose"]
        self._restart_args: list[str] = []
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
        self.mirror_box.setChecked(self.settings["mirror"])
        self.skeleton_box = QCheckBox("Skeleton")
        self.skeleton_box.setChecked(self.settings["skeleton"])
        self.shading_box = QCheckBox("Shading")
        self.pose_box = QComboBox()
        self.pose_box.addItems(["full", "lite"])
        self.pose_box.setCurrentText(pose_variant)
        self.status = QLabel("")
        self.open_btn = QPushButton("Buka gambar baju…")
        self.shot_btn = QPushButton("📷 Screenshot")
        self.anchor_btn = QPushButton("📍 Edit Anchor")
        self.hd_btn = QPushButton("✨ HD Snapshot")
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText("URL gambar baju, lalu Enter")
        self.url_edit.setMinimumWidth(260)

        bar = QHBoxLayout()
        for w in (QLabel("Kamera:"), self.camera_box, self.mirror_box, self.skeleton_box,
                  self.shading_box, QLabel("Pose:"), self.pose_box):
            bar.addWidget(w)
        bar.addStretch(1)
        bar.addWidget(self.status)
        bar.addWidget(self.open_btn)
        bar.addWidget(self.url_edit)
        bar.addWidget(self.shot_btn)
        bar.addWidget(self.anchor_btn)
        bar.addWidget(self.hd_btn)
        self.wardrobe = Wardrobe(paths.wardrobe_dir())
        self.panel = WardrobePanel(self.wardrobe)
        left = QVBoxLayout()
        left.addLayout(bar)
        left.addWidget(self.view, 1)
        root = QHBoxLayout()
        root.addLayout(left, 1)
        root.addWidget(self.panel)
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
            mirror=self.mirror_box.isChecked(),
        )
        self.inference.start()
        self.segmenter = SegmentThread(
            self.capture.latest, paths.mediapipe_dir() / "selfie_multiclass_256x256.tflite",
            mirror=self.mirror_box.isChecked())
        self.segmenter.start()

        self.camera_box.currentIndexChanged.connect(self._camera_changed)
        self.mirror_box.toggled.connect(self._set_mirror)
        self.pose_box.currentTextChanged.connect(self._pose_changed)
        self.skeleton_box.toggled.connect(lambda on: self.settings.set("skeleton", on))
        self.shot_btn.clicked.connect(self.screenshot)
        self.anchor_btn.clicked.connect(self.edit_anchors)
        from app.hd.service import HDService
        self.hd = HDService(parent=self)
        self.hd.progress.connect(lambda i, n: self.status.setText(f"HD snapshot: langkah {i}/{n}"))
        self.hd.finished.connect(self._hd_done)
        self.hd.failed.connect(self._hd_failed)
        self.hd_btn.clicked.connect(self.hd_snapshot)
        if not hd_available():
            self.hd_btn.setEnabled(False)
            self.hd_btn.setToolTip("HD snapshot butuh PyTorch CUDA + diffusers (setup.bat gpu)")
        self.last_raw = None
        self.last_hd = None
        self.last_prepared = None
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self.screenshot)
        self.last_composed = None
        self._lms = None
        menu = self.menuBar().addMenu("Settings")
        menu.addAction("Lokasi data…", self.choose_data_dir)
        menu.addAction("Buka folder data", lambda: self._open_folder(paths.data_dir()))
        menu.addAction("Buka folder screenshot", lambda: self._open_folder(paths.screenshots_dir()))
        menu.addAction("Galeri HD", lambda: self._open_folder(paths.hd_dir()))
        QShortcut(QKeySequence("M"), self, activated=self.mirror_box.toggle)

        self.service = GarmentService(parent=self)
        self.service.started.connect(self._prepare_started)
        self.service.finished.connect(self._prepare_done)
        self.service.failed.connect(self._prepare_failed)
        self.view.dropped.connect(self._on_mime)
        QShortcut(QKeySequence.StandardKey.Paste, self,
                  activated=lambda: self._on_mime(QGuiApplication.clipboard().mimeData()))
        self.open_btn.clicked.connect(self._pick_file)
        self.url_edit.returnPressed.connect(self._submit_url)

        self.renderer = GarmentRenderer()
        if garment:
            self.renderer.set_garment(load_garment_file(garment))
        self.current_id = ""
        self.shading_box.toggled.connect(self._set_shading)
        self.panel.selected.connect(self.select_garment)
        self.panel.delete_requested.connect(self.delete_garment)
        self.panel.adjust_changed.connect(self._adjust_changed)
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, activated=lambda: self.panel.step(1))
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, activated=lambda: self.panel.step(-1))
        self.panel.reload()
        if not garment and self.panel.ids():
            last = self.settings["lastGarment"]
            self.panel.select(last if last in self.panel.ids() else self.panel.ids()[0])

        self.render_rate = RateMeter()
        self._last_index = -1
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.render)
        self.timer.start(16)

    # --- garment input --------------------------------------------------------------------
    def submit_source(self, src: ingest.Source | None) -> None:
        if src is None:
            self.status.setText("Tidak ada gambar atau URL gambar yang dikenali")
            return
        self.service.submit(src)

    def _on_mime(self, md) -> None:
        self.submit_source(ingest.source_from_mime(md) if md is not None else None)

    def _pick_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Pilih gambar baju", "",
                                              "Gambar (*.png *.jpg *.jpeg *.webp *.bmp)")
        if path:
            self.submit_source(ingest.Source("file", value=path))

    def _submit_url(self) -> None:
        text = self.url_edit.text().strip()
        if not text:
            return
        self.url_edit.clear()
        if ingest.file_from_url(text) or (len(text) > 2 and text[1] == ":"):
            self.submit_source(ingest.Source("file", value=ingest.file_from_url(text) or text))
        elif ingest.looks_like_url(text):
            self.submit_source(ingest.Source("url", value=text))
        else:
            self.submit_source(None)

    def _prepare_started(self, what: str) -> None:
        self.status.setText("Memproses baju…")
        self.view.busy = True

    def _prepare_done(self, res: PrepareResult) -> None:
        self.view.busy = self.service.pending > 0
        item = self.wardrobe.add(res.garment, res.anchors, res.source, res.gtype, res.original)
        self.panel.reload(select_id=item.id)   # selecting it loads it into the renderer
        note = " (resolusi rendah)" if res.low_res else ""
        self.status.setText(f"Siap dalam {res.seconds:.1f} s via {res.backend}{note}")
        self.last_prepared = res

    def _prepare_failed(self, msg: str) -> None:
        self.view.busy = self.service.pending > 0
        self.status.setText(f"Gagal: {msg}")

    # --- wardrobe ---------------------------------------------------------------------------
    def select_garment(self, item_id: str) -> None:
        self.current_id = item_id
        self.settings.set("lastGarment", item_id)
        item = self.wardrobe.get(item_id) if item_id else None
        if item is None:
            self.renderer.set_garment(None)
            return
        self.renderer.set_garment(Garment(self.wardrobe.load_image(item), item.anchors))
        self._apply_adjust(item.userAdjust)

    def edit_anchors(self, dialog_factory=None) -> bool:
        """Open the anchor editor for the selected garment; save on OK."""
        from app.ui.anchor_editor import AnchorEditor

        item = self.wardrobe.get(self.current_id) if self.current_id else None
        if item is None:
            self.status.setText("Pilih baju dulu")
            return False
        dlg = (dialog_factory or AnchorEditor)(self.wardrobe.load_image(item), item.anchors, self)
        if not dlg.exec():
            return False
        item.anchors = dlg.anchors()
        self.wardrobe.save_meta(item)
        self.select_garment(item.id)
        self.status.setText("Anchor disimpan")
        return True

    # --- HD snapshot ------------------------------------------------------------------------------
    def hd_snapshot(self) -> bool:
        from app.hd.service import SnapshotJob
        from app.core.mapping import torso_visible

        if self.renderer.garment is None:
            self.status.setText("Pilih baju dulu")
            return False
        if self.last_raw is None or not torso_visible(self._lms) or self._last_seg is None:
            self.status.setText("HD snapshot butuh badan terlihat (bahu sampai pinggang)")
            return False
        job = SnapshotJob(self.last_raw.copy(), self.renderer.garment.image, self._lms.copy(),
                          self._last_seg.copy())
        if not self.hd.submit(job):
            self.status.setText("HD snapshot masih berjalan…")
            return False
        self.hd_btn.setEnabled(False)
        self.status.setText("HD snapshot: memuat model (pertama kali bisa lama)…")
        return True

    def _hd_done(self, res) -> None:
        self.hd_btn.setEnabled(hd_available())
        self.last_hd = res
        self.status.setText(f"HD selesai {res.seconds:.1f} s, VRAM {res.peak_vram_gb:.1f} GB: {res.path.name}")
        if not getattr(self, "_headless", False):
            from app.ui.hd_dialog import HDDialog
            HDDialog(res.image, res.path, self).show()

    def _hd_failed(self, msg: str) -> None:
        self.hd_btn.setEnabled(hd_available())
        self.status.setText(f"HD gagal: {msg}")

    def delete_garment(self, item_id: str) -> None:
        ids = self.panel.ids()
        nxt = ""
        if item_id in ids and len(ids) > 1:
            i = ids.index(item_id)
            nxt = ids[i + 1] if i + 1 < len(ids) else ids[i - 1]
        self.wardrobe.remove(item_id)
        self.panel.reload(select_id=nxt)
        if not nxt:
            self.select_garment("")

    def _apply_adjust(self, adjust: dict) -> None:
        p = self.renderer.params
        p.scale = adjust.get("scale", 1.0)
        p.offset_y = adjust.get("offsetY", 0.0)
        p.width_mul = adjust.get("widthMul", 1.0)

    def _adjust_changed(self, item_id: str, adjust: dict) -> None:
        self._apply_adjust(adjust)
        item = self.wardrobe.get(item_id)
        if item is not None:
            item.userAdjust = dict(adjust)
            self.wardrobe.save_meta(item)

    @staticmethod
    def _pose_path(variant: str):
        return paths.mediapipe_dir() / f"pose_landmarker_{variant}.task"

    def _set_mirror(self, on: bool) -> None:
        self.inference.mirror = on
        self.segmenter.mirror = on
        self.settings.set("mirror", on)

    def _set_shading(self, on: bool) -> None:
        self.renderer.shading_enabled = on

    def _camera_changed(self, _i) -> None:
        idx = self.camera_box.currentData()
        if idx is not None and idx >= 0:
            self.capture.switch_camera(idx)
            self.settings.set("camera", idx)

    def _pose_changed(self, variant: str) -> None:
        self.inference.set_pose_model(self._pose_path(variant))
        self.settings.set("pose", variant)

    # --- screenshot / data folder -------------------------------------------------------------
    def screenshot(self):
        if self.last_composed is None:
            self.status.setText("Belum ada frame")
            return None
        out = paths.screenshots_dir() / f"tryon_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), self.last_composed)
        self.status.setText(f"Screenshot: {out.name}")
        return out

    @staticmethod
    def _open_folder(path) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def choose_data_dir(self) -> None:
        new = QFileDialog.getExistingDirectory(self, "Pilih folder data baru (kosong)",
                                               str(paths.data_dir().parent))
        if not new:
            return
        self.relocate_data(new)

    def relocate_data(self, new: str, restart: bool = True) -> bool:
        # Stop everything that holds files in the data folder before moving it.
        self.shutdown()
        try:
            dest = paths.relocate_data(Path(new))
        except (paths.RelocateError, OSError) as e:
            QMessageBox.warning(self, "Lokasi data", f"Gagal memindahkan data:\n{e}")
            self._restart_args = sys.argv[1:]
            self._restart()
            return False
        self.status.setText(f"Data dipindah ke {dest}")
        if restart:
            self._restart_args = sys.argv[1:]
            self._restart()
        return True

    def _restart(self) -> None:
        if getattr(sys, "frozen", False):
            QProcess.startDetached(sys.executable, self._restart_args)
        else:
            QProcess.startDetached(sys.executable, ["-m", "app.main", *self._restart_args],
                                   str(paths.app_root()))
        QApplication.quit()

    def compose(self, frame, tracking):
        """Mirrored frame + garment. Debug skeleton is drawn separately in render()."""
        img = cv2.flip(frame.image, 1) if self.mirror_box.isChecked() else frame.image.copy()
        self.last_raw = img.copy()          # person without overlay, for HD snapshot
        self._last_seg = None
        lms = None
        if tracking is not None and tracking.extra.get("mirrored") == self.mirror_box.isChecked():
            lms = tracking.landmarks
        seg = self.segmenter.latest.get()
        mask = seg.mask if seg is not None and seg.mirrored == self.mirror_box.isChecked() else None
        self._last_seg = mask
        self.renderer.render(img, lms, tracking.timestamp if tracking else frame.timestamp, mask)
        self._lms = lms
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
        composed = self.compose(frame, tracking)
        self.last_composed = composed           # screenshots get the clean frame
        shown = composed
        if self._lms is not None and self.skeleton_box.isChecked():
            shown = composed.copy()
            draw_skeleton(shown, self._lms)
        self.view.set_frame(shown)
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
        self.shutdown()
        super().closeEvent(e)

    def shutdown(self) -> None:
        if not self.timer.isActive() and not self.capture.is_alive():
            return
        self.timer.stop()
        self.service.pool.waitForDone(3000)
        self.hd.pool.waitForDone(1000)
        self.segmenter.stop()
        self.inference.stop()
        self.capture.stop()
        self.inference.join(timeout=5)
        self.segmenter.join(timeout=5)
        self.capture.join(timeout=5)
