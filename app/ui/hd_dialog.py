"""Window showing one HD snapshot result."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout


class HDDialog(QDialog):
    def __init__(self, image: np.ndarray, path: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"HD Snapshot — {path.name}")
        h, w = image.shape[:2]
        rgb = np.ascontiguousarray(image)
        q = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_BGR888).copy()
        label = QLabel()
        label.setPixmap(QPixmap.fromImage(q).scaled(960, 720, Qt.AspectRatioMode.KeepAspectRatio,
                                                   Qt.TransformationMode.SmoothTransformation))
        open_btn = QPushButton("Buka folder")
        open_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent))))
        close_btn = QPushButton("Tutup")
        close_btn.clicked.connect(self.close)
        row = QHBoxLayout()
        row.addWidget(QLabel(f"Disimpan: {path}"))
        row.addStretch(1)
        row.addWidget(open_btn)
        row.addWidget(close_btn)
        lay = QVBoxLayout(self)
        lay.addWidget(label, 1)
        lay.addLayout(row)
