"""Widget that shows the latest composited BGR frame, scaled to fit with letterboxing."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import QWidget


def bgr_to_qimage(img: np.ndarray) -> QImage:
    h, w = img.shape[:2]
    # Format_BGR888 avoids a cvtColor pass; .copy() detaches from the numpy buffer.
    return QImage(img.data, w, h, img.strides[0], QImage.Format.Format_BGR888).copy()


class VideoView(QWidget):
    dropped = Signal(object)  # QMimeData, handled by ingest later

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 360)
        self.setAcceptDrops(True)
        self._image: QImage | None = None
        self.overlay_lines: list[str] = []
        self.message: str | None = "Membuka kamera..."
        self.busy = False
        self._spin = 0

    def set_frame(self, img: np.ndarray) -> None:
        self._image = bgr_to_qimage(img)
        self.update()

    def target_rect(self) -> QRect:
        if self._image is None:
            return self.rect()
        iw, ih = self._image.width(), self._image.height()
        scale = min(self.width() / iw, self.height() / ih)
        w, h = int(iw * scale), int(ih * scale)
        return QRect((self.width() - w) // 2, (self.height() - h) // 2, w, h)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(18, 18, 20))
        if self._image is not None:
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(self.target_rect(), self._image)
        p.setFont(QFont("Segoe UI", 10))
        y = 22
        for line in self.overlay_lines:
            p.setPen(QColor(0, 0, 0))
            p.drawText(self.width() - 230 + 1, y + 1, line)
            p.setPen(QColor(120, 255, 160))
            p.drawText(self.width() - 230, y, line)
            y += 18
        if self.busy:
            self._spin = (self._spin + 1) % 40
            dots = "." * (1 + self._spin // 10)
            p.setFont(QFont("Segoe UI", 12))
            p.fillRect(QRect(12, self.height() - 44, 230, 32), QColor(0, 0, 0, 160))
            p.setPen(QColor(255, 210, 120))
            p.drawText(QRect(12, self.height() - 44, 230, 32), Qt.AlignmentFlag.AlignCenter,
                       f"Memproses baju{dots}")
        if self.message:
            p.setFont(QFont("Segoe UI", 14))
            p.setPen(QColor(230, 230, 230))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
        p.end()

    def dragEnterEvent(self, e):
        md = e.mimeData()
        if md.hasImage() or md.hasUrls() or md.hasText():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.dropped.emit(e.mimeData())
        e.acceptProposedAction()
