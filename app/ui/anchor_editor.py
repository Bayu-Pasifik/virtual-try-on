"""Dialog to drag the four garment anchors (LS, RS, RH, LH) by hand."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QGraphicsEllipseItem, QGraphicsItem,
                               QGraphicsPolygonItem, QGraphicsScene, QGraphicsSimpleTextItem,
                               QGraphicsView, QLabel, QVBoxLayout)

from app.core.mapping import ANCHOR_ORDER

LABELS = {"LS": "Bahu kiri", "RS": "Bahu kanan", "RH": "Pinggang kanan", "LH": "Pinggang kiri"}


def bgra_to_pixmap(img: np.ndarray) -> QPixmap:
    h, w = img.shape[:2]
    # Checkerboard behind transparent pixels so the cutout edge is visible.
    yy, xx = np.mgrid[0:h, 0:w]
    checker = np.where(((yy // 16) + (xx // 16)) % 2 == 0, 200, 160).astype(np.uint8)
    a = img[..., 3:4].astype(np.float32) / 255
    rgb = img[..., :3].astype(np.float32) * a + checker[..., None] * (1 - a)
    rgb = np.ascontiguousarray(rgb.astype(np.uint8))
    q = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_BGR888)
    return QPixmap.fromImage(q.copy())


class Handle(QGraphicsEllipseItem):
    def __init__(self, name: str, pos: QPointF, radius: float, on_move):
        super().__init__(-radius, -radius, 2 * radius, 2 * radius)
        self.name = name
        self._on_move = on_move
        self.setPos(pos)
        self.setBrush(QBrush(QColor(0, 200, 120)))
        self.setPen(QPen(QColor(255, 255, 255), radius * 0.25))
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable
                      | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setZValue(10)
        label = QGraphicsSimpleTextItem(name, self)
        label.setBrush(QBrush(QColor(255, 80, 80)))
        f = label.font()
        f.setPointSizeF(radius * 1.2)
        f.setBold(True)
        label.setFont(f)
        label.setPos(radius * 1.2, -radius * 1.2)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self._on_move()
        return super().itemChange(change, value)


class AnchorEditor(QDialog):
    def __init__(self, image: np.ndarray, anchors: dict[str, list[float]], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Edit anchor baju")
        self.resize(700, 800)
        h, w = image.shape[:2]
        self.scene = QGraphicsScene(self)
        self.scene.addPixmap(bgra_to_pixmap(image))
        self.scene.setSceneRect(QRectF(0, 0, w, h))
        radius = max(w, h) / 80
        self.quad = QGraphicsPolygonItem()
        self.quad.setPen(QPen(QColor(0, 200, 120), radius * 0.3, Qt.PenStyle.DashLine))
        self.scene.addItem(self.quad)
        self.handles: dict[str, Handle] = {}
        for name in ANCHOR_ORDER:
            x, y = anchors[name]
            hd = Handle(name, QPointF(x, y), radius, self._update_quad)
            hd.setToolTip(LABELS[name])
            self.scene.addItem(hd)
            self.handles[name] = hd
        self._update_quad()

        self.view = QGraphicsView(self.scene)
        self.view.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.view.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Geser titik ke tepi bahu (LS/RS) dan ujung bawah badan (LH/RH). "
                             "L = sisi kiri pemakai (kanan gambar)."))
        lay.addWidget(self.view, 1)
        lay.addWidget(buttons)

    def showEvent(self, e):
        super().showEvent(e)
        self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def _update_quad(self) -> None:
        if len(getattr(self, "handles", {})) == len(ANCHOR_ORDER):
            self.quad.setPolygon(QPolygonF([self.handles[n].pos() for n in ANCHOR_ORDER]))

    def anchors(self) -> dict[str, list[float]]:
        rect = self.scene.sceneRect()
        out = {}
        for n in ANCHOR_ORDER:
            p = self.handles[n].pos()
            out[n] = [float(min(max(p.x(), rect.left()), rect.right())),
                      float(min(max(p.y(), rect.top()), rect.bottom()))]
        return out
