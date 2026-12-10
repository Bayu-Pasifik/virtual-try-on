"""Side panel: wardrobe thumbnails, delete, and fit sliders."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QFormLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMenu, QPushButton, QSlider, QVBoxLayout, QWidget)

from app.garment.wardrobe import Wardrobe, WardrobeItem

# userAdjust key -> (label, min, max, slider steps)
SLIDERS = {
    "scale": ("Skala", 0.7, 1.4, 140),
    "offsetY": ("Posisi Y", -0.3, 0.3, 120),
    "widthMul": ("Lebar", 0.7, 1.5, 160),
}


class WardrobePanel(QWidget):
    selected = Signal(str)            # item id ("" = none)
    delete_requested = Signal(str)
    adjust_changed = Signal(str, dict)  # item id, userAdjust

    def __init__(self, wardrobe: Wardrobe, parent=None):
        super().__init__(parent)
        self.wardrobe = wardrobe
        self.setFixedWidth(260)
        self._items: dict[str, WardrobeItem] = {}
        self._updating = False

        self.list = QListWidget()
        self.list.setViewMode(QListWidget.ViewMode.IconMode)
        self.list.setIconSize(QSize(96, 110))
        self.list.setGridSize(QSize(112, 130))
        self.list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list.setMovement(QListWidget.Movement.Static)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)
        self.list.currentItemChanged.connect(self._current_changed)
        QShortcut(QKeySequence.StandardKey.Delete, self.list, activated=self._delete_current)


        self.sliders: dict[str, QSlider] = {}
        form = QFormLayout()
        for key, (label, lo, hi, steps) in SLIDERS.items():
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(0, steps)
            s.valueChanged.connect(self._slider_moved)
            self.sliders[key] = s
            form.addRow(label, s)
        self.reset_btn = QPushButton("Reset ukuran")
        self.reset_btn.clicked.connect(self._reset_adjust)

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("<b>Wardrobe</b>"))
        lay.addWidget(self.list, 1)
        lay.addWidget(QLabel("<b>Adjust</b>"))
        lay.addLayout(form)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.reset_btn)
        lay.addLayout(row)
        self.set_adjust_enabled(False)

    # --- list ---------------------------------------------------------------------------
    def reload(self, select_id: str | None = None) -> None:
        current = select_id if select_id is not None else self.current_id()
        self.list.blockSignals(True)
        self.list.clear()
        self._items = {}
        for item in self.wardrobe.items():
            self._items[item.id] = item
            pix = QPixmap(str(self.wardrobe.thumbnail_path(item)))
            pix = pix.scaled(96, 110, Qt.AspectRatioMode.KeepAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
            li = QListWidgetItem(QIcon(pix), "")
            li.setData(Qt.ItemDataRole.UserRole, item.id)
            li.setToolTip(item.source)
            self.list.addItem(li)
        self.list.blockSignals(False)
        if current:
            self.select(current)

    def ids(self) -> list[str]:
        return [self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())]

    def current_id(self) -> str:
        li = self.list.currentItem()
        return li.data(Qt.ItemDataRole.UserRole) if li else ""

    def select(self, item_id: str) -> None:
        ids = self.ids()
        if item_id in ids:
            self.list.setCurrentRow(ids.index(item_id))

    def step(self, delta: int) -> None:
        n = self.list.count()
        if n:
            row = self.list.currentRow()
            self.list.setCurrentRow((row + delta) % n if row >= 0 else 0)

    def _current_changed(self, cur, _prev) -> None:
        item_id = cur.data(Qt.ItemDataRole.UserRole) if cur else ""
        self._load_adjust(self._items.get(item_id))
        self.selected.emit(item_id)

    def _menu(self, pos) -> None:
        li = self.list.itemAt(pos)
        if li is None:
            return
        menu = QMenu(self)
        act = menu.addAction("Hapus")
        if menu.exec(self.list.mapToGlobal(pos)) == act:
            self.delete_requested.emit(li.data(Qt.ItemDataRole.UserRole))

    def _delete_current(self) -> None:
        if self.current_id():
            self.delete_requested.emit(self.current_id())

    # --- adjust -------------------------------------------------------------------------
    def set_adjust_enabled(self, on: bool) -> None:
        for s in self.sliders.values():
            s.setEnabled(on)
        self.reset_btn.setEnabled(on)

    @staticmethod
    def _to_slider(key: str, value: float) -> int:
        _, lo, hi, steps = SLIDERS[key]
        return int(round((min(max(value, lo), hi) - lo) / (hi - lo) * steps))

    @staticmethod
    def _from_slider(key: str, pos: int) -> float:
        _, lo, hi, steps = SLIDERS[key]
        return round(lo + (hi - lo) * pos / steps, 4)

    def _load_adjust(self, item: WardrobeItem | None) -> None:
        self._updating = True
        self.set_adjust_enabled(item is not None)
        adjust = item.userAdjust if item else {"scale": 1.0, "offsetY": 0.0, "widthMul": 1.0}
        for key, s in self.sliders.items():
            s.setValue(self._to_slider(key, adjust.get(key, 1.0 if key != "offsetY" else 0.0)))
        self._updating = False

    def current_adjust(self) -> dict[str, float]:
        return {k: self._from_slider(k, s.value()) for k, s in self.sliders.items()}

    def _slider_moved(self, _v) -> None:
        if self._updating:
            return
        item = self._items.get(self.current_id())
        if item is None:
            return
        item.userAdjust = self.current_adjust()
        self.adjust_changed.emit(item.id, item.userAdjust)

    def _reset_adjust(self) -> None:
        item = self._items.get(self.current_id())
        if item is None:
            return
        item.userAdjust = {"scale": 1.0, "offsetY": 0.0, "widthMul": 1.0}
        self._load_adjust(item)
        self.adjust_changed.emit(item.id, item.userAdjust)
