"""HD snapshot worker: builds the mask from the frozen frame, runs CatVTON off the UI thread,
saves the result to <data>/hd/."""
from __future__ import annotations

import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from app.core import paths


@dataclass
class SnapshotJob:
    frame: np.ndarray            # BGR, as displayed (mirrored if mirror is on)
    garment: np.ndarray          # BGRA cutout
    landmarks: np.ndarray        # (33, 4) for frame
    category_mask: np.ndarray    # multiclass mask aligned with frame (any size)
    steps: int = 30


@dataclass
class SnapshotResult:
    image: np.ndarray
    path: Path
    seconds: float
    peak_vram_gb: float


def save_result(img: np.ndarray, folder: Path | None = None) -> Path:
    folder = folder or paths.hd_dir()
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"hd_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return out


def gallery(folder: Path | None = None) -> list[Path]:
    """Saved HD results, newest first."""
    folder = folder or paths.hd_dir()
    return sorted(folder.glob("hd_*.jpg"), reverse=True) if folder.is_dir() else []


class _Signals(QObject):
    progress = Signal(int, int)
    done = Signal(object)
    failed = Signal(str)


class _Task(QRunnable):
    def __init__(self, model, job: SnapshotJob):
        super().__init__()
        self.model, self.job = model, job
        self.signals = _Signals()

    def run(self) -> None:
        from app.hd.catvton import upper_body_mask
        try:
            j = self.job
            h, w = j.frame.shape[:2]
            mask = upper_body_mask(j.category_mask, j.landmarks, (w, h))
            res = self.model(j.frame, j.garment, mask, steps=j.steps,
                             progress=lambda i, n: self.signals.progress.emit(i, n))
            path = save_result(res.image)
            self.signals.done.emit(SnapshotResult(res.image, path, res.seconds, res.peak_vram_gb))
        except Exception as e:
            traceback.print_exc()
            self.signals.failed.emit(f"{type(e).__name__}: {e}")


class HDService(QObject):
    progress = Signal(int, int)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, model=None, parent=None):
        super().__init__(parent)
        self._model = model
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.busy = False

    @property
    def model(self):
        if self._model is None:
            from app.hd.catvton import CatVTON
            self._model = CatVTON()
        return self._model

    def submit(self, job: SnapshotJob) -> bool:
        if self.busy:
            return False
        self.busy = True
        t = _Task(self.model, job)
        t.signals.progress.connect(self.progress)
        t.signals.done.connect(self._done)
        t.signals.failed.connect(self._failed)
        self.pool.start(t)
        return True

    def _done(self, r) -> None:
        self.busy = False
        self.finished.emit(r)

    def _failed(self, msg: str) -> None:
        self.busy = False
        self.failed.emit(msg)
