"""Garment preparation pipeline and its Qt worker.

ingest (bytes/url/file) -> cutout (BiRefNet / rembg / existing alpha) -> anchors.
Storing the result (wardrobe) is the caller's job.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass

import numpy as np

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from app.core import paths
from app.garment import anchors as anc
from app.garment import ingest
from app.garment.cutout import Cutout, crop_to_alpha


@dataclass
class PrepareResult:
    garment: np.ndarray                # BGRA cutout
    anchors: dict[str, list[float]]
    gtype: str                         # "flatlay" | "worn"
    source: str
    original: np.ndarray | bytes       # encoded bytes when available, else decoded image
    backend: str
    low_res: bool
    seconds: float


def prepare(src: ingest.Source, cutout: Cutout, detect_worn: bool = True) -> PrepareResult:
    """Load, classify (worn vs flat-lay), cut out and anchor a garment image."""
    t0 = time.perf_counter()
    loaded = ingest.load(src)
    original = loaded.raw if loaded.raw is not None else loaded.image
    bgr = loaded.image[..., :3] if loaded.image.ndim == 3 else loaded.image
    lms = None
    if detect_worn:
        lms = anc.detect_pose_image(bgr, paths.mediapipe_dir() / "pose_landmarker_full.task")
    if anc.classify(lms) == "worn":
        alpha, backend = cutout.alpha(loaded.image)
        clothes = anc.clothes_mask(bgr, paths.mediapipe_dir() / "selfie_multiclass_256x256.tflite")
        bgra = anc.isolate_worn_garment(
            np.dstack([bgr, alpha]), clothes, max_y=anc.top_garment_limit(lms))
        garment, (ox, oy) = crop_to_alpha(bgra)
        anchors = {k: [x - ox, y - oy] for k, (x, y) in anc.worn_anchors(lms).items()}
        gtype = "worn"
    else:
        cut = cutout(loaded.image)
        garment, backend = cut.image, cut.backend
        anchors = anc.scan_flatlay(garment)
        gtype = "flatlay"
    return PrepareResult(garment, anchors, gtype, loaded.source, original, backend,
                         loaded.low_res, time.perf_counter() - t0)


class _Signals(QObject):
    done = Signal(object)    # PrepareResult
    failed = Signal(str)


class PrepareTask(QRunnable):
    def __init__(self, src: ingest.Source, cutout: Cutout):
        super().__init__()
        self.src, self.cutout = src, cutout
        self.signals = _Signals()

    def run(self) -> None:
        try:
            self.signals.done.emit(prepare(self.src, self.cutout))
        except (ingest.IngestError, anc.AnchorError) as e:
            self.signals.failed.emit(str(e))
        except Exception as e:
            traceback.print_exc()
            self.signals.failed.emit(f"{type(e).__name__}: {e}")


class GarmentService(QObject):
    """Runs PrepareTask on a single-thread pool (GPU model is not shared across threads)."""
    started = Signal(str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, cutout: Cutout | None = None, parent=None):
        super().__init__(parent)
        self.cutout = cutout or Cutout()
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.pending = 0

    def submit(self, src: ingest.Source) -> None:
        task = PrepareTask(src, self.cutout)
        task.signals.done.connect(self._done)
        task.signals.failed.connect(self._failed)
        self.pending += 1
        self.started.emit(src.value or src.kind)
        self.pool.start(task)

    def _done(self, res: PrepareResult) -> None:
        self.pending -= 1
        self.finished.emit(res)

    def _failed(self, msg: str) -> None:
        self.pending -= 1
        self.failed.emit(msg)
