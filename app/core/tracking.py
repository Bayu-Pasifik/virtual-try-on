"""InferenceThread: MediaPipe PoseLandmarker (+ optional multiclass segmenter) in VIDEO mode."""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from app.core.capture import LatestSlot

vision = mp.tasks.vision
BaseOptions = mp.tasks.BaseOptions

# Skeleton edges used for the debug overlay (MediaPipe pose indices).
POSE_EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
    (0, 11), (0, 12),
]

SEG_BODY_SKIN = 2
SEG_CLOTHES = 4


@dataclass
class TrackingResult:
    frame_index: int
    timestamp: float
    landmarks: np.ndarray | None  # (33, 4): x_px, y_px, z, visibility
    mask: np.ndarray | None = None  # uint8 category mask at segmenter resolution
    pose_ms: float = 0.0
    seg_ms: float = 0.0
    extra: dict = field(default_factory=dict)


class RateMeter:
    """Rolling frames-per-second over the last N timestamps."""

    def __init__(self, n: int = 30):
        self._t: deque[float] = deque(maxlen=n)

    def tick(self, t: float | None = None) -> None:
        self._t.append(time.perf_counter() if t is None else t)

    @property
    def fps(self) -> float:
        if len(self._t) < 2:
            return 0.0
        span = self._t[-1] - self._t[0]
        return (len(self._t) - 1) / span if span > 0 else 0.0


def create_pose(model_path: Path, mode=vision.RunningMode.VIDEO):
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=mode,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(opts)


def create_segmenter(model_path: Path, mode=vision.RunningMode.VIDEO):
    opts = vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=mode,
        output_category_mask=True,
        output_confidence_masks=False,
    )
    return vision.ImageSegmenter.create_from_options(opts)


def landmarks_to_array(pose_landmarks, width: int, height: int) -> np.ndarray:
    return np.array(
        [[lm.x * width, lm.y * height, lm.z, lm.visibility or 0.0] for lm in pose_landmarks],
        dtype=np.float32,
    )


def draw_skeleton(img: np.ndarray, lms: np.ndarray, min_vis: float = 0.5) -> None:
    for a, b in POSE_EDGES:
        if lms[a, 3] >= min_vis and lms[b, 3] >= min_vis:
            pa = tuple(int(v) for v in lms[a, :2])
            pb = tuple(int(v) for v in lms[b, :2])
            cv2.line(img, pa, pb, (0, 255, 128), 2, cv2.LINE_AA)
    for i in range(min(len(lms), 33)):
        if lms[i, 3] >= min_vis:
            cv2.circle(img, (int(lms[i, 0]), int(lms[i, 1])), 4, (0, 140, 255), -1, cv2.LINE_AA)


class InferenceThread(threading.Thread):
    """Pulls the newest frame from a source slot, runs pose (+ segmenter every N frames)."""

    def __init__(self, source: LatestSlot, pose_model: Path, seg_model: Path | None = None,
                 seg_every: int = 2, mirror: bool = True):
        super().__init__(daemon=True, name="InferenceThread")
        self.source = source
        self.pose_model = pose_model
        self.seg_model = seg_model
        self.seg_every = seg_every
        self.mirror = mirror
        self.latest = LatestSlot()
        self.rate = RateMeter()
        self.error: str | None = None
        self._stop_evt = threading.Event()
        self._swap_lock = threading.Lock()
        self._swap_pose: Path | None = None
        self.frame_errors = 0
        self.last_frame_error = ""
        self._last_ts_ms = -1
        self._last_mask = None

    def set_pose_model(self, path: Path) -> None:
        with self._swap_lock:
            self._swap_pose = path

    def _take_swap(self) -> Path | None:
        with self._swap_lock:
            swap, self._swap_pose = self._swap_pose, None
        return swap

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        try:
            pose = create_pose(self.pose_model)
            seg = create_segmenter(self.seg_model) if self.seg_model else None
        except Exception as e:  # model missing or invalid
            self.error = f"Gagal memuat model: {e}"
            return
        last_index = -1
        last_ts_ms = -1
        last_mask = None
        n = 0
        while not self._stop_evt.is_set():
            swap = self._take_swap()
            if swap is not None:
                try:
                    new_pose = create_pose(swap)
                except Exception as e:
                    self.error = f"Gagal memuat model: {e}"
                else:
                    pose.close()
                    pose, self.pose_model, self.error = new_pose, swap, None
                    last_ts_ms = -1
            frame = self.source.get()
            if frame is None or frame.index == last_index:
                time.sleep(0.002)
                continue
            last_index = frame.index
            mirrored = self.mirror  # read once: the flip and the label must agree
            try:
                n = self._process(frame, mirrored, pose, seg, n, last_ts_ms, last_mask)
            except Exception as e:  # keep tracking alive; a bad frame must not kill the thread
                self.frame_errors += 1
                self.last_frame_error = f"{type(e).__name__}: {e}"
            last_ts_ms = self._last_ts_ms
            last_mask = self._last_mask
        pose.close()
        if seg is not None:
            seg.close()

    def _process(self, frame, mirrored, pose, seg, n, last_ts_ms, last_mask) -> int:
        img = cv2.flip(frame.image, 1) if mirrored else frame.image
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = max(int(frame.timestamp * 1000), last_ts_ms + 1)  # strictly increasing
        self._last_ts_ms = ts_ms

        t0 = time.perf_counter()
        res = pose.detect_for_video(mp_img, ts_ms)
        t1 = time.perf_counter()
        lms = landmarks_to_array(res.pose_landmarks[0], w, h) if res.pose_landmarks else None

        seg_ms = 0.0
        if seg is not None and n % self.seg_every == 0:
            s0 = time.perf_counter()
            sres = seg.segment_for_video(mp_img, ts_ms)
            last_mask = sres.category_mask.numpy_view().copy()
            seg_ms = (time.perf_counter() - s0) * 1000
        self._last_mask = last_mask
        self.rate.tick()
        self.latest.put(TrackingResult(frame.index, frame.timestamp, lms, last_mask,
                                       (t1 - t0) * 1000, seg_ms, {"mirrored": mirrored}))
        return n + 1


@dataclass
class SegmentResult:
    frame_index: int
    timestamp: float
    mask: np.ndarray  # uint8 category mask (h, w) at the reduced input size
    mirrored: bool
    seg_ms: float


class SegmentThread(threading.Thread):
    """Multiclass segmenter on its own thread and rate.

    The model costs ~75-120 ms on CPU (docs/BENCHMARKS.md), so it must not block pose.
    Frames are downscaled first; the mask is upsampled when used.
    """

    def __init__(self, source: LatestSlot, model: Path, mirror: bool = True,
                 input_size: tuple[int, int] = (384, 216), min_interval: float = 0.0):
        super().__init__(daemon=True, name="SegmentThread")
        self.source = source
        self.model = model
        self.mirror = mirror
        self.input_size = input_size
        self.min_interval = min_interval
        self.latest = LatestSlot()
        self.rate = RateMeter(10)
        self.error: str | None = None
        self._stop_evt = threading.Event()

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        try:
            seg = create_segmenter(self.model)
        except Exception as e:
            self.error = f"Gagal memuat segmenter: {e}"
            return
        last_index, last_ts_ms = -1, -1
        while not self._stop_evt.is_set():
            frame = self.source.get()
            if frame is None or frame.index == last_index:
                time.sleep(0.005)
                continue
            last_index = frame.index
            mirrored = self.mirror
            small = cv2.resize(frame.image, self.input_size, interpolation=cv2.INTER_AREA)
            if mirrored:
                small = cv2.flip(small, 1)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            ts_ms = max(int(frame.timestamp * 1000), last_ts_ms + 1)
            last_ts_ms = ts_ms
            t0 = time.perf_counter()
            res = seg.segment_for_video(mp_img, ts_ms)
            mask = res.category_mask.numpy_view()
            mask = mask.reshape(mask.shape[:2]).copy()
            ms = (time.perf_counter() - t0) * 1000
            self.rate.tick()
            self.latest.put(SegmentResult(frame.index, frame.timestamp, mask, mirrored, ms))
            if self.min_interval:
                self._stop_evt.wait(self.min_interval)
        seg.close()
