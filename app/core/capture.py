"""Webcam capture on a background thread with a single "latest frame" slot."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Frame:
    image: np.ndarray  # BGR, HxWx3
    index: int
    timestamp: float  # time.monotonic()


class LatestSlot:
    """Thread-safe holder for the newest item; old items are dropped, never queued."""

    def __init__(self):
        self._lock = threading.Lock()
        self._item = None

    def put(self, item) -> None:
        with self._lock:
            self._item = item

    def get(self):
        with self._lock:
            return self._item


class StaticSource(threading.Thread):
    """Test stand-in for CaptureThread: repeats one image at a fixed rate."""

    def __init__(self, image: np.ndarray, fps: float = 30.0, size: tuple[int, int] = (1280, 720)):
        super().__init__(daemon=True, name="StaticSource")
        ih, iw = image.shape[:2]
        scale = min(size[0] / iw, size[1] / ih)
        resized = cv2.resize(image, (int(iw * scale), int(ih * scale)))
        canvas = np.zeros((size[1], size[0], 3), np.uint8)
        y, x = (size[1] - resized.shape[0]) // 2, (size[0] - resized.shape[1]) // 2
        canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        self.image = canvas
        self.period = 1.0 / fps
        self.latest = LatestSlot()
        self.connected = True
        self.error: str | None = None
        self.backend_name = "image"
        self._stop_evt = threading.Event()

    def switch_camera(self, index: int) -> None:
        pass

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        i = 0
        next_t = time.perf_counter()
        while not self._stop_evt.is_set():
            next_t += self.period
            time.sleep(max(next_t - time.perf_counter(), 0))  # high-res sleep on Python 3.11+
            i += 1
            self.latest.put(Frame(self.image, i, time.monotonic()))


def list_cameras(max_index: int = 5) -> list[int]:
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            found.append(i)
        cap.release()
    return found


class CaptureThread(threading.Thread):
    """Reads frames continuously; reconnects if the camera disappears."""

    def __init__(self, camera_index: int = 0, width: int = 1280, height: int = 720,
                 backends: tuple[int, ...] = (cv2.CAP_MSMF, cv2.CAP_DSHOW),
                 reconnect_delay: float = 1.0):
        super().__init__(daemon=True, name="CaptureThread")
        self.camera_index = camera_index
        self.width, self.height = width, height
        self.backends = backends
        self.backend_name = ""
        self.reconnect_delay = reconnect_delay
        self.disconnect_after = 2.0
        self.latest = LatestSlot()
        self.connected = False
        self.error: str | None = None
        self._stop_evt = threading.Event()
        self._switch_to: int | None = None
        self._index = 0

    def switch_camera(self, index: int) -> None:
        self._switch_to = index

    def stop(self) -> None:
        self._stop_evt.set()

    def _open(self) -> cv2.VideoCapture | None:
        # MSMF first: on tested webcams it delivers ~75% more frames at 720p than DSHOW.
        for backend in self.backends:
            cap = cv2.VideoCapture(self.camera_index, backend)
            if cap.isOpened():
                self.backend_name = cap.getBackendName()
                break
            cap.release()
        else:
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def run(self) -> None:
        cap = None
        last_ok = time.monotonic()
        while not self._stop_evt.is_set():
            if self._switch_to is not None:
                self.camera_index, self._switch_to = self._switch_to, None
                if cap is not None:
                    cap.release()
                    cap = None
            if cap is None:
                cap = self._open()
                if cap is None:
                    self.connected = False
                    self.error = f"Kamera {self.camera_index} tidak ditemukan"
                    self._stop_evt.wait(self.reconnect_delay)
                    continue
                self.connected, self.error = True, None
                last_ok = time.monotonic()
            ok, img = cap.read()
            if not ok or img is None:
                # MSMF often fails the first reads while the device warms up; only give up
                # after no frame for disconnect_after seconds (unplugged or taken by another app).
                time.sleep(0.01)
                if time.monotonic() - last_ok > self.disconnect_after:
                    cap.release()
                    cap = None
                    self.connected = False
                    self.error = f"Kamera {self.camera_index} terputus"
                continue
            last_ok = time.monotonic()
            self._index += 1
            self.latest.put(Frame(img, self._index, time.monotonic()))
        if cap is not None:
            cap.release()
        self.connected = False
