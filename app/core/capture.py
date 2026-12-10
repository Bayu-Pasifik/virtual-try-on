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
        failures = 0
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
                self.connected, self.error, failures = True, None, 0
            ok, img = cap.read()
            if not ok or img is None:
                failures += 1
                if failures >= 10:  # camera unplugged or busy
                    cap.release()
                    cap = None
                    self.connected = False
                    self.error = f"Kamera {self.camera_index} terputus"
                continue
            failures = 0
            self._index += 1
            self.latest.put(Frame(img, self._index, time.monotonic()))
        if cap is not None:
            cap.release()
        self.connected = False
