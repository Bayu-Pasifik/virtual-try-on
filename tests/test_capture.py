import threading
import time

from app.core.capture import CaptureThread, LatestSlot


def test_latest_slot_keeps_newest_only():
    s = LatestSlot()
    assert s.get() is None
    for i in range(5):
        s.put(i)
    assert s.get() == 4


def test_latest_slot_threaded():
    s = LatestSlot()
    threads = [threading.Thread(target=lambda n=n: [s.put(n) for _ in range(1000)]) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert s.get() in range(4)


def test_missing_camera_reports_error_and_stops():
    cap = CaptureThread(camera_index=97, reconnect_delay=0.05)
    cap.start()
    time.sleep(1.0)  # thread keeps retrying; give it time to fail once
    cap.stop()
    cap.join(timeout=3)
    assert not cap.is_alive()
    assert not cap.connected
    assert cap.error and "97" in cap.error
    assert cap.latest.get() is None
