"""Offline contracts: one image/receipt identity, and detection cannot gate images."""
import threading
import time

import cv2
import numpy as np

from hexapod_tracker import avfoundation_capture as av
from hexapod_tracker import camera_server as cs


def worker():
    return cs.CameraWorker(0, 8, 4, 30, 30, 82, detect_interval_s=0)


def publish(w, value, *, received=None):
    frame = np.full((4, 8, 3), value, np.uint8)
    planes = (frame[:, :, 0].copy(), np.full((2, 4, 2), 128, np.uint8))
    w._publish(bytes([value]), bytes([value]), planes, preview=frame, image=frame,
               received_unix=float(value), received_monotonic=time.monotonic() if received is None else received,
               timestamp_source="avfoundation-callback-receipt", capture_sequence=value)


def test_native_read_pins_planes_and_receipt_even_when_next_callback_arrives(monkeypatch):
    camera = av.AVFoundationYuvCapture(0, processing_width=8)
    monkeypatch.setattr(camera, "isOpened", lambda: True)
    monkeypatch.setattr(camera, "_ensure_thread", lambda: None)
    y = np.full((4, 8), 80, np.uint8)
    uv = np.full((2, 4, 2), 128, np.uint8)
    first = av.NativeFrame(1, 10, 20, (y, uv))
    camera._latest_packet, camera._sequence = first, 1
    ok, image = camera.read()
    camera._latest_packet, camera._sequence = av.NativeFrame(2, 11, 21, (y + 1, uv)), 2
    assert ok and image.shape == (4, 8, 3)
    assert camera.native_packet() is first
    assert camera.native_planes()[0] is y
    assert camera.detection_gray is y


def test_native_encoding_keeps_original_headers_during_concurrent_publication(monkeypatch):
    w = worker()
    publish(w, 50)
    encode = cv2.imencode
    def interleaved_encode(*args):
        publish(w, 90)
        return encode(*args)
    monkeypatch.setattr(cs.cv2, "imencode", interleaved_encode)
    body, headers = w.frame_response("luma")
    decoded = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert np.all(decoded == 50)
    assert headers["X-Frame-Received-Unix"] == "50.000000"
    assert headers["X-Frame-Capture-Sequence"] == "50"
    assert headers["X-Frame-Sequence"] == "1"
    assert headers["X-Sensor-PTS"] == "unavailable"
    assert w.frame_packet().capture_sequence == 90


def test_slow_detector_skips_backlog_without_blocking_publication(monkeypatch):
    w = worker()
    entered, release, second = threading.Event(), threading.Event(), threading.Event()
    seen = []
    def detect(capture, image, detector):
        seen.append(int(capture.detection_gray[0, 0]))
        if len(seen) == 1:
            entered.set()
            assert release.wait(2)
        else:
            second.set()
        return {7: np.zeros((4, 2))}, (8, 4)
    monkeypatch.setattr(cs, "make_tag_detector", lambda: object())
    monkeypatch.setattr(cs, "detect_tags_at_best_resolution", detect)
    publish(w, 40, received=time.monotonic() - 1)
    w._detection_thread.start()
    try:
        assert entered.wait(2)
        publish(w, 50)
        publish(w, 60)
        assert w.frame_packet().sequence == 3
        assert w.raw_snapshot() == bytes([60])
        assert w.pose_snapshot()["frame_age_s"] is None
        release.set()
        assert second.wait(2)
        # Exactly the latest packet is taken after the blocked first pass.
        assert seen[:2] == [40, 60]
    finally:
        release.set()
        w.stop()
        w._detection_thread.join(2)
    assert not w._detection_thread.is_alive()


def test_fresh_publication_does_not_refresh_old_pose_age():
    w = worker()
    publish(w, 40, received=time.monotonic() - 2)
    w._detection_source = w.frame_packet()
    w._tag_corners = {7: np.zeros((4, 2))}
    publish(w, 60)
    pose = w.pose_snapshot()
    assert pose["frame_sequence"] == 1
    assert pose["received_unix"] == 40
    assert pose["frame_age_s"] >= 2
    assert w.frame_age_s() < 1


def test_http_endpoints_return_metadata_from_the_body_packet():
    from io import BytesIO
    from types import SimpleNamespace
    w = worker()
    publish(w, 50)
    for path in ("/preview/0.jpg", "/snapshot/0.jpg", "/native-luma/0.png", "/native-frame/0.nv12"):
        handler = cs.StreamHandler.__new__(cs.StreamHandler)
        handler.path = path
        handler.server = SimpleNamespace(workers=[w])
        handler.wfile = BytesIO()
        headers = {}
        handler.send_response = lambda status: None
        handler.send_header = lambda key, value: headers.update({key: value})
        handler.end_headers = lambda: None
        handler.do_GET()
        assert headers["X-Frame-Sequence"] == "1"
        assert headers["X-Frame-Captured-Unix"] == headers["X-Frame-Received-Unix"] == "50.000000"
        assert headers["X-Frame-Timestamp-Source"] == "avfoundation-callback-receipt"
        assert len(handler.wfile.getvalue()) == int(headers["Content-Length"])
