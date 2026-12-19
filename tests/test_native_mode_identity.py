"""A native mode change must not become a healthy frame with new geometry."""
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from hexapod_tracker import avfoundation_capture as av
from hexapod_tracker import camera_server as cs


@pytest.fixture
def camera(monkeypatch):
    monkeypatch.setattr(av, "CM", SimpleNamespace(
        CMSampleBufferGetImageBuffer=lambda sample: sample,
    ))
    monkeypatch.setattr(av, "Quartz", SimpleNamespace(
        kCVPixelBufferLock_ReadOnly=1,
        CVPixelBufferLockBaseAddress=lambda *args: None,
        CVPixelBufferUnlockBaseAddress=lambda *args: None,
        CVPixelBufferGetPlaneCount=lambda sample: 2,
        CVPixelBufferGetWidth=lambda sample: sample[0].shape[1],
        CVPixelBufferGetHeight=lambda sample: sample[0].shape[0],
        CVPixelBufferGetWidthOfPlane=lambda sample, plane: sample[plane].shape[1],
        CVPixelBufferGetHeightOfPlane=lambda sample, plane: sample[plane].shape[0],
        CVPixelBufferGetBytesPerRowOfPlane=lambda sample, plane: sample[plane].strides[0],
        CVPixelBufferGetBaseAddressOfPlane=lambda sample, plane: SimpleNamespace(
            as_buffer=lambda size: sample[plane].tobytes()),
    ))
    result = av.AVFoundationYuvCapture(1, preferred_sizes=((8, 4),), processing_width=8)
    # The selected format is fixed before the session delivers any callback.
    result._selected_image_size_px = result.capture_image_size_px = (8, 4)
    monkeypatch.setattr(result, "isOpened", lambda: True)
    monkeypatch.setattr(result, "_ensure_thread", lambda: None)
    return result


def sample(width=8):
    return (np.full((4, width), 80, np.uint8),
            np.full((2, width // 2, 2), 128, np.uint8))


def test_startup_transient_is_discarded_then_matching_packet_is_coherent(camera):
    camera._accept_sample_buffer(sample(6))
    assert camera._sequence == 0
    assert camera._latest_packet is None
    assert camera.mode_error is camera.last_error is None
    camera._accept_sample_buffer(sample())
    ok, image = camera.read()
    packet = camera.native_packet()
    assert ok and image.shape == (4, 8, 3)
    assert packet.sequence == 1
    assert packet.planes[0] is camera.native_planes()[0]
    assert packet.received_unix > 0
    assert packet.timestamp_source == "avfoundation-callback-receipt"
    assert not packet.planes[0].flags.writeable
    assert camera.capture_image_size_px == (8, 4)


def test_startup_wrong_mode_has_bounded_timeout_and_actionable_error(camera):
    camera.frame_timeout_s = 0
    camera._accept_sample_buffer(sample(6))
    assert camera.read() == (False, None)
    assert "selected 8x4, received 6x4" in camera.mode_error
    assert "startup did not settle" in camera.mode_error
    camera._accept_sample_buffer(sample())
    assert camera._sequence == 0
    assert camera.read() == (False, None)


@pytest.mark.parametrize("consume_valid", [False, True])
def test_drift_after_valid_frame_is_latched_even_if_old_packet_is_queued(camera, consume_valid):
    camera._accept_sample_buffer(sample())
    original = camera._latest_packet
    if consume_valid:
        assert camera.read()[0]
    camera._accept_sample_buffer(sample(6))
    assert camera.read() == (False, None)
    assert camera._latest_packet is None
    assert camera.native_packet() is (original if consume_valid else None)
    if consume_valid:
        # A callback arriving during encoding must not invalidate the packet
        # pinned by the preceding successful read.
        assert camera.native_planes()[0] is original.planes[0]
        assert camera.detection_gray is original.planes[0]
    assert camera.capture_image_size_px == (8, 4)
    assert "--capture-size" in camera.mode_error
    # A later matching callback cannot erase the fault or issue a new packet.
    camera._accept_sample_buffer(sample())
    assert camera.read() == (False, None)
    assert camera._sequence == original.sequence == 1
    assert original.planes[0].shape == (4, 8)


def test_worker_exposes_mode_fault_and_retires_old_frame_and_pose(monkeypatch):
    worker = cs.CameraWorker(1, 8, 4, 15, 30, 82)
    image = np.zeros((4, 8, 3), np.uint8)
    worker._publish(b"old", b"old", sample(), preview=image, image=image,
                    received_unix=10, received_monotonic=20,
                    timestamp_source="avfoundation-callback-receipt", capture_sequence=1)
    worker._tag_corners = {104: np.zeros((4, 2))}
    worker._detection_source = worker.frame_packet()
    cap = SimpleNamespace(mode_error="native mode mismatch: selected 8x4, received 6x4",
                          read=lambda: (False, None), release=worker.stop)
    monkeypatch.setattr(worker, "_open", lambda: cap)
    worker._run()
    status = worker.snapshot()[1]
    assert status["state"] == "mode_mismatch"
    assert status["error"] == cap.mode_error
    assert status["consecutive_failures"] == 1
    assert status["frame_received_unix"] is None
    assert worker.native_luma_snapshot() is None
    assert worker.pose_snapshot()["tags"] == {}
    assert worker.pose_snapshot()["received_unix"] is None


def test_detection_in_flight_cannot_restore_pose_after_mode_fault(monkeypatch):
    worker = cs.CameraWorker(1, 8, 4, 15, 30, 82, detect_interval_s=0)
    entered, release, waiting_again = threading.Event(), threading.Event(), threading.Event()
    wait_for = worker._condition.wait_for
    waits = 0

    def observed_wait(*args, **kwargs):
        nonlocal waits
        waits += 1
        if waits == 2:
            waiting_again.set()
        return wait_for(*args, **kwargs)

    def blocked_detection(*args):
        entered.set()
        assert release.wait(2)
        return {104: np.zeros((4, 2))}, (8, 4)

    monkeypatch.setattr(worker._condition, "wait_for", observed_wait)
    monkeypatch.setattr(cs, "make_tag_detector", lambda: object())
    monkeypatch.setattr(cs, "detect_tags_at_best_resolution", blocked_detection)
    image = np.zeros((4, 8, 3), np.uint8)
    worker._publish(b"old", b"old", sample(), preview=image, image=image,
                    received_unix=10, received_monotonic=20,
                    timestamp_source="avfoundation-callback-receipt", capture_sequence=1)
    worker._detection_thread.start()
    try:
        assert entered.wait(2)
        worker._set_waiting("native mode mismatch", "mode_mismatch")
        release.set()
        assert waiting_again.wait(2)
        assert worker.pose_snapshot()["tags"] == {}
        assert worker.pose_snapshot()["received_unix"] is None
    finally:
        release.set()
        worker.stop()
        worker._detection_thread.join(2)
    assert not worker._detection_thread.is_alive()
