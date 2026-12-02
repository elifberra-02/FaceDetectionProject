"""Camera-stream lifecycle and protocol tests without opening a real camera."""
import base64
import io
from pathlib import Path
import sys
import threading
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import camera_worker


class FakeCapture:
    def __init__(self, frames=(), opened=True):
        self.frames = list(frames)
        self.opened = opened
        self.released = False
        self.properties = {}

    def isOpened(self):
        return self.opened

    def set(self, name, value):
        self.properties[name] = value
        return True

    def read(self):
        return (True, self.frames.pop(0)) if self.frames else (False, None)

    def release(self):
        self.released = True


class CameraWorkerTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    def options(self, capture, detector=None):
        return {"cv2_module": cv2, "capture_factory": lambda *_args: capture,
                "detector_factory": lambda *_args: detector or (lambda _image: [[10, 20, 100, 120]]),
                "transform_factory": lambda _settings: lambda image: image,
                "sleep": lambda _seconds: None}

    def test_backend_failure_releases_handle_before_fallback(self):
        bad = FakeCapture(opened=False)
        good = FakeCapture([self.frame])
        attempts = []
        def factory(index, backend):
            attempts.append((index, backend))
            return bad if len(attempts) == 1 else good
        capture, frame = camera_worker.open_camera(2, cv2, factory,
            backends=[11, 22, 33], sleep=lambda _seconds: None)
        self.assertTrue(bad.released)
        self.assertIs(capture, good)
        self.assertFalse(good.released)
        self.assertEqual(attempts, [(2, 11), (2, 22)])
        self.assertEqual(frame.shape, self.frame.shape)

    def test_stream_encodes_detected_frames_and_releases_camera(self):
        capture = FakeCapture([self.frame.copy(), self.frame.copy()])
        events = []
        observed_shapes = []
        def detector(image):
            observed_shapes.append(image.shape)
            return [[10, 20, 100, 120], [200, 30, 290, 160]]
        camera_worker.run_stream(camera_worker.CameraSettings(detector="haar"), events.append,
                                 max_frames=2, **self.options(capture, detector))
        self.assertTrue(capture.released)
        self.assertEqual([event["event"] for event in events], ["ready", "frame", "frame"])
        self.assertEqual(events[0]["width"], 640)
        self.assertEqual(observed_shapes, [(360, 640, 3), (360, 640, 3)])
        for event in events[1:]:
            self.assertEqual(event["face_count"], 2)
            self.assertEqual(event["detector"], "haar")
            decoded = cv2.imdecode(np.frombuffer(base64.b64decode(event["jpeg"]), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(decoded.shape, (360, 640, 3))

    def test_model_failure_releases_camera(self):
        capture = FakeCapture([self.frame])
        options = self.options(capture)
        def fail(*_args):
            raise RuntimeError("Model failed")
        options["detector_factory"] = fail
        with self.assertRaisesRegex(RuntimeError, "Model failed"):
            camera_worker.run_stream(camera_worker.CameraSettings(), lambda _event: None, **options)
        self.assertTrue(capture.released)

    def test_detection_failure_releases_camera(self):
        capture = FakeCapture([self.frame])
        def fail(_image):
            raise RuntimeError("Detection failed")
        with self.assertRaisesRegex(RuntimeError, "Detection failed"):
            camera_worker.run_stream(camera_worker.CameraSettings(), lambda _event: None,
                                     **self.options(capture, fail))
        self.assertTrue(capture.released)

    def test_lost_camera_frames_fail_instead_of_showing_old_image(self):
        capture = FakeCapture([self.frame])
        with self.assertRaisesRegex(RuntimeError, "stopped providing frames"):
            camera_worker.run_stream(camera_worker.CameraSettings(), lambda _event: None,
                                     **self.options(capture))
        self.assertTrue(capture.released)

    def test_stop_before_start_does_not_open_camera(self):
        stop = threading.Event()
        stop.set()
        def unexpected(*_args):
            self.fail("The camera should not be opened")
        camera_worker.run_stream(camera_worker.CameraSettings(), lambda _event: None,
                                 stop=stop, capture_factory=unexpected)

    def test_stop_after_zero_face_frame_releases_camera(self):
        capture = FakeCapture([self.frame.copy(), self.frame.copy()])
        stop = threading.Event()
        events = []
        def emit(event):
            events.append(event)
            if event["event"] == "frame":
                stop.set()
        camera_worker.run_stream(camera_worker.CameraSettings(), emit, stop=stop,
                                 **self.options(capture, lambda _image: []))
        frames = [event for event in events if event["event"] == "frame"]
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["face_count"], 0)
        self.assertTrue(capture.released)

    def test_brightness_controls_change_the_live_image(self):
        settings = camera_worker.CameraSettings(condition="brightness_contrast", alpha=0.8, beta=40)
        transform = camera_worker._build_transform(settings)
        source = np.full((20, 30, 3), 10, dtype=np.uint8)
        self.assertTrue(np.all(transform(source) == 48))

    def test_gui_stop_command_and_standalone_eof(self):
        stop = threading.Event()
        camera_worker.read_control(io.StringIO(""), stop)
        self.assertFalse(stop.is_set())
        camera_worker.read_control(io.StringIO('invalid\n{"command":"stop"}\n'), stop)
        self.assertTrue(stop.is_set())

    def test_broken_gui_pipe_releases_camera(self):
        capture = FakeCapture([self.frame])
        def emit(event):
            if event["event"] == "frame":
                raise BrokenPipeError()
        with self.assertRaises(BrokenPipeError):
            camera_worker.run_stream(camera_worker.CameraSettings(), emit, **self.options(capture))
        self.assertTrue(capture.released)

    def test_invalid_settings_fail_before_camera_access(self):
        for values in [{"camera": -1}, {"alpha": float("nan")}, {"alpha": 0},
                       {"beta": 256}, {"clahe_clip": float("inf")}, {"condition": "missing"}]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                camera_worker.run_stream(camera_worker.CameraSettings(**values), lambda _event: None)


if __name__ == "__main__":
    unittest.main()
