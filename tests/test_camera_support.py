"""Cancellation while a camera worker is still starting must not hang the UI."""
import io
from pathlib import Path
import subprocess
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from camera_support import stop_when_requested


class FakeCameraProcess:
    def __init__(self, blocked=False):
        self.stdin = io.StringIO()
        self.code = None
        self.blocked = blocked
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        if self.blocked and not self.killed:
            raise subprocess.TimeoutExpired("camera", timeout)
        self.code = 0
        return 0

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True
        self.code = -1


class CameraCancellationTests(unittest.TestCase):
    def test_cancelled_before_camera_start_requests_graceful_release(self):
        cancelled = threading.Event()
        cancelled.set()
        process = FakeCameraProcess()
        stop_when_requested(process, cancelled, grace=0.001)
        self.assertIn('"command": "stop"', process.stdin.getvalue())
        self.assertFalse(process.terminated)
        self.assertIsNotNone(process.poll())

    def test_unresponsive_camera_is_terminated_then_killed(self):
        cancelled = threading.Event()
        cancelled.set()
        process = FakeCameraProcess(blocked=True)
        stop_when_requested(process, cancelled, grace=0.001)
        self.assertTrue(process.terminated)
        self.assertTrue(process.killed)
        self.assertIsNotNone(process.poll())

    def test_already_stopped_camera_is_left_closed(self):
        process = FakeCameraProcess()
        process.code = 0
        stop_when_requested(process, threading.Event(), grace=0.001)
        self.assertEqual(process.stdin.getvalue(), "")
        self.assertFalse(process.terminated)


if __name__ == "__main__":
    unittest.main()
