"""Captured views retain their annotated pixels and recorded detector time."""
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preview_tools import capture_snapshot, format_detection_time, with_detection_banner


class CapturedPreviewTests(unittest.TestCase):
    def test_detector_milliseconds_are_displayed_as_seconds(self):
        self.assertEqual(format_detection_time(65), "Detection time: 0.065 s")
        self.assertEqual(format_detection_time(2345), "Detection time: 2.345 s")
        self.assertEqual(format_detection_time(0), "Detection time: 0.000 s")
        self.assertEqual(format_detection_time(0.2), "Detection time: <0.001 s")
        self.assertEqual(format_detection_time(None), "Detection time: —")

    def test_invalid_durations_are_rejected(self):
        for value in (-1, float("inf"), float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                format_detection_time(value)

    def test_banner_does_not_cover_or_mutate_the_detection_image(self):
        source = Image.new("RGB", (640, 480), "#125634")
        before = source.tobytes()
        captured = with_detection_banner(source, "YOLO", 3, 65)
        self.assertEqual(source.tobytes(), before)
        self.assertEqual(captured.width, source.width)
        self.assertGreater(captured.height, source.height)
        self.assertEqual(captured.crop((0, 0, 640, 480)).tobytes(), before)
        footer = captured.crop((0, 480, captured.width, captured.height))
        self.assertGreater(len(footer.getcolors(footer.width * footer.height)), 1)

    def test_not_yet_measured_preview_has_no_invented_timing_banner(self):
        source = Image.new("RGB", (320, 200), "white")
        result = with_detection_banner(source, "Preview", None, None)
        self.assertEqual(result.size, source.size)
        self.assertEqual(result.tobytes(), source.tobytes())

    def test_hidden_boxes_still_capture_the_annotated_result(self):
        temporary = tempfile.TemporaryDirectory(dir=ROOT / ".venv")
        directory = Path(temporary.name).resolve()
        try:
            result_path = directory / "boxed.png"
            Image.new("RGB", (100, 80), "red").save(result_path)
            hidden = Image.new("RGB", (100, 80), "blue")
            snapshot = capture_snapshot(hidden, result_path)
            self.assertEqual(snapshot.getpixel((0, 0)), (255, 0, 0))
            self.assertEqual(hidden.getpixel((0, 0)), (0, 0, 255))
            Image.new("RGB", (100, 80), "green").save(result_path)
            self.assertEqual(snapshot.getpixel((0, 0)), (255, 0, 0))
        finally:
            self.assertTrue(directory.is_relative_to((ROOT / ".venv").resolve()))
            temporary.cleanup()

    def test_live_frame_snapshot_is_independent_of_future_frames(self):
        frame = Image.new("RGB", (100, 80), "red")
        snapshot = capture_snapshot(frame)
        frame.paste("blue", (0, 0, 100, 80))
        self.assertEqual(snapshot.getpixel((20, 20)), (255, 0, 0))


if __name__ == "__main__":
    unittest.main()
