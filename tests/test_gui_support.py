"""File-import boundaries and incomplete-result handling for the desktop UI."""
import csv
import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import gui_support


class GuiSupportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / ".venv")
        self.root = Path(self.temporary.name).resolve()
        self.root_patch = patch.object(gui_support, "ROOT", self.root)
        self.root_patch.start()

    def tearDown(self):
        self.root_patch.stop()
        workspace = Path(__file__).resolve().parents[1]
        self.assertTrue(self.root.is_relative_to((workspace / ".venv").resolve()))
        self.temporary.cleanup()

    def make_zip(self, entries):
        path = self.root / "photos.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for name, contents in entries:
                archive.writestr(name, contents)
        return path

    def test_zip_imports_nested_unicode_jfif_without_other_files(self):
        archive = self.make_zip([("fotoğraflar/Örnek.JFIF", b"photo"), ("notes.txt", b"not a photo")])
        imported = gui_support.import_zip(archive)
        self.assertEqual((imported / "fotoğraflar/Örnek.JFIF").read_bytes(), b"photo")
        self.assertFalse((imported / "notes.txt").exists())
        self.assertEqual(len(gui_support.discover_images(imported)), 1)

    def test_zip_rejects_traversal_absolute_and_windows_drive_paths(self):
        for unsafe in ("../outside.jpg", "/outside.jpg", "C:/outside.jpg", "folder\\..\\outside.jpg"):
            with self.subTest(unsafe=unsafe):
                archive = self.make_zip([(unsafe, b"photo")])
                with self.assertRaises(ValueError):
                    gui_support.import_zip(archive)
        self.assertFalse((self.root / "data/gui_imports").exists())

    def test_zip_rejects_case_insensitive_collision(self):
        archive = self.make_zip([("Photo.jpg", b"one"), ("photo.JPG", b"two")])
        with self.assertRaises(ValueError):
            gui_support.import_zip(archive)

    def test_zip_rejects_symlink(self):
        path = self.root / "link.zip"
        entry = zipfile.ZipInfo("photo.jpg")
        entry.create_system = 3
        entry.external_attr = (stat.S_IFLNK | 0o777) << 16
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(entry, "outside.jpg")
        with self.assertRaises(ValueError):
            gui_support.import_zip(path)

    def test_zip_without_photos_is_an_error(self):
        archive = self.make_zip([("notes.txt", b"text")])
        with self.assertRaises(ValueError):
            gui_support.import_zip(archive)

    def test_selected_photos_with_same_name_are_both_preserved(self):
        first = self.root / "first/photo.jpg"
        second = self.root / "second/PHOTO.JPG"
        first.parent.mkdir()
        second.parent.mkdir()
        first.write_bytes(b"one")
        second.write_bytes(b"two")
        imported = gui_support.import_photos([first, second])
        self.assertEqual({path.read_bytes() for path in imported.iterdir()}, {b"one", b"two"})
        self.assertEqual(first.read_bytes(), b"one")
        self.assertEqual(second.read_bytes(), b"two")

    def test_invalid_enhancement_settings_never_start_detector(self):
        invalid_settings = [
            {"alpha": 0}, {"alpha": -1}, {"alpha": float("nan")}, {"alpha": float("inf")},
            {"beta": -256}, {"beta": 256}, {"beta": float("nan")},
            {"clahe_clip": 0}, {"clahe_clip": -2}, {"clahe_clip": float("inf")},
        ]
        with patch.object(gui_support.subprocess, "Popen") as start_process:
            for settings in invalid_settings:
                with self.subTest(settings=settings), self.assertRaises(ValueError):
                    gui_support.start_inference(self.root, self.root / "output", **settings)
            start_process.assert_not_called()

    def make_results(self):
        output = self.root / "results"
        output.mkdir()
        rows, detections = [], {}
        for condition in sorted(gui_support._CONDITIONS):
            for detector in sorted(gui_support._DETECTORS):
                relative = f"previews/{condition}/{detector}/photo.jpg"
                preview = output / relative
                preview.parent.mkdir(parents=True)
                preview.write_bytes(b"preview")
                rows.append({"image": "photo.jpg", "condition": condition, "detector": detector,
                             "face_count": "1", "time_ms": "10.0", "preview": relative})
                detections[f"photo.jpg|{condition}|{detector}"] = [[1, 2, 3, 4]]
        self.write_results(output, rows, detections)
        return output, rows, detections

    def write_results(self, output, rows, detections):
        with (output / "counts.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["image", "condition", "detector", "face_count", "time_ms", "preview"])
            writer.writeheader()
            writer.writerows(rows)
        (output / "detections.json").write_text(json.dumps(detections), encoding="utf-8")

    def test_complete_results_are_read_without_numeric_coercion(self):
        output, rows, _ = self.make_results()
        self.assertEqual(gui_support.read_results(output), rows)

    def test_results_reject_missing_detector_row(self):
        output, rows, detections = self.make_results()
        self.write_results(output, rows[:-1], detections)
        with self.assertRaises(ValueError):
            gui_support.read_results(output)

    def test_results_reject_preview_outside_result_directory(self):
        output, rows, detections = self.make_results()
        (self.root / "outside.jpg").write_bytes(b"outside")
        rows[0]["preview"] = "../outside.jpg"
        self.write_results(output, rows, detections)
        with self.assertRaises(ValueError):
            gui_support.read_results(output)


if __name__ == "__main__":
    unittest.main()
