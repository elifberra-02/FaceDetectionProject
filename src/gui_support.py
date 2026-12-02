"""Lightweight file and process helpers for the local test interface.

Importing this module never imports the detector or its machine-learning stack.
"""
from __future__ import annotations

import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import stat
import subprocess
import uuid
import zipfile


ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".webp", ".tif", ".tiff"}
_CONDITIONS = {"original", "brightness_contrast", "manual_histogram", "clahe"}
_DETECTORS = {"haar", "yolo"}
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {
    f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10)
}


def _new_directory(relative_parent: str) -> Path:
    parent = ROOT / relative_parent
    if not parent.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("The working folder must stay inside the project folder.")
    parent.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    directory = parent / name
    directory.mkdir()
    return directory


def discover_images(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError("The photo folder could not be found.")
    return sorted(
        (path for path in folder.rglob("*")
         if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: (str(path.relative_to(folder)).casefold(), str(path)),
    )


def import_photos(files: list[Path]) -> Path:
    paths = [Path(path) for path in files]
    if not paths:
        raise ValueError("Select at least one photo.")
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Photo not found: {path.name}")
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported photo format: {path.name}")
    directory = _new_directory("data/gui_imports")
    used_names: set[str] = set()
    for source in paths:
        name = source.name
        serial = 2
        while name.casefold() in used_names:
            name = f"{source.stem}_{serial}{source.suffix}"
            serial += 1
        used_names.add(name.casefold())
        shutil.copy2(source, directory / name)
    return directory


def _safe_relative_path(value: str) -> Path:
    normalized = value.replace("\\", "/")
    pure = PurePosixPath(normalized)
    if (not normalized or "\x00" in normalized or pure.is_absolute()
            or PureWindowsPath(normalized).drive
            or any(part in {"", ".", ".."} for part in normalized.rstrip("/").split("/"))):
        raise ValueError(f"Unsafe file path: {value}")
    for part in pure.parts:
        if (any(character in part for character in '<>:"|?*')
                or part.endswith((" ", "."))
                or part.split(".", 1)[0].upper() in _WINDOWS_RESERVED):
            raise ValueError(f"Invalid Windows file path: {value}")
    return Path(*pure.parts)


def import_zip(archive_path: Path) -> Path:
    archive_path = Path(archive_path)
    try:
        archive = zipfile.ZipFile(archive_path)
    except zipfile.BadZipFile as error:
        raise ValueError("The selected file is not a valid ZIP archive.") from error
    with archive:
        photos: list[tuple[zipfile.ZipInfo, Path]] = []
        spellings: dict[str, str] = {}
        file_destinations: set[str] = set()
        file_paths: set[str] = set()
        directory_paths: set[str] = set()
        for entry in archive.infolist():
            relative = _safe_relative_path(entry.filename)
            mode = (entry.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise ValueError("Symbolic links inside ZIP archives are not supported.")
            parts = relative.parts
            for index in range(1, len(parts) + 1):
                spelling = "/".join(parts[:index])
                folded = spelling.casefold()
                if folded in spellings and spellings[folded] != spelling:
                    raise ValueError(f"The ZIP contains conflicting file paths: {spelling}")
                spellings[folded] = spelling
                if index < len(parts):
                    directory_paths.add(folded)
            destination_key = relative.as_posix().casefold()
            is_directory = entry.is_dir() or entry.filename.endswith("\\")
            if is_directory:
                directory_paths.add(destination_key)
            else:
                if destination_key in file_destinations:
                    raise ValueError(f"The ZIP contains a duplicate file name: {relative}")
                file_destinations.add(destination_key)
                file_paths.add(destination_key)
                if relative.suffix.lower() in IMAGE_EXTENSIONS:
                    if entry.flag_bits & 0x1:
                        raise ValueError("Password-protected photos in ZIP archives are not supported.")
                    photos.append((entry, relative))
        if file_paths & directory_paths:
            raise ValueError("The ZIP contains conflicting file and folder names.")
        if not photos:
            raise ValueError("No supported photos were found in the ZIP archive.")
        directory = _new_directory("data/gui_imports")
        for entry, relative in photos:
            destination = directory / relative
            if not destination.resolve().is_relative_to(directory.resolve()):
                raise ValueError("ZIP files must stay inside the destination folder.")
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                with archive.open(entry) as source, destination.open("xb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
            except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as error:
                raise ValueError(f"Could not open the photo inside the ZIP: {relative}") from error
        return directory


def create_output_dir() -> Path:
    return _new_directory("outputs/gui-tests")


def start_inference(images: Path, output: Path, *, alpha: float = 1.2,
                    beta: float = 15, clahe_clip: float = 2.0) -> subprocess.Popen[str]:
    try:
        alpha, beta, clahe_clip = float(alpha), float(beta), float(clahe_clip)
    except (TypeError, ValueError) as error:
        raise ValueError("Image enhancement settings must be numeric.") from error
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("The contrast factor must be a finite positive number.")
    if not math.isfinite(beta) or not -255 <= beta <= 255:
        raise ValueError("Brightness must be a finite number between -255 and 255.")
    if not math.isfinite(clahe_clip) or clahe_clip <= 0:
        raise ValueError("The CLAHE limit must be a finite positive number.")
    images = Path(images).resolve()
    output = Path(output).resolve()
    if not discover_images(images):
        raise ValueError("No supported photos were found in the selected folder.")
    if output.is_relative_to(images):
        raise ValueError("The results folder must be outside the photo folder.")
    python = ROOT / ".venv" / "Scripts" / "python.exe"
    script = ROOT / "src" / "run_inference.py"
    if not python.is_file():
        raise OSError("The project's Python environment was not found. Follow the setup instructions in README.md.")
    if not script.is_file():
        raise OSError("Test program not found: src/run_inference.py")
    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    environment["PYTHONUNBUFFERED"] = "1"
    options: dict = {}
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NO_WINDOW
    return subprocess.Popen(
        [str(python), "-u", "-B", str(script), "--images", str(images), "--output", str(output),
         "--alpha", str(alpha), "--beta", str(beta), "--clahe-clip", str(clahe_clip)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=environment, **options,
    )


def read_results(output: Path) -> list[dict]:
    output = Path(output).resolve()
    required = {"image", "condition", "detector", "face_count", "time_ms", "preview"}
    try:
        with (output / "counts.csv").open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not required.issubset(reader.fieldnames or []):
                raise ValueError("The results table is missing required columns.")
            rows = list(reader)
        detections = json.loads((output / "detections.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError, csv.Error) as error:
        raise ValueError("The test results could not be read or were not saved completely.") from error
    if not rows or not isinstance(detections, dict):
        raise ValueError("The test results are empty or invalid.")
    seen: set[tuple[str, str, str]] = set()
    image_pairs: dict[str, set[tuple[str, str]]] = {}
    detection_keys: set[str] = set()
    for row in rows:
        if any(not isinstance(row.get(name), str) or not row[name] for name in required):
            raise ValueError("The results table contains an empty or invalid value.")
        image, condition, detector = row["image"], row["condition"], row["detector"]
        if condition not in _CONDITIONS or detector not in _DETECTORS:
            raise ValueError("The results table contains an unknown detector or image condition.")
        key = (image, condition, detector)
        if key in seen:
            raise ValueError("The results table contains a duplicate row.")
        seen.add(key)
        image_pairs.setdefault(image, set()).add((condition, detector))
        try:
            count = int(row["face_count"])
            elapsed = float(row["time_ms"])
        except (ValueError, TypeError) as error:
            raise ValueError("The face count or processing time in the results table is invalid.") from error
        if count < 0 or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("The face count or processing time in the results table is invalid.")
        relative_preview = _safe_relative_path(row["preview"])
        preview = output / relative_preview
        if not preview.resolve().is_relative_to(output) or not preview.is_file():
            raise ValueError("A result image is missing or its file path is invalid.")
        detection_key = f"{image}|{condition}|{detector}"
        detection_keys.add(detection_key)
        boxes = detections.get(detection_key)
        if not isinstance(boxes, list) or len(boxes) != count:
            raise ValueError("The face counts do not match the detection boxes.")
        for box in boxes:
            if (not isinstance(box, list) or len(box) != 4
                    or any(isinstance(value, bool) or not isinstance(value, (int, float))
                           or not math.isfinite(value) for value in box)):
                raise ValueError("The detection box coordinates are invalid.")
    expected_pairs = {(condition, detector) for condition in _CONDITIONS for detector in _DETECTORS}
    if (any(pairs != expected_pairs for pairs in image_pairs.values())
            or len(rows) != len(image_pairs) * 8
            or set(detections) != detection_keys):
        raise ValueError("Test results are missing for some photos.")
    return rows
