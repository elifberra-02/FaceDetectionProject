"""Stream local camera detections to the GUI as newline-delimited JSON.

The worker keeps the camera and model outside the GUI process. It never records
images or video. A line containing {"command":"stop"} on stdin requests a clean
shutdown; stdin EOF is ignored so the command also works from a terminal.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import redirect_stdout
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Callable


ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = {"original", "brightness_contrast", "manual_histogram", "clahe"}


@dataclass(frozen=True)
class CameraSettings:
    camera: int = 0
    detector: str = "yolo"
    alpha: float = 1.2
    beta: float = 15.0
    clahe_clip: float = 2.0
    condition: str = "original"

    def validate(self):
        if isinstance(self.camera, bool) or not isinstance(self.camera, int) or self.camera < 0:
            raise ValueError("The camera index must be a non-negative integer.")
        if self.detector not in {"haar", "yolo"}:
            raise ValueError("Choose Haar Cascade or YOLO as the detector.")
        if self.condition not in CONDITIONS:
            raise ValueError("The camera image condition is invalid.")
        if not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("Contrast must be a finite positive number.")
        if not math.isfinite(self.beta) or not -255 <= self.beta <= 255:
            raise ValueError("Brightness must be between -255 and 255.")
        if not math.isfinite(self.clahe_clip) or self.clahe_clip <= 0:
            raise ValueError("CLAHE strength must be a finite positive number.")


def open_camera(camera: int, cv, capture_factory=None, *, sleep=time.sleep, backends=None):
    """Open a working capture, releasing failed backend attempts."""
    capture_factory = capture_factory or cv.VideoCapture
    if backends is None:
        backends = ([cv.CAP_DSHOW, cv.CAP_MSMF, cv.CAP_ANY]
                    if os.name == "nt" else [cv.CAP_ANY])
    for backend in dict.fromkeys(backends):
        capture = None
        accepted = False
        try:
            capture = capture_factory(camera, backend)
            if not capture.isOpened():
                continue
            for property_id, value in [(cv.CAP_PROP_FRAME_WIDTH, 640),
                                       (cv.CAP_PROP_FRAME_HEIGHT, 480),
                                       (cv.CAP_PROP_FPS, 10),
                                       (cv.CAP_PROP_BUFFERSIZE, 1)]:
                try:
                    capture.set(property_id, value)
                except Exception:
                    pass  # Some camera drivers do not expose these properties.
            for _ in range(5):
                ok, frame = capture.read()
                if ok and frame is not None and getattr(frame, "size", 0):
                    accepted = True
                    return capture, frame
                sleep(0.06)
        except Exception:
            # Try the next Windows backend rather than retaining an unusable handle.
            pass
        finally:
            if capture is not None and not accepted:
                capture.release()
    raise RuntimeError("The camera could not be opened. Check the camera connection, "
                       "choose another camera index, and close other apps using it.")


def _build_detector(settings: CameraSettings, cv):
    if settings.detector == "haar":
        path = ROOT / "models" / "haarcascade_frontalface_default.xml"
        cascade = cv.CascadeClassifier(str(path))
        if cascade.empty():
            raise RuntimeError("The Haar face model could not be loaded.")
        def detect_haar(image):
            rectangles = cascade.detectMultiScale(cv.cvtColor(image, cv.COLOR_BGR2GRAY),
                scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
            return [(int(x), int(y), int(x + width), int(y + height))
                    for x, y, width, height in rectangles]
        return detect_haar
    # Ultralytics and Torch are imported only inside this camera subprocess.
    with redirect_stdout(sys.stderr):
        import torch  # Preload native libraries before the stdin reader starts.
        import torchvision
        from run_experiment import yolo_detector
        from ultralytics import YOLO
        path = ROOT / "models" / "yolov8n-face.pt"
        if not path.is_file():
            raise RuntimeError("The YOLO face model file is missing.")
        model = YOLO(str(path))
        return lambda image: yolo_detector(image, model)


def _build_transform(settings: CameraSettings):
    from image_processing import brightness_contrast, manual_histogram_equalization, clahe
    return {
        "original": lambda image: image,
        "brightness_contrast": lambda image: brightness_contrast(image, settings.alpha, settings.beta),
        "manual_histogram": manual_histogram_equalization,
        "clahe": lambda image: clahe(image, clip_limit=settings.clahe_clip),
    }[settings.condition]


def prepare_runtime(settings: CameraSettings, status=None):
    """Load native libraries and warm the model before starting stdin reads.

    On Windows, NumPy's native loader can hang when another thread is blocked
    reading a piped stdin during its first import (numpy/numpy#24290). Keep this
    phase on the main thread, before the GUI control-reader thread is created.
    """
    settings.validate()
    if status:
        status("Loading camera support…")
    with redirect_stdout(sys.stderr):
        import numpy as np
        import cv2 as cv
        cv.setNumThreads(1)
        cv.ocl.setUseOpenCL(False)
        if status:
            status(f"Loading {settings.detector.upper()} face detector…")
        detector = _build_detector(settings, cv)
        transform = _build_transform(settings)
        if settings.detector == "yolo":
            if status:
                status("Warming up YOLO face detector…")
            detector(np.zeros((480, 640, 3), dtype=np.uint8))
        # Initialize image codecs before the pipe-reading thread as well.
        success, _encoded = cv.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))
        if not success:
            raise RuntimeError("The camera preview encoder could not be initialized.")
    return cv, detector, transform


def run_stream(settings: CameraSettings, emit: Callable[[dict], None], *, stop=None,
               cv2_module=None, capture_factory=None, detector_factory=None,
               transform_factory=None, clock=time.perf_counter, sleep=time.sleep,
               max_frames=None, status=None):
    """Run detection until stopped; injected camera/model functions support tests."""
    settings.validate()
    stop = stop if stop is not None else threading.Event()
    if stop.is_set():
        return
    if status:
        status("Loading camera support…")
    if cv2_module is None:
        import cv2 as cv2_module
    cv = cv2_module
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    capture = None
    try:
        if status:
            status(f"Opening camera {settings.camera}…")
        capture, frame = open_camera(settings.camera, cv, capture_factory, sleep=sleep)
        if status:
            status(f"Loading {settings.detector.upper()} face detector…")
        detector = (detector_factory or _build_detector)(settings, cv)
        transform = (transform_factory or _build_transform)(settings)
        if stop.is_set():
            return
        if frame.shape[1] > 640:
            frame = cv.resize(frame, (640, max(1, round(frame.shape[0] * 640 / frame.shape[1]))),
                              interpolation=cv.INTER_AREA)
        height, width = frame.shape[:2]
        emit({"event": "ready", "camera": settings.camera, "width": width, "height": height})
        failures = 0
        sent_frames = 0
        last_emitted = None
        while not stop.is_set():
            started = clock()
            if frame is None:
                ok, frame = capture.read()
                if not ok or frame is None or not getattr(frame, "size", 0):
                    frame = None
                    failures += 1
                    if failures >= 10:
                        raise RuntimeError("The camera stopped providing frames. Check the connection "
                                           "and restart the camera.")
                    sleep(0.05)
                    continue
            failures = 0
            if frame.shape[1] > 640:
                frame = cv.resize(frame, (640, max(1, round(frame.shape[0] * 640 / frame.shape[1]))),
                                  interpolation=cv.INTER_AREA)
            processed = transform(frame)
            inference_started = clock()
            with redirect_stdout(sys.stderr):
                boxes = detector(processed)
            inference_ms = (clock() - inference_started) * 1000
            color = (255, 0, 0) if settings.detector == "haar" else (0, 255, 0)
            for x1, y1, x2, y2 in boxes:
                cv.rectangle(processed, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv.putText(processed, f"{settings.detector.upper()}: {len(boxes)} faces", (10, 26),
                       cv.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv.LINE_AA)
            success, encoded = cv.imencode(".jpg", processed, [cv.IMWRITE_JPEG_QUALITY, 80])
            if not success:
                raise RuntimeError("The camera preview could not be encoded.")
            # Bound delivery rate so model speed cannot flood the GUI queue.
            delay = 0.1 - (clock() - started)
            if delay > 0:
                sleep(delay)
            if stop.is_set():
                break
            finished = clock()
            elapsed = finished - (last_emitted if last_emitted is not None else started)
            height, width = processed.shape[:2]
            emit({"event": "frame", "jpeg": base64.b64encode(encoded.tobytes()).decode("ascii"),
                  "face_count": len(boxes), "fps": round(1 / max(0.001, elapsed), 2),
                  "inference_ms": round(inference_ms, 2), "detector": settings.detector,
                  "width": width, "height": height})
            last_emitted = finished
            sent_frames += 1
            if max_frames is not None and sent_frames >= max_frames:
                break
            frame = None
    finally:
        if capture is not None:
            capture.release()


def read_control(stream, stop):
    """Read optional GUI commands. EOF leaves a standalone camera stream running."""
    if stream is None:
        return
    try:
        for line in stream:
            try:
                command = json.loads(line)
            except (ValueError, TypeError):
                continue
            if isinstance(command, dict) and command.get("command") == "stop":
                stop.set()
                return
    except (OSError, ValueError):
        return


def emit_json(event):
    sys.stdout.write(json.dumps(event, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main(argv=None, *, runtime_factory=None, stream_runner=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--detector", choices=["haar", "yolo"], default="yolo")
    parser.add_argument("--alpha", type=float, default=1.2)
    parser.add_argument("--beta", type=float, default=15.0)
    parser.add_argument("--clahe-clip", type=float, default=2.0)
    parser.add_argument("--condition", choices=sorted(CONDITIONS), default="original")
    arguments = parser.parse_args(argv)
    settings = CameraSettings(**vars(arguments))
    stop = threading.Event()
    for signal_name in ("SIGTERM", "SIGINT"):
        signal_id = getattr(signal, signal_name, None)
        if signal_id is not None:
            signal.signal(signal_id, lambda _signum, _frame: stop.set())
    try:
        report_status = lambda message: emit_json({"event": "status", "message": message})
        cv, detector, transform = (runtime_factory or prepare_runtime)(settings, report_status)
        if stop.is_set():
            return 0
        threading.Thread(target=read_control, args=(sys.stdin, stop),
                         name="CameraControl", daemon=True).start()
        (stream_runner or run_stream)(settings, emit_json, stop=stop, cv2_module=cv,
            detector_factory=lambda _settings, _cv: detector,
            transform_factory=lambda _settings: transform, status=report_status)
    except BrokenPipeError:
        return 0
    except Exception as error:
        try:
            emit_json({"event": "error", "message": str(error)})
        except BrokenPipeError:
            pass
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
