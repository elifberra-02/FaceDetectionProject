"""Detect faces in a folder of test photographs without ground-truth labels."""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO

from image_processing import brightness_contrast, manual_histogram_equalization, clahe
from run_experiment import haar_detector, read_image_unicode, yolo_detector


ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def write_preview(image, boxes, detector, path):
    canvas = image.copy()
    color = (255, 0, 0) if detector == "haar" else (0, 255, 0)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    cv2.putText(canvas, f"{detector.upper()}: {len(boxes)} faces", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".jpg", canvas)
    if not success:
        raise RuntimeError(f"Cannot encode preview: {path}")
    encoded.tofile(str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / "data" / "test_images")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "teacher-test")
    parser.add_argument("--yolo-weights", type=Path, default=ROOT / "models" / "yolov8n-face.pt")
    parser.add_argument("--alpha", type=float, default=1.2, help="Brightness/contrast scale (positive).")
    parser.add_argument("--beta", type=float, default=15, help="Brightness offset from -255 to 255.")
    parser.add_argument("--clahe-clip", type=float, default=2.0, help="CLAHE contrast limit (positive).")
    args = parser.parse_args()
    if not math.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("--alpha must be a finite positive number.")
    if not math.isfinite(args.beta) or not -255 <= args.beta <= 255:
        parser.error("--beta must be a finite number from -255 to 255.")
    if not math.isfinite(args.clahe_clip) or args.clahe_clip <= 0:
        parser.error("--clahe-clip must be a finite positive number.")
    if not args.images.is_dir():
        parser.error(f"Test image folder not found: {args.images}")
    if args.output.resolve().is_relative_to(args.images.resolve()):
        parser.error("The output folder must be outside the test image folder.")
    paths = sorted(path for path in args.images.rglob("*")
                   if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        parser.error(f"No supported photographs found in: {args.images}")
    if not args.yolo_weights.is_file():
        parser.error(f"YOLO weights not found: {args.yolo_weights}")
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    cascade = cv2.CascadeClassifier(str(ROOT / "models" / "haarcascade_frontalface_default.xml"))
    if cascade.empty():
        parser.error("The Haar cascade could not be loaded.")
    yolo = YOLO(str(args.yolo_weights))
    transforms = {"original": lambda image: image,
                  "brightness_contrast": lambda image: brightness_contrast(image, alpha=args.alpha, beta=args.beta),
                  "manual_histogram": manual_histogram_equalization,
                  "clahe": lambda image: clahe(image, clip_limit=args.clahe_clip)}
    rows, detections, failures = [], {}, []
    for index, path in enumerate(paths, start=1):
        relative = path.relative_to(args.images)
        try:
            image = read_image_unicode(path)
        except (OSError, cv2.error):
            image = None
        if image is None:
            failures.append(relative.as_posix())
            print(f"ERROR: Cannot read image: {relative}", flush=True)
            continue
        print(f"[{index}/{len(paths)}] {relative}", flush=True)
        for condition, transform in transforms.items():
            processed = transform(image)
            for detector in ("haar", "yolo"):
                start = time.perf_counter()
                boxes = (haar_detector(cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY), cascade)
                         if detector == "haar" else yolo_detector(processed, yolo))
                elapsed_ms = (time.perf_counter() - start) * 1000
                preview = Path("previews") / condition / detector / relative.parent / (relative.name + ".jpg")
                write_preview(processed, boxes, detector, args.output / preview)
                rows.append({"image": relative.as_posix(), "condition": condition,
                             "detector": detector, "face_count": len(boxes),
                             "time_ms": elapsed_ms, "preview": preview.as_posix()})
                detections[f"{relative.as_posix()}|{condition}|{detector}"] = boxes
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["image", "condition", "detector", "face_count", "time_ms", "preview"]).to_csv(
        args.output / "counts.csv", index=False, encoding="utf-8-sig")
    (args.output / "detections.json").write_text(json.dumps(detections, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.output / "run_settings.json").write_text(
        json.dumps({"alpha": args.alpha, "beta": args.beta, "clahe_clip": args.clahe_clip,
                    "image_count": len(paths)}, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {len(rows)} test results to {args.output}", flush=True)
    print("No ground-truth labels: accuracy, precision, recall and F1 are not calculated.", flush=True)
    if failures:
        raise SystemExit(f"Failed to read {len(failures)} photograph(s): {', '.join(failures)}")


if __name__ == "__main__":
    main()
