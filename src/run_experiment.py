import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from evaluation import match_and_score
from image_processing import brightness_contrast, manual_histogram_equalization, clahe


def grouped_annotations(path):
    df = pd.read_csv(path, comment="#")
    return {name: [tuple(row[c] for c in ("x1", "y1", "x2", "y2")) for _, row in group.iterrows()]
            for name, group in df.groupby("image")}


def haar_detector(gray, cascade):
    boxes = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
    return [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h in boxes]


def yolo_detector(image, model):
    result = model.predict(image, conf=0.25, verbose=False)[0]
    return [tuple(map(int, box.xyxy[0].tolist())) for box in result.boxes]


def read_image_unicode(path: Path):
    """Read Windows paths containing Turkish characters reliably."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def main():
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("outputs"))
    ap.add_argument("--yolo-weights", type=Path, default=Path("models/yolov8n-face.pt"))
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    gt_by_image = grouped_annotations(args.annotations)
    local_cascade = Path("models") / "haarcascade_frontalface_default.xml"
    cascade_path = str(local_cascade) if local_cascade.exists() else cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade, yolo = cv2.CascadeClassifier(cascade_path), YOLO(str(args.yolo_weights))
    rows, detections = [], {}
    transforms = {"original": lambda x: x, "brightness_contrast": brightness_contrast,
                  "manual_histogram": manual_histogram_equalization, "clahe": clahe}
    for image_name, gt in gt_by_image.items():
        image = read_image_unicode(args.images / image_name)
        if image is None:
            print(f"Skipping missing image: {image_name}", file=sys.stderr); continue
        for condition, transform in transforms.items():
            processed = transform(image)
            for detector in ("haar", "yolo"):
                start = time.perf_counter()
                pred = haar_detector(cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY), cascade) if detector == "haar" else yolo_detector(processed, yolo)
                elapsed_ms = (time.perf_counter() - start) * 1000
                metrics = match_and_score(gt, pred)
                rows.append({"image": image_name, "condition": condition, "detector": detector,
                             "time_ms": elapsed_ms, **metrics})
                detections[f"{image_name}|{condition}|{detector}"] = pred
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(args.output / "metrics.csv", index=False)
    summary = []
    for (detector, condition), group in metrics_df.groupby(["detector", "condition"]):
        tp, fp, fn = group[["TP", "FP", "FN"]].sum()
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        summary.append({"detector": detector, "condition": condition, "TP": int(tp), "FP": int(fp), "FN": int(fn),
                        "precision": precision, "recall": recall, "F1": f1,
                        "MAE": group["count_error"].mean(), "mean_time_ms": group["time_ms"].mean()})
    pd.DataFrame(summary).to_csv(args.output / "summary.csv", index=False)
    (args.output / "detections.json").write_text(json.dumps(detections, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} experiment rows to {args.output}")


if __name__ == "__main__":
    main()
