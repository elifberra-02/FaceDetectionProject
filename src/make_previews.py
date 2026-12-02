import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def main():
    root = Path(__file__).resolve().parents[1]
    image_dir = root / "data" / "images"
    ann = pd.read_csv(root / "data" / "annotations.csv", comment="#")
    detections = json.loads((root / "outputs" / "detections.json").read_text(encoding="utf-8"))
    out = root / "outputs" / "previews"
    out.mkdir(parents=True, exist_ok=True)
    for name, group in ann.groupby("image"):
        image = read_image(image_dir / name)
        if image is None:
            continue
        for x1, y1, x2, y2 in group[["x1", "y1", "x2", "y2"]].itertuples(index=False, name=None):
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)
        for detector, color in (("haar", (255, 0, 0)), ("yolo", (0, 255, 0))):
            canvas = image.copy()
            for x1, y1, x2, y2 in detections.get(f"{name}|original|{detector}", []):
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
            cv2.putText(canvas, f"{name[:55]}", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, "RED=ground truth  BLUE=Haar  GREEN=YOLO", (10, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            safe = name.replace(" ", "_").replace(".", "_")
            cv2.imencode(".jpg", canvas)[1].tofile(str(out / f"{safe}_{detector}.jpg"))
    print(f"Preview files saved to {out}")


if __name__ == "__main__":
    main()
