from pathlib import Path

import cv2
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "data" / "images"
LABEL_DIR = IMAGE_DIR / "labellar"
ANNOTATIONS = ROOT / "data" / "annotations.csv"


def read_image(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


old = pd.read_csv(ANNOTATIONS)
conditions = old.groupby("image")["condition"].first().to_dict()
rows = []
labelled_images = set()

for label_path in sorted(LABEL_DIR.glob("*.txt")):
    stem = label_path.stem
    candidates = list(IMAGE_DIR.glob(stem + ".*"))
    candidates = [p for p in candidates if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    if not candidates:
        print(f"Skipping label without image: {label_path.name}")
        continue
    image_path = candidates[0]
    image = read_image(image_path)
    if image is None:
        print(f"Skipping unreadable image: {image_path.name}")
        continue
    height, width = image.shape[:2]
    condition = conditions.get(image_path.name)
    if condition is None:
        print(f"Missing condition for: {image_path.name}")
        continue

    labelled_images.add(image_path.name)
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if len(fields) != 5:
            continue
        _, cx, cy, bw, bh = map(float, fields)
        x1 = max(0, min(width - 1, round((cx - bw / 2) * width)))
        y1 = max(0, min(height - 1, round((cy - bh / 2) * height)))
        x2 = max(x1 + 1, min(width, round((cx + bw / 2) * width)))
        y2 = max(y1 + 1, min(height, round((cy + bh / 2) * height)))
        rows.append({"image": image_path.name, "condition": condition, "x1": x1, "y1": y1, "x2": x2, "y2": y2})

missing = sorted(set(conditions) - labelled_images)
for image_name in missing:
    rows.extend(old[old.image == image_name].to_dict("records"))

result = pd.DataFrame(rows, columns=["image", "condition", "x1", "y1", "x2", "y2"])
result.to_csv(ANNOTATIONS, index=False, encoding="utf-8")
print(f"Imported label files: {len(labelled_images)}")
print(f"Preserved existing annotations for images without labels: {missing}")
print(f"Total annotation rows: {len(result)}")
