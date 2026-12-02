from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.image_processing import manual_histogram_equalization


total_pixels = 0
equal_pixels = 0
max_difference = 0
image_count = 0
different_images = []

for path in sorted((ROOT / "data" / "images").iterdir()):
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        continue
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        continue

    own = manual_histogram_equalization(image)
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    reference = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    difference = np.abs(own.astype(np.int16) - reference.astype(np.int16))
    max_difference = max(max_difference, int(difference.max()))
    pixels = image.shape[0] * image.shape[1]
    equal = int(np.all(own == reference, axis=2).sum())
    total_pixels += pixels
    equal_pixels += equal
    image_count += 1
    if difference.max():
        different_images.append(path.name)

print(f"images={image_count}")
print(f"max_difference={max_difference}")
print(f"equal_pixels={equal_pixels}/{total_pixels}")
print(f"equal_percent={100 * equal_pixels / total_pixels:.6f}")
print(f"different_images={len(different_images)}")
