from pathlib import Path
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.image_processing import brightness_contrast, manual_histogram_equalization, clahe


SOURCE = ROOT / "data" / "images" / "image copy 2.png"
OUTPUT = ROOT / "outputs" / "image_copy_2_histogram_analysis.png"


def read_image(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


image = read_image(SOURCE)
versions = {
    "Original": image,
    "Brightness / Contrast": brightness_contrast(image),
    "Manual Histogram": manual_histogram_equalization(image),
    "CLAHE": clahe(image),
}

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 4, figsize=(14, 6.8), constrained_layout=True)
fig.suptitle("Image enhancement and grayscale histograms: image_copy_2.png", fontsize=14, fontweight="bold")

for column, (name, version) in enumerate(versions.items()):
    axes[0, column].imshow(cv2.cvtColor(version, cv2.COLOR_BGR2RGB))
    axes[0, column].set_title(name, fontsize=10)
    axes[0, column].axis("off")

    gray = cv2.cvtColor(version, cv2.COLOR_BGR2GRAY)
    axes[1, column].hist(gray.ravel(), bins=256, range=(0, 256), color="#2F5D8C", alpha=0.9)
    axes[1, column].set_xlim(0, 255)
    axes[1, column].set_xlabel("Pixel value", fontsize=8)
    axes[1, column].set_ylabel("Frequency", fontsize=8)
    axes[1, column].tick_params(labelsize=7)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT, dpi=220, bbox_inches="tight")
print(OUTPUT)
