"""Create a visual comparison of the four evaluated image conditions.

The figure uses the same functions and fixed parameters as the experiment on a
dark outdoor photograph, so the report shows the spatial effect of each
transformation rather than only its histogram.
"""
from pathlib import Path
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.image_processing import brightness_contrast, clahe, manual_histogram_equalization

SOURCE = ROOT / "data" / "images" / "WhatsApp Image 2026-11-23 at 17.35.38.jpeg"
OUTPUT = ROOT / "outputs" / "enhancement_comparison.png"


def read_image(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def main():
    image = read_image(SOURCE)
    versions = {
        "Original": image,
        "Brightness / contrast\n(alpha=1.20, beta=15)": brightness_contrast(image),
        "Manual histogram\nequalization (CDF + LUT)": manual_histogram_equalization(image),
        "CLAHE\n(clipLimit=2.0, 8 x 8 tiles)": clahe(image),
    }

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.4), dpi=180)
    for ax, (name, version) in zip(axes.ravel(), versions.items()):
        ax.imshow(cv2.cvtColor(version, cv2.COLOR_BGR2RGB))
        ax.set_axis_off()
        ax.set_title(name, fontsize=11, fontweight="bold", pad=12)

    fig.suptitle(
        "The same low-light image under the four evaluated conditions",
        fontsize=14,
        fontweight="bold",
        color="#1F4E78",
        y=1.0,
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.01, wspace=0.04, hspace=0.28)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
