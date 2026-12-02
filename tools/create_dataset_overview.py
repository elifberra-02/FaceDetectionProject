"""Create a representative dataset overview figure for the report.

The figure shows one raw (unannotated) image from each dataset category and
prints the category image/face counts taken directly from annotations.csv.
"""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "dataset_overview.png"

REPRESENTATIVES = {
    "normal": "WhatsApp Image 2026-11-21 at 19.32.22.jpeg",
    "low_light": "WhatsApp Image 2026-11-21 at 19.31.06.jpeg",
    "challenging": "WhatsApp Image 2026-11-23 at 17.46.05 (1).jpeg",
}

TITLES = {
    "normal": "Normal lighting",
    "low_light": "Low light",
    "challenging": "Challenging",
}
DESCRIPTIONS = {
    "normal": "clear faces under daylight or\nordinary indoor illumination",
    "low_light": "night or weak artificial light;\none partially visible face",
    "challenging": "crowded scene with one large and\nmany small background faces",
}


def read_image(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main():
    ann = pd.read_csv(ROOT / "data" / "annotations.csv")
    image_counts = ann.groupby("condition")["image"].nunique().to_dict()
    face_counts = ann.groupby("condition").size().to_dict()

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.0), dpi=190)
    for ax, (condition, filename) in zip(axes, REPRESENTATIVES.items()):
        image = read_image(ROOT / "data" / "images" / filename)
        ax.imshow(image)
        ax.set_axis_off()
        ax.set_title(
            f"{TITLES[condition]}\n{image_counts[condition]} images | {face_counts[condition]} annotated faces",
            fontsize=11,
            fontweight="bold",
            pad=8,
        )
        ax.text(
            0.5,
            -0.07,
            DESCRIPTIONS[condition],
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9,
            color="#333333",
        )

    fig.suptitle(
        "Representative images from the three dataset categories (raw inputs, no annotation boxes)",
        fontsize=13,
        fontweight="bold",
        color="#1F4E78",
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.80, bottom=0.14, wspace=0.04)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
