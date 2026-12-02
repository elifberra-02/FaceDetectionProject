
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
summary = pd.read_csv(ROOT / "outputs" / "summary.csv")
order = ["original", "brightness_contrast", "manual_histogram", "clahe"]

for detector in ["haar", "yolo"]:
    data = summary[summary.detector == detector].set_index("condition").reindex(order)
    fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=180)
    x = range(len(order))
    ax.plot(x, data["F1"], marker="o", label="F1")
    ax.plot(x, data["MAE"], marker="s", label="MAE")
    ax.set_xticks(list(x), ["Original", "Brightness/\nContrast", "Manual\nHistogram", "CLAHE"])
    upper = max(1.05, float(data["F1"].max()) * 1.10, float(data["MAE"].max()) * 1.10)
    ax.set_ylim(0, upper)
    ax.set_ylabel("Score")
    ax.set_title(f"{detector.upper()} performance by image condition")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "outputs" / f"{detector}_performance.png", bbox_inches="tight")
    plt.close(fig)
    print(ROOT / "outputs" / f"{detector}_performance.png")
