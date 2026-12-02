from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

root = Path(__file__).resolve().parent
fig, ax = plt.subplots(figsize=(11, 6.5), dpi=180)
ax.set_xlim(0, 10)
ax.set_ylim(0, 7)
ax.axis("off")

boxes = [
    (0.5, 5.7, 2.0, 0.7, "23 original images\n+ 87 face boxes"),
    (3.0, 5.7, 2.0, 0.7, "Ground truth\nreview"),
    (5.5, 5.7, 2.0, 0.7, "Four image conditions\nOriginal / BC / HE / CLAHE"),
    (8.0, 5.7, 1.5, 0.7, "Same inputs\nfor both"),
    (1.7, 3.5, 2.3, 0.8, "Haar Cascade\nfixed parameters"),
    (6.0, 3.5, 2.3, 0.8, "YOLOv8n-Face\nconfidence 0.25"),
    (3.7, 1.2, 2.6, 0.9, "IoU matching >= 0.50\nTP / FP / FN / F1 / MAE / time"),
]
for x, y, w, h, label in boxes:
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                           linewidth=1.5, edgecolor="#1F4E78", facecolor="#EAF2F8")
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9, color="#111111")

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                                 linewidth=1.2, color="#555555"))

arrow(2.5, 6.05, 3.0, 6.05)
arrow(5.0, 6.05, 5.5, 6.05)
arrow(7.5, 6.05, 8.0, 6.05)
arrow(8.75, 5.7, 7.15, 4.3)
arrow(8.75, 5.7, 2.85, 4.3)
arrow(2.85, 3.5, 4.7, 2.1)
arrow(7.15, 3.5, 5.3, 2.1)

ax.text(5, 6.8, "Face Detection Project Workflow", ha="center", va="center",
        fontsize=15, fontweight="bold", color="#1F4E78")
fig.tight_layout()
fig.savefig(root / "FLOWCHART.png", bbox_inches="tight", facecolor="white")
plt.close(fig)
