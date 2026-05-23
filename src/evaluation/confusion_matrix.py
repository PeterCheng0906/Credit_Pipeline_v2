"""Confusion matrix plot utility.

Saves a PNG confusion matrix heatmap using matplotlib only (no seaborn
dependency). Figures are never displayed interactively — always saved to disk.

Usage:
    from src.evaluation.confusion_matrix import save_confusion_matrix_plot

    save_confusion_matrix_plot(
        y_true, y_pred,
        labels=["Rejected", "Approved"],
        output_path="reports/figures/stage1_confusion.png",
        title="Stage 1 Approval Model",
    )
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend; must precede pyplot import
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


def save_confusion_matrix_plot(
    y_true,
    y_pred,
    labels: list[str],
    output_path: str | Path,
    title: str | None = None,
) -> None:
    """Render and save a confusion matrix heatmap to a PNG file.

    Parent directories are created automatically. The figure is closed
    after saving so memory is not leaked between successive calls.

    Args:
        y_true:      Ground truth labels.
        y_pred:      Predicted labels.
        labels:      Ordered list of class names for axis ticks.
        output_path: Destination PNG file path.
        title:       Optional plot title (default: "Confusion Matrix").
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, labels=labels if labels else None)
    n = len(cm)
    label_list = labels if labels else [str(i) for i in range(n)]

    fig, ax = plt.subplots(figsize=(max(5, n * 1.5), max(4, n * 1.2)))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(label_list, rotation=45, ha="right")
    ax.set_yticklabels(label_list)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title or "Confusion Matrix")

    thresh = cm.max() / 2.0
    for i in range(n):
        for j in range(n):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
            )

    plt.tight_layout()
    fig.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
