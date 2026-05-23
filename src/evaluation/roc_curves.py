"""ROC curve plot utility.

Saves a PNG binary ROC curve using matplotlib. Figures are never displayed
interactively — always saved to disk.

Usage:
    from src.evaluation.roc_curves import save_binary_roc_curve

    save_binary_roc_curve(
        y_true, y_proba,
        output_path="reports/figures/stage1_roc.png",
        title="Stage 1 Approval — Random Forest",
    )
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend; must precede pyplot import
import matplotlib.pyplot as plt
from sklearn.metrics import auc, roc_curve


def save_binary_roc_curve(
    y_true,
    y_proba,
    output_path: str | Path,
    title: str | None = None,
) -> None:
    """Render and save a binary ROC curve to a PNG file.

    Parent directories are created automatically. The figure is closed
    after saving so memory is not leaked between successive calls.

    Args:
        y_true:      Ground truth binary labels (0 / 1).
        y_proba:     Predicted probabilities for the positive class (1-D).
        output_path: Destination PNG file path.
        title:       Optional plot title (default: "ROC Curve").
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title or "ROC Curve")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
