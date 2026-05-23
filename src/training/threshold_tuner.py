"""Classification threshold tuning for binary classifiers (Stage 1).

Sweeps decision thresholds from 0.10 to 0.90 and selects the value
that maximises the target metric (default: F1 score).

Design contract:
    - Threshold is selected on the VALIDATION set only.
    - The selected threshold is locked before any test-set evaluation.
    - Test-set evaluation always uses the pre-locked threshold.
    - Saves an optional threshold-curve figure to reports/figures/.

Usage:
    from src.training.threshold_tuner import select_optimal_threshold

    best_threshold = select_optimal_threshold(
        y_true=y_val,
        y_prob=model.predict_proba(X_val)[:, 1],
        metric="f1",
        save_path=figures_dir / "stage1_threshold_curve.png",
    )
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


# Default threshold grid: 0.10 → 0.90 in steps of 0.05  (17 points)
DEFAULT_THRESHOLDS = np.arange(0.10, 0.91, 0.05)

_VALID_METRICS = ("f1", "precision", "recall")


# ─── Public API ───────────────────────────────────────────────────────────────


def sweep_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
    metric: str = "f1",
) -> dict[str, Any]:
    """Compute precision, recall, and F1 at each candidate threshold.

    Args:
        y_true:     Ground truth binary labels (0 / 1).
        y_prob:     Predicted probabilities for the positive class (1-D).
        thresholds: Array of threshold values to evaluate.
                    Defaults to np.arange(0.10, 0.91, 0.05).
        metric:     Primary metric used to identify the optimal threshold.
                    One of {"f1", "precision", "recall"}.

    Returns:
        Dictionary with keys:
            thresholds       (np.ndarray)  — the evaluated grid
            precision        (np.ndarray)  — precision at each threshold
            recall           (np.ndarray)  — recall at each threshold
            f1               (np.ndarray)  — F1 at each threshold
            optimal_threshold (float)      — threshold maximising ``metric``

    Raises:
        ValueError: If ``metric`` is not one of the valid options.
    """
    if metric not in _VALID_METRICS:
        raise ValueError(
            f"metric must be one of {_VALID_METRICS}. Got: {metric!r}"
        )

    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    precisions, recalls, f1s = [], [], []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        precisions.append(float(precision_score(y_true, y_pred, zero_division=0)))
        recalls.append(float(recall_score(y_true, y_pred, zero_division=0)))
        f1s.append(float(f1_score(y_true, y_pred, zero_division=0)))

    prec_arr = np.array(precisions)
    rec_arr  = np.array(recalls)
    f1_arr   = np.array(f1s)

    metric_arr = {"f1": f1_arr, "precision": prec_arr, "recall": rec_arr}[metric]
    best_idx = int(np.argmax(metric_arr))

    return {
        "thresholds":         thresholds,
        "precision":          prec_arr,
        "recall":             rec_arr,
        "f1":                 f1_arr,
        "optimal_threshold":  float(thresholds[best_idx]),
    }


def select_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "f1",
    save_path: str | Path | None = None,
) -> float:
    """Select the threshold that maximises ``metric`` on the provided set.

    Calls sweep_thresholds() and optionally saves the P/R/F1-vs-threshold
    curve figure.

    Args:
        y_true:    Ground truth binary labels (validation set).
        y_prob:    Predicted probabilities for the positive class.
        metric:    Metric to maximise. One of {"f1", "precision", "recall"}.
        save_path: File path for the saved threshold-curve PNG.
                   Pass None to skip saving.

    Returns:
        Optimal threshold float in [0.10, 0.90].
    """
    results = sweep_thresholds(y_true, y_prob, metric=metric)

    if save_path is not None:
        _save_threshold_curve(results, Path(save_path))

    return results["optimal_threshold"]


# ─── Internal helpers ─────────────────────────────────────────────────────────


def _save_threshold_curve(results: dict[str, Any], save_path: Path) -> None:
    """Render and save precision / recall / F1 vs. threshold to a PNG."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    thresholds = results["thresholds"]
    opt        = results["optimal_threshold"]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, results["precision"], "b-o", markersize=4, label="Precision")
    ax.plot(thresholds, results["recall"],    "r-o", markersize=4, label="Recall")
    ax.plot(thresholds, results["f1"],        "g-o", markersize=4, label="F1")
    ax.axvline(
        x=opt, color="gray", linestyle="--",
        label=f"Optimal threshold = {opt:.2f}",
    )
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title("Stage 1 — Threshold vs. Precision / Recall / F1")
    ax.legend(loc="lower left")
    ax.set_xlim([0.05, 0.95])
    ax.set_ylim([0.0, 1.05])
    plt.tight_layout()
    fig.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
