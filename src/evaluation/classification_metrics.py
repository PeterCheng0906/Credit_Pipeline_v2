"""Classification evaluation metrics for Stages 1 and 2.

Provides unified metric computation for binary (Stage 1) and multiclass
(Stage 2) classifiers. All metrics are returned as structured dicts
consumed by report_builder.

Binary metric output (Stage 1):
    {
        "accuracy":  float,
        "precision": float,
        "recall":    float,
        "f1":        float,
        "roc_auc":   float | None,   # None when y_proba not provided
        "threshold": float,
    }

Multiclass metric output (Stage 2):
    {
        "accuracy":        float,
        "macro_f1":        float,
        "weighted_f1":     float,
        "macro_precision": float,
        "macro_recall":    float,
        "per_class": {
            "<label>": {"precision": float, "recall": float, "f1": float},
            ...
        },
    }
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ─── Binary (Stage 1) ─────────────────────────────────────────────────────────


def binary_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary classification metrics for Stage 1.

    Args:
        y_true:    Ground truth labels (0 / 1).
        y_pred:    Predicted labels (0 / 1) at the given threshold.
        y_proba:   Predicted probabilities for the positive class (1-D array).
                   Required for ROC AUC. Pass None to skip AUC.
        threshold: Decision threshold used to produce y_pred.
                   Stored in the output dict for provenance only.

    Returns:
        Structured metric dict (see module docstring).
    """
    result: dict[str, Any] = {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "roc_auc":   None,
    }
    if y_proba is not None:
        result["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    return result


# ─── Multiclass (Stage 2) ─────────────────────────────────────────────────────


def multiclass_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    class_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Compute multiclass classification metrics for Stage 2.

    Args:
        y_true:        Ground truth class labels (strings or ints).
        y_pred:        Predicted class labels.
        y_proba:       Class probability matrix (n_samples × n_classes).
                       Used for OvR ROC AUC if provided.
        class_labels:  Ordered list of class names for per-class reporting.
                       If None, uses sorted unique values from y_true ∪ y_pred.

    Returns:
        Structured metric dict (see module docstring).
    """
    if class_labels is None:
        class_labels = sorted(set(np.concatenate([
            np.asarray(y_true).ravel(),
            np.asarray(y_pred).ravel(),
        ])), key=str)

    report = classification_report(
        y_true, y_pred,
        labels=class_labels,
        output_dict=True,
        zero_division=0,
    )

    per_class = {
        str(cls): {
            "precision": float(report[str(cls)]["precision"]),
            "recall":    float(report[str(cls)]["recall"]),
            "f1":        float(report[str(cls)]["f1-score"]),
        }
        for cls in class_labels
        if str(cls) in report
    }

    result: dict[str, Any] = {
        "accuracy":        float(accuracy_score(y_true, y_pred)),
        "macro_f1":        float(f1_score(y_true, y_pred, average="macro",    zero_division=0)),
        "weighted_f1":     float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall":    float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "per_class":       per_class,
    }

    if y_proba is not None:
        try:
            result["roc_auc_ovr"] = float(
                roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
            )
        except ValueError:
            result["roc_auc_ovr"] = None

    return result


# ─── Optional per-class convenience ───────────────────────────────────────────


def per_class_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_labels: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Return per-class precision, recall, and F1 as a plain dict.

    Args:
        y_true:       Ground truth labels.
        y_pred:       Predicted labels.
        class_labels: Optional ordered label list.

    Returns:
        {"<class>": {"precision": float, "recall": float, "f1": float}, ...}
    """
    if class_labels is None:
        class_labels = sorted(set(np.concatenate([
            np.asarray(y_true).ravel(),
            np.asarray(y_pred).ravel(),
        ])), key=str)

    report = classification_report(
        y_true, y_pred,
        labels=class_labels,
        output_dict=True,
        zero_division=0,
    )
    return {
        str(cls): {
            "precision": float(report[str(cls)]["precision"]),
            "recall":    float(report[str(cls)]["recall"]),
            "f1":        float(report[str(cls)]["f1-score"]),
        }
        for cls in class_labels
        if str(cls) in report
    }


# ─── Legacy aliases (preserve original scaffold names) ────────────────────────


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Alias for binary_classification_metrics (scaffold-compatible name)."""
    return binary_classification_metrics(y_true, y_pred, y_proba=y_prob, threshold=threshold)


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    class_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Alias for multiclass_classification_metrics (scaffold-compatible name)."""
    return multiclass_classification_metrics(
        y_true, y_pred, y_proba=y_prob, class_labels=class_labels
    )


# ─── Plot stubs (implemented as separate modules in Step 4) ───────────────────


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str] | None = None,
    title: str = "Confusion Matrix",
    save_path: str | None = None,
) -> None:
    """Plot and optionally save a confusion matrix. See confusion_matrix.py."""
    from src.evaluation.confusion_matrix import save_confusion_matrix_plot
    if save_path is None:
        raise ValueError("save_path is required. Pass a file path for the PNG.")
    save_confusion_matrix_plot(y_true, y_pred, labels or [], save_path, title=title)


def plot_roc_curves(
    roc_data: dict[str, dict[str, Any]],
    title: str = "ROC Curves",
    save_path: str | None = None,
) -> None:
    """Plot overlaid ROC curves for multiple models. See roc_curves.py."""
    raise NotImplementedError("Implemented in Step 8 (multi-model ROC overlay).")
