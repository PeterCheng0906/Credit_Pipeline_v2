"""Regression evaluation metrics for Stage 3.

Provides unified metric computation for models predicting EARN.

Metric output format:
    {
        "mae":           float,
        "rmse":          float,
        "r2":            float,
        "mean_residual": float,
        "model_name":    str,
    }
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "",
) -> dict[str, Any]:
    """Compute regression evaluation metrics for Stage 3.

    Args:
        y_true:     Ground truth EARN values.
        y_pred:     Predicted EARN values.
        model_name: Optional model identifier stored in the output dict.

    Returns:
        Dictionary with MAE, RMSE, R², mean residual, and model_name.
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    mean_residual = float(np.mean(y_true_arr - y_pred_arr))

    return {
        "mae":           mae,
        "rmse":          rmse,
        "r2":            r2,
        "mean_residual": mean_residual,
        "model_name":    model_name,
    }


# ─── Legacy alias ─────────────────────────────────────────────────────────────


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "",
) -> dict[str, Any]:
    """Alias for regression_metrics (scaffold-compatible name)."""
    return regression_metrics(y_true, y_pred, model_name=model_name)


def compute_residual_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate residual diagnostic summary statistics.

    Args:
        y_true:    Ground truth EARN values.
        y_pred:    Predicted EARN values.
        save_path: If provided, saves a residuals-vs-fitted scatter plot PNG.

    Returns:
        Dict with residual_std and mean_residual.
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    residuals  = y_true_arr - y_pred_arr

    if save_path is not None:
        _save_residuals_plot(y_pred_arr, residuals, Path(save_path))

    return {
        "residual_std":  float(np.std(residuals)),
        "mean_residual": float(np.mean(residuals)),
    }


# ─── Regression plot helpers ──────────────────────────────────────────────────


def save_actual_vs_predicted_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str | Path,
    title: str = "Actual vs Predicted",
) -> None:
    """Save an actual-vs-predicted scatter plot for a regression model.

    A diagonal 45° reference line marks perfect prediction. Points above
    the line are under-predicted; points below are over-predicted.

    Args:
        y_true:      Ground truth target values.
        y_pred:      Model predictions.
        output_path: Path where the PNG will be saved (directories created).
        title:       Plot title.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_pred_arr, y_true_arr, alpha=0.45, s=25, color="#2980b9", edgecolors="none")

    lo = min(y_true_arr.min(), y_pred_arr.min())
    hi = max(y_true_arr.max(), y_pred_arr.max())
    margin = (hi - lo) * 0.05
    ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin],
            "r--", linewidth=1.2, label="Perfect prediction")

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)


def save_residuals_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str | Path,
    title: str = "Residuals vs Fitted",
) -> None:
    """Save a residuals-vs-fitted scatter plot.

    Residuals = y_true − y_pred.  A horizontal reference line at zero
    marks unbiased predictions.  Systematic patterns indicate model
    mis-specification.

    Args:
        y_true:      Ground truth target values.
        y_pred:      Model predictions.
        output_path: Path where the PNG will be saved (directories created).
        title:       Plot title.
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    _save_residuals_plot(y_pred_arr, y_true_arr - y_pred_arr, Path(output_path), title)


def _save_residuals_plot(
    y_fitted: np.ndarray,
    residuals: np.ndarray,
    output_path: Path,
    title: str = "Residuals vs Fitted",
) -> None:
    """Internal helper that writes the residual scatter."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_fitted, residuals, alpha=0.45, s=25, color="#27ae60", edgecolors="none")
    ax.axhline(0, color="red", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Fitted values")
    ax.set_ylabel("Residuals (actual − predicted)")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
