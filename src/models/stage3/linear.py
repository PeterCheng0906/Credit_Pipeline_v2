"""Stage 3 model factory: Linear Regression baseline.

Returns a full sklearn Pipeline (StandardScaler → LinearRegression).
This is the OLS baseline — zero hyperparameters, fully interpretable
coefficients, and the fastest training of all Stage 3 models.

Scaling is applied to normalise coefficient magnitudes across the 21
Stage 3 features (mix of raw applicant data + post-account variables).

Usage:
    from src.models.stage3.linear import build_pipeline

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_val)
"""
from __future__ import annotations

from typing import Any

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(  # pylint: disable=unused-argument
    random_seed: int = 42,  # noqa: ARG001 — OLS has no randomness; kept for uniform interface
    config: dict[str, Any] | None = None,  # noqa: ARG001 — no hyperparameters to configure
) -> Pipeline:
    """Build an OLS Linear Regression pipeline for Stage 3 EARN prediction.

    Args:
        random_seed: Unused (OLS is deterministic). Kept for uniform factory interface.
        config:      Unused (no hyperparameters). Kept for uniform factory interface.

    Returns:
        Unfitted sklearn Pipeline(scaler, linear_regression).
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression(
            n_jobs=-1,
        )),
    ])
