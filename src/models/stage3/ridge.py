"""Stage 3 model factory: Ridge Regression.

Returns a full sklearn Pipeline (StandardScaler → Ridge).
Ridge adds L2 regularisation to the OLS objective, which reduces
overfitting when features are correlated (e.g. UTL and BAL) and
provides numerically stable coefficient estimates.

Scaling is mandatory — Ridge penalises the squared magnitude of
coefficients, so unscaled high-variance features would be penalised
disproportionately.

Usage:
    from src.models.stage3.ridge import build_pipeline

    pipeline = build_pipeline(random_seed=42, config=config)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_val)
"""
from __future__ import annotations

from typing import Any

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(  # pylint: disable=unused-argument
    random_seed: int = 42,  # noqa: ARG001 — Ridge is deterministic; kept for uniform interface
    config: dict[str, Any] | None = None,
) -> Pipeline:
    """Build a Ridge Regression pipeline for Stage 3 EARN prediction.

    Args:
        random_seed: Unused (Ridge is deterministic). Kept for uniform factory interface.
        config:      Optional config dict from load_config(). Reads
                     config["models"]["stage3"]["ridge"]["alpha"].

    Returns:
        Unfitted sklearn Pipeline(scaler, ridge).
    """
    params: dict[str, Any] = {}
    if config is not None:
        params = dict(
            config.get("models", {})
                  .get("stage3", {})
                  .get("ridge", {})
        )

    alpha = float(params.get("alpha", 1.0))

    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", Ridge(
            alpha=alpha,
        )),
    ])
