"""Stage 3 model factory: ElasticNet Regression (optional).

Returns a full sklearn Pipeline (StandardScaler → ElasticNet).
ElasticNet combines L1 (lasso) and L2 (ridge) regularisation, which is
useful when there are correlated predictors and automatic feature selection
is desirable. The l1_ratio controls the mix: 0 → pure Ridge, 1 → pure Lasso.

This model is optional — if it fails to import or converge it is silently
skipped by _build_model_candidates() in run_stage3.py.

Usage:
    from src.models.stage3.elastic_net import build_pipeline

    pipeline = build_pipeline(random_seed=42, config=config)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_val)
"""
from __future__ import annotations

from typing import Any

from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(
    random_seed: int = 42,
    config: dict[str, Any] | None = None,
) -> Pipeline:
    """Build an ElasticNet Regression pipeline for Stage 3 EARN prediction.

    Args:
        random_seed: Integer seed for reproducibility (used in coordinate-descent solver).
        config:      Optional config dict from load_config(). Reads
                     config["models"]["stage3"]["elastic_net"].

    Returns:
        Unfitted sklearn Pipeline(scaler, elastic_net).
    """
    params: dict[str, Any] = {}
    if config is not None:
        params = dict(
            config.get("models", {})
                  .get("stage3", {})
                  .get("elastic_net", {})
        )

    alpha    = float(params.get("alpha",    1.0))
    l1_ratio = float(params.get("l1_ratio", 0.5))
    max_iter = int(params.get("max_iter",   5000))

    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", ElasticNet(
            alpha=alpha,
            l1_ratio=l1_ratio,
            max_iter=max_iter,
            random_state=random_seed,
        )),
    ])
