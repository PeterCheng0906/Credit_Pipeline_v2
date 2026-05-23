"""Stage 3 model factory: Random Forest Regressor.

Returns a full sklearn Pipeline (StandardScaler → RandomForestRegressor).
Random forests capture non-linear interactions between features (e.g.
BAL × BK, LIMIT × DEL12) without requiring explicit feature crosses.

Scaling is included for interface consistency — Random Forests are
scale-invariant, but the StandardScaler step costs nothing at predict time
and keeps the artifact interface uniform across all Stage 3 pipelines.

Usage:
    from src.models.stage3.random_forest import build_pipeline

    pipeline = build_pipeline(random_seed=42, config=config)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_val)
"""
from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(
    random_seed: int = 42,
    config: dict[str, Any] | None = None,
) -> Pipeline:
    """Build a Random Forest Regressor pipeline for Stage 3 EARN prediction.

    Args:
        random_seed: Integer seed for reproducibility.
        config:      Optional config dict from load_config(). Reads
                     config["models"]["stage3"]["random_forest"].

    Returns:
        Unfitted sklearn Pipeline(scaler, random_forest_regressor).
    """
    params: dict[str, Any] = {}
    if config is not None:
        params = dict(
            config.get("models", {})
                  .get("stage3", {})
                  .get("random_forest", {})
        )

    n_estimators     = int(params.get("n_estimators",     200))
    max_depth        = int(params.get("max_depth",        10))
    min_samples_leaf = int(params.get("min_samples_leaf", 5))

    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            n_jobs=-1,
            random_state=random_seed,
        )),
    ])
