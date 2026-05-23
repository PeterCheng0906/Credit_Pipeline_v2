"""Stage 3 model factory: Histogram-based Gradient Boosting Regressor.

Returns a full sklearn Pipeline (HistGradientBoostingRegressor).
HGBC natively handles numeric features with no preprocessing, but the
Pipeline wrapper is included to maintain a consistent artifact interface.

Advantages over LinearRegression for EARN prediction:
- Captures non-linear interactions (e.g. BAL threshold effects)
- Native handling of missing values via internal binning
- Typically achieves the lowest RMSE among Stage 3 candidates

Usage:
    from src.models.stage3.gradient_boosting import build_pipeline

    pipeline = build_pipeline(random_seed=42, config=config)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_val)
"""
from __future__ import annotations

from typing import Any

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline


def build_pipeline(
    random_seed: int = 42,
    config: dict[str, Any] | None = None,
) -> Pipeline:
    """Build a HistGradientBoosting Regressor pipeline for Stage 3 EARN prediction.

    Hyperparameters are tuned conservatively: shallow trees (max_depth=4)
    with a low learning_rate prevent overfitting on the ~1,050-row
    approved-account population.

    Args:
        random_seed: Integer seed for reproducibility.
        config:      Optional config dict from load_config(). Reads
                     config["models"]["stage3"]["gradient_boosting"].

    Returns:
        Unfitted sklearn Pipeline(gradient_boosting_regressor).
    """
    params: dict[str, Any] = {}
    if config is not None:
        params = dict(
            config.get("models", {})
                  .get("stage3", {})
                  .get("gradient_boosting", {})
        )

    max_iter      = int(params.get("n_estimators",   200))
    max_depth     = int(params.get("max_depth",      4))
    learning_rate = float(params.get("learning_rate", 0.05))

    return Pipeline([
        ("regressor", HistGradientBoostingRegressor(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_seed,
            early_stopping=False,
        )),
    ])
