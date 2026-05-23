"""Stage 1 model factory: Histogram-based Gradient Boosting Classifier.

Uses sklearn's HistGradientBoostingClassifier (sklearn ≥ 1.0), which:
  - natively handles moderate-sized datasets efficiently
  - does not require separate scaling (internal binning is scale-invariant)
  - supports early stopping if needed

The Pipeline wrapper has no preprocessing step for this model, keeping the
artifact consistent with the other Stage 1 pipelines structurally.

Usage:
    from src.models.stage1.gradient_boosting import build_pipeline

    pipeline = build_pipeline(random_seed=42, config=config)
    pipeline.fit(X_train, y_train)
    y_proba = pipeline.predict_proba(X_val)[:, 1]
"""
from __future__ import annotations

from typing import Any

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline


def build_pipeline(
    random_seed: int = 42,
    config: dict[str, Any] | None = None,
) -> Pipeline:
    """Build a HistGradientBoosting pipeline for Stage 1 approval prediction.

    Hyperparameters are intentionally modest to avoid overfitting on the
    relatively small credit dataset (~1,500 rows).

    Args:
        random_seed: Integer seed for reproducibility.
        config:      Optional config dict from load_config().

    Returns:
        Unfitted sklearn Pipeline(gradient_boosting).
    """
    params: dict[str, Any] = {}
    if config is not None:
        params = dict(
            config.get("models", {})
                  .get("stage1", {})
                  .get("gradient_boosting", {})
        )

    max_iter      = int(params.get("n_estimators",  200))
    max_depth     = int(params.get("max_depth",     4))
    learning_rate = float(params.get("learning_rate", 0.05))

    return Pipeline([
        ("classifier", HistGradientBoostingClassifier(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_seed,
            early_stopping=False,   # fixed iteration count; dataset is small
        )),
    ])
