"""Stage 2 model factory: Random Forest Classifier (multiclass).

Returns a full sklearn Pipeline (StandardScaler → RandomForestClassifier).
Random forests are scale-invariant, but the scaler is included to keep
the artifact interface consistent across all Stage 2 pipelines.

Since training data is already balanced by the resampler, class_weight is
not set here (it would double-weight the already-upsampled minority classes).

Usage:
    from src.models.stage2.random_forest import build_pipeline

    pipeline = build_pipeline(random_seed=42, config=config)
    pipeline.fit(X_train_resampled, y_train_resampled)
"""
from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(
    random_seed: int = 42,
    config: dict[str, Any] | None = None,
) -> Pipeline:
    """Build a Random Forest pipeline for Stage 2 limit-tier prediction.

    Args:
        random_seed: Integer seed for reproducibility.
        config:      Optional config dict from load_config().

    Returns:
        Unfitted sklearn Pipeline(scaler, random_forest).
    """
    params: dict[str, Any] = {}
    if config is not None:
        params = dict(
            config.get("models", {})
                  .get("stage2", {})
                  .get("random_forest", {})
        )

    n_estimators     = int(params.get("n_estimators",     200))
    max_depth        = int(params.get("max_depth",        10))
    min_samples_leaf = int(params.get("min_samples_leaf", 3))

    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            n_jobs=-1,
            random_state=random_seed,
        )),
    ])
