"""Stage 2 model factory: Histogram-based Gradient Boosting Classifier.

Uses sklearn's HistGradientBoostingClassifier, which supports native
multiclass classification without requiring OVR decomposition.

No preprocessing step is needed for HGBC (internal binning is
scale-invariant), but the Pipeline wrapper is included to maintain a
consistent artifact interface with all other Stage 2 models.

Usage:
    from src.models.stage2.gradient_boosting import build_pipeline

    pipeline = build_pipeline(random_seed=42, config=config)
    pipeline.fit(X_train_resampled, y_train_resampled)
    proba = pipeline.predict_proba(X_val)   # (n, 3)
"""
from __future__ import annotations

from typing import Any

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline


def build_pipeline(
    random_seed: int = 42,
    config: dict[str, Any] | None = None,
) -> Pipeline:
    """Build a HistGradientBoosting pipeline for Stage 2 limit-tier prediction.

    Hyperparameters are intentionally modest to avoid overfitting on the
    ~1,100-row approved-applicant population.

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
                  .get("stage2", {})
                  .get("gradient_boosting", {})
        )

    max_iter      = int(params.get("n_estimators",   200))
    max_depth     = int(params.get("max_depth",      4))
    learning_rate = float(params.get("learning_rate", 0.05))

    return Pipeline([
        ("classifier", HistGradientBoostingClassifier(
            max_iter=max_iter,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_seed,
            early_stopping=False,
        )),
    ])
