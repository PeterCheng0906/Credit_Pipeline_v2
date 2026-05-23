"""Stage 2 model factory: Support Vector Classifier (optional).

Returns a full sklearn Pipeline (StandardScaler → SVC).  Scaling is
mandatory for RBF-kernel SVMs — unscaled features cause the kernel
to be dominated by high-variance dimensions.

This model is optional.  The pipeline runner imports it inside a
try/except block with a configurable timeout to prevent it from
blocking the full training run.

Runtime note:
    SVC with probability=True requires an additional 5-fold cross-
    validation step internally (Platt scaling).  On ~2,100 resampled
    training rows this typically completes in 3–10 seconds.  On very
    large datasets it may be too slow — set ``include_svm=False`` in
    run_stage2.py in that case.

Usage:
    from src.models.stage2.svm import build_pipeline

    pipeline = build_pipeline(random_seed=42)
    pipeline.fit(X_train_resampled, y_train_resampled)
"""
from __future__ import annotations

from typing import Any

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_pipeline(  # pylint: disable=unused-argument
    random_seed: int = 42,
    config: dict[str, Any] | None = None,  # noqa: ARG001 (reserved for future use)
) -> Pipeline:
    """Build an RBF-kernel SVC pipeline for Stage 2 limit-tier prediction.

    Args:
        random_seed: Integer seed for reproducibility.
        config:      Reserved for future hyperparameter overrides.

    Returns:
        Unfitted sklearn Pipeline(scaler, svc).
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,       # required for soft voting & AUC
            class_weight="balanced",
            max_iter=2000,
            random_state=random_seed,
        )),
    ])
