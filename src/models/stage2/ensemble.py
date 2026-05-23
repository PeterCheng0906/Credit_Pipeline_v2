"""Stage 2 model factory: Soft-Voting Ensemble Classifier.

Combines multinomial LR, random forest, and gradient boosting via soft
voting (averaged class probabilities).  Soft voting outperforms hard
voting when the individual classifiers produce well-calibrated probabilities,
which is generally true for these three model families.

Stacking was evaluated but excluded here:
    - With only ~1,100 approved applicants and a 70/15/15 split, stacking
      cross-validation folds are very small for minority classes (L10000 ≈ 29
      train rows), making meta-learner training unreliable.
    - Stacking consistently overfits on L10000 in cross-validation.
    - The simpler soft-voting ensemble generalises more robustly.

Usage:
    from src.models.stage2.ensemble import build_pipeline

    pipeline = build_pipeline(random_seed=42, config=config)
    pipeline.fit(X_train_resampled, y_train_resampled)
    proba = pipeline.predict_proba(X_val)   # (n, 3)
"""
from __future__ import annotations

from typing import Any

from sklearn.ensemble import VotingClassifier
from sklearn.pipeline import Pipeline

from src.models.stage2.gradient_boosting import build_pipeline as _build_gb
from src.models.stage2.multinomial_lr import build_pipeline as _build_lr
from src.models.stage2.random_forest import build_pipeline as _build_rf


def build_pipeline(
    random_seed: int = 42,
    config: dict[str, Any] | None = None,
) -> Pipeline:
    """Build a soft-voting ensemble pipeline for Stage 2 limit-tier prediction.

    Base estimators (each a fresh Pipeline instance):
        - multinomial_lr    (logistic regression)
        - random_forest     (random forest)
        - gradient_boosting (HistGradientBoosting)

    Voting is "soft" — class probabilities are averaged, which leverages
    calibration information from each classifier.

    Args:
        random_seed: Integer seed passed to each base estimator.
        config:      Optional config dict from load_config().

    Returns:
        Unfitted sklearn Pipeline(voting_classifier).
    """
    lr = _build_lr(random_seed=random_seed, config=config)
    rf = _build_rf(random_seed=random_seed, config=config)
    gb = _build_gb(random_seed=random_seed, config=config)

    voting_clf = VotingClassifier(
        estimators=[
            ("lr", lr),
            ("rf", rf),
            ("gb", gb),
        ],
        voting="soft",
        n_jobs=-1,
    )

    # Wrap in Pipeline for a consistent save/load interface
    return Pipeline([
        ("classifier", voting_clf),
    ])
