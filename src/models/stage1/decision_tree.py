"""Stage 1 model factory: Decision Tree Classifier.

Returns a full sklearn Pipeline (StandardScaler → DecisionTreeClassifier).
The scaler is a no-op for tree models but keeps the interface consistent
and simplifies downstream persistence / preprocessing logic.

Usage:
    from src.models.stage1.decision_tree import build_pipeline

    pipeline = build_pipeline(random_seed=42, config=config)
    pipeline.fit(X_train, y_train)
"""
from __future__ import annotations

from typing import Any

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def build_pipeline(
    random_seed: int = 42,
    config: dict[str, Any] | None = None,
) -> Pipeline:
    """Build a Decision Tree pipeline for Stage 1 approval prediction.

    Depth is constrained to avoid overfitting on the relatively small
    credit dataset. class_weight="balanced" compensates for approval-rate
    imbalance.

    Args:
        random_seed: Integer seed for reproducibility.
        config:      Optional config dict from load_config().

    Returns:
        Unfitted sklearn Pipeline(scaler, decision_tree).
    """
    params: dict[str, Any] = {}
    if config is not None:
        params = dict(
            config.get("models", {})
                  .get("stage1", {})
                  .get("decision_tree", {})
        )

    max_depth        = int(params.get("max_depth",        5))
    min_samples_leaf = int(params.get("min_samples_leaf", 10))
    class_weight     = params.get("class_weight",         "balanced")

    return Pipeline([
        ("scaler", StandardScaler()),          # no-op for trees; consistent interface
        ("classifier", DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            random_state=random_seed,
        )),
    ])
