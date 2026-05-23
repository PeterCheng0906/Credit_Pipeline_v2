"""Stage 1 model factory: Logistic Regression.

Returns a full sklearn Pipeline (StandardScaler → LogisticRegression).
Scaling is essential for logistic regression's convergence and coefficient
interpretability.

Usage:
    from src.models.stage1.logistic import build_pipeline

    pipeline = build_pipeline(random_seed=42, config=config)
    pipeline.fit(X_train, y_train)
    y_proba = pipeline.predict_proba(X_val)[:, 1]
"""
from __future__ import annotations

from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(
    random_seed: int = 42,
    config: dict[str, Any] | None = None,
) -> Pipeline:
    """Build a Logistic Regression pipeline for Stage 1 approval prediction.

    Reads hyperparameters from ``config["models"]["stage1"]["logistic_regression"]``
    if provided; otherwise uses safe defaults.

    Args:
        random_seed: Integer seed for reproducibility.
        config:      Optional config dict from load_config().

    Returns:
        Unfitted sklearn Pipeline(scaler, logistic_regression).
    """
    params: dict[str, Any] = {}
    if config is not None:
        params = dict(
            config.get("models", {})
                  .get("stage1", {})
                  .get("logistic_regression", {})
        )

    C            = float(params.get("C",            1.0))
    max_iter     = int(params.get("max_iter",       2000))
    solver       = str(params.get("solver",         "lbfgs"))
    class_weight = params.get("class_weight",       "balanced")

    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=C,
            max_iter=max_iter,
            solver=solver,
            class_weight=class_weight,
            random_state=random_seed,
            n_jobs=-1,
        )),
    ])
