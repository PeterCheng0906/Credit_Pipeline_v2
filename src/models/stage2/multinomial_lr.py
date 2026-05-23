"""Stage 2 model factory: Multinomial Logistic Regression.

Returns a full sklearn Pipeline (StandardScaler → LogisticRegression).
Scaling is essential for logistic regression convergence and coefficient
interpretability across three LIMIT tiers.

Usage:
    from src.models.stage2.multinomial_lr import build_pipeline

    pipeline = build_pipeline(random_seed=42, config=config)
    pipeline.fit(X_train_resampled, y_train_resampled)
    y_pred = pipeline.predict(X_val)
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
    """Build a multinomial Logistic Regression pipeline for Stage 2.

    Uses solver="lbfgs" which natively supports multinomial cross-entropy.
    class_weight is NOT set here because resampling is applied before
    fitting — the training set is already balanced.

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
                  .get("stage2", {})
                  .get("multinomial_lr", {})
        )

    C        = float(params.get("C",        1.0))
    max_iter = int(params.get("max_iter",   2000))
    solver   = str(params.get("solver",     "lbfgs"))

    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=C,
            max_iter=max_iter,
            solver=solver,
            # multi_class="multinomial" is the default in sklearn ≥ 1.5
            # and the parameter itself was deprecated — omit it.
            random_state=random_seed,
            n_jobs=-1,
        )),
    ])
