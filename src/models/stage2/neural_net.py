"""Stage 2 model factory: MLP Neural Network Classifier.

Returns a full sklearn Pipeline (StandardScaler → MLPClassifier).
Scaling is critical for MLP convergence — without it, gradient descent
can be extremely slow or fail entirely on features with different scales.

Architecture:
    Two-hidden-layer network: (64, 32) → softmax output (3 classes).
    Early stopping monitors a held-out fraction of the training data to
    prevent overfitting on the small (~1,100-row) approved population.

Usage:
    from src.models.stage2.neural_net import build_pipeline

    pipeline = build_pipeline(random_seed=42, config=config)
    pipeline.fit(X_train_resampled, y_train_resampled)
    proba = pipeline.predict_proba(X_val)   # (n, 3)
"""
from __future__ import annotations

from typing import Any

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(
    random_seed: int = 42,
    config: dict[str, Any] | None = None,
) -> Pipeline:
    """Build a MLP neural network pipeline for Stage 2 limit-tier prediction.

    Args:
        random_seed: Integer seed for reproducibility.
        config:      Optional config dict from load_config().

    Returns:
        Unfitted sklearn Pipeline(scaler, mlp_classifier).
    """
    params: dict[str, Any] = {}
    if config is not None:
        params = dict(
            config.get("models", {})
                  .get("stage2", {})
                  .get("neural_net", {})
        )

    raw_layers = params.get("hidden_layer_sizes", [64, 32])
    hidden_layer_sizes = tuple(int(x) for x in raw_layers)

    activation          = str(params.get("activation",          "relu"))
    alpha               = float(params.get("alpha",              0.001))
    max_iter            = int(params.get("max_iter",             500))
    early_stopping      = bool(params.get("early_stopping",      True))
    validation_fraction = float(params.get("validation_fraction", 0.1))
    n_iter_no_change    = int(params.get("n_iter_no_change",     10))

    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            alpha=alpha,
            max_iter=max_iter,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            random_state=random_seed,
        )),
    ])
