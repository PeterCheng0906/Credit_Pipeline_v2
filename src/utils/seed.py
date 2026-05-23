"""Random seed management.

Ensures deterministic, reproducible behavior across all pipeline components.
Must be called before any data splitting, model training, or resampling.

The seed value is sourced exclusively from config.yaml (key: random_seed).
It is never hardcoded in model or training files.

Usage:
    from src.utils.seed import set_seed
    from src.utils.config_loader import load_config

    config = load_config()
    set_seed(config["random_seed"])
"""
from __future__ import annotations

import random


def set_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy, and scikit-learn compatibility.

    Covers:
        - Python's built-in random module
        - NumPy (if installed)

    scikit-learn estimators receive the seed via their random_state parameter,
    which is passed through the config dict — not set here globally.

    Args:
        seed: Integer random seed. Must match config["random_seed"].
    """
    random.seed(seed)

    try:
        import numpy as np  # noqa: PLC0415
        np.random.seed(seed)
    except ImportError:
        pass
