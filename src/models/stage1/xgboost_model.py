"""Stage 1 model factory: XGBoost Classifier (optional).

This module is ONLY imported when xgboost is installed. The caller
(run_stage1.py) wraps the import in try/except ImportError and skips
XGBoost gracefully when the package is unavailable.

Usage:
    try:
        from src.models.stage1.xgboost_model import build_pipeline
        candidates["xgboost"] = build_pipeline(random_seed=seed)
    except ImportError:
        logger.info("XGBoost not installed — skipping.")
"""
from __future__ import annotations

from typing import Any

# This import intentionally raises ImportError if xgboost is not installed,
# allowing the caller to handle the missing dependency gracefully.
import xgboost as xgb  # noqa: F401 # pylint: disable=import-error

from sklearn.pipeline import Pipeline


def build_pipeline(  # pylint: disable=unused-argument
    random_seed: int = 42,
    config: dict[str, Any] | None = None,
) -> Pipeline:
    """Build an XGBoost pipeline for Stage 1 approval prediction.

    Args:
        random_seed: Integer seed for reproducibility.
        config:      Optional config dict from load_config().

    Returns:
        Unfitted sklearn Pipeline(xgb_classifier).
    """
    return Pipeline([
        ("classifier", xgb.XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=random_seed,
            n_jobs=-1,
        )),
    ])
