"""Training-set resampler for class imbalance correction.

CRITICAL CONTRACT — READ BEFORE MODIFYING:
    Resampling must ONLY be applied to training data, AFTER the
    train/val/test split has been performed by splitter.py.

    Applying resampling before splitting allows duplicate rows to appear
    in both train and test sets. This inflates test-set performance metrics
    because the model effectively memorises training examples that are
    also present in the evaluation set.

    This module's public functions accept only (X_train, y_train).
    They have no access to validation or test data by design.

    This fixed the legacy notebook bug in cell 66 (CLA_Analysis.ipynb)
    where slice_sample(replace=TRUE) was called on the full dataset
    before createDataPartition.

Implementation:
    Uses pure numpy random oversampling by default — no external
    imbalanced-learn dependency required.  If imbalanced-learn is
    installed, SMOTE is available via strategy="smote".

Usage:
    from src.training.resampler import oversample_training_set

    # CORRECT — called AFTER splitting:
    train, val, test = split_dataframe(df, ...)
    X_train_res, y_train_res = oversample_training_set(X_train, y_train)

    # WRONG — never do this:
    df_resampled = oversample(df)            # before split → leakage!
    train, val, test = split(df_resampled)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def oversample_training_set(
    X_train: np.ndarray | pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    strategy: str = "auto",
    random_seed: int = 42,
) -> tuple[pd.DataFrame | np.ndarray, pd.Series | np.ndarray]:
    """Oversample minority classes in the training set using random oversampling.

    All classes are upsampled to match the size of the majority class by
    random sampling with replacement.  Validation and test sets are never
    touched.

    If ``strategy == "smote"`` and imbalanced-learn is installed, SMOTE is
    used instead.  When imbalanced-learn is absent the function silently
    falls back to random oversampling.

    Args:
        X_train:     Training feature matrix (post-split only).
        y_train:     Training labels corresponding to X_train rows.
        strategy:    "auto" (random oversampling) or "smote".
        random_seed: Seed for reproducible resampling.

    Returns:
        Tuple ``(X_resampled, y_resampled)`` with equal class frequencies.
        Return types mirror the input types:
            - DataFrame in  →  DataFrame out (column names preserved)
            - Series in     →  Series out (name preserved)
            - ndarray in    →  ndarray out
    """
    _is_df     = isinstance(X_train, pd.DataFrame)
    _is_series = isinstance(y_train, pd.Series)
    col_names  = X_train.columns.tolist() if _is_df else None
    y_name     = y_train.name             if _is_series else None

    X = np.asarray(X_train)
    y = np.asarray(y_train)

    # ── SMOTE (optional, requires imbalanced-learn) ───────────────────────────
    if strategy == "smote":
        try:
            from imblearn.over_sampling import SMOTE  # noqa: F401
            sm = SMOTE(random_state=random_seed)
            X_res, y_res = sm.fit_resample(X, y)
            logger.info(
                "SMOTE resampling complete. "
                "Training set size: %d → %d", len(y), len(y_res)
            )
            return _wrap_output(X_res, y_res, _is_df, _is_series, col_names, y_name)
        except ImportError:
            logger.warning(
                "imbalanced-learn not installed — falling back to "
                "random oversampling (strategy='auto')."
            )

    # ── Random oversampling (no external dependencies) ────────────────────────
    rng = np.random.default_rng(random_seed)
    classes, counts = np.unique(y, return_counts=True)
    max_count = int(counts.max())

    class_dist_before = dict(zip(classes, counts))
    logger.info("Class distribution before resampling: %s", class_dist_before)

    X_parts = [X]
    y_parts = [y]

    for cls, cnt in zip(classes, counts):
        n_extra = max_count - int(cnt)
        if n_extra == 0:
            continue
        idx = np.where(y == cls)[0]
        chosen = rng.choice(idx, size=n_extra, replace=True)
        X_parts.append(X[chosen])
        y_parts.append(y[chosen])

    X_res = np.vstack(X_parts)
    y_res = np.concatenate(y_parts)

    # Shuffle to avoid any ordering artefacts
    perm = rng.permutation(len(y_res))
    X_res = X_res[perm]
    y_res = y_res[perm]

    class_dist_after = {cls: int((y_res == cls).sum()) for cls in classes}
    logger.info(
        "Class distribution after resampling:  %s  (%d total)",
        class_dist_after, len(y_res),
    )

    return _wrap_output(X_res, y_res, _is_df, _is_series, col_names, y_name)


# ─── Internal helpers ─────────────────────────────────────────────────────────


def _wrap_output(
    X_res: np.ndarray,
    y_res: np.ndarray,
    is_df: bool,
    is_series: bool,
    col_names: list[str] | None,
    y_name: str | None,
) -> tuple:
    """Restore DataFrame / Series types when the inputs were pandas objects."""
    X_out = pd.DataFrame(X_res, columns=col_names) if is_df else X_res
    y_out = pd.Series(y_res, name=y_name)          if is_series else y_res
    return X_out, y_out
