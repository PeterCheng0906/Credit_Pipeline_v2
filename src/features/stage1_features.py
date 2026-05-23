"""Stage 1 feature engineering: Credit Approval Prediction.

Constructs the leakage-safe feature matrix and target for Stage 1 (ACCEPT).

Leakage contract:
    FORBIDDEN_COLUMNS must NEVER appear in the Stage 1 feature matrix X.
    Enforced at runtime: build_stage1_features() raises ValueError if any
    forbidden column ends up in X.

    EARN, BAL, BK, DEL12, LIMIT are post-account variables — they are only
    observable after a credit decision has already been made. Including them
    to predict ACCEPT would be data leakage.

Feature set:
    Raw applicant features (10):
        AGE, INC, ED, MOB, OATL, UTL, AL, OWN, DEL, NSF
    Engineered features (7):
        log_INC, no_credit_history, high_utl, has_delinquency, has_nsf,
        DEL_bin, AGE_bin

Input:  Full raw dataset (all rows, all 16 columns).
Output: (X, y) where X is the feature matrix and y = ACCEPT.

Usage:
    from src.features.stage1_features import build_stage1_features

    X, y = build_stage1_features(df_raw)
"""
from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline

from src.features.base_features import apply_base_features

# ─── Constants ────────────────────────────────────────────────────────────────

# Runtime leakage guardrail — checked after X is built
FORBIDDEN_COLUMNS: frozenset[str] = frozenset({"EARN", "BAL", "BK", "DEL12", "LIMIT"})

TARGET_COL: str = "ACCEPT"

RAW_FEATURES: list[str] = [
    "AGE", "INC", "ED", "MOB", "OATL", "UTL", "AL", "OWN", "DEL", "NSF",
]

ENGINEERED_FEATURES: list[str] = [
    "log_INC", "no_credit_history", "high_utl",
    "has_delinquency", "has_nsf", "DEL_bin", "AGE_bin",
]

ALL_FEATURES: list[str] = RAW_FEATURES + ENGINEERED_FEATURES


# ─── Public API ───────────────────────────────────────────────────────────────


def build_stage1_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build the Stage 1 feature matrix and target from the raw dataset.

    Applies base cleaning and feature engineering, then selects permitted
    columns and asserts no leakage column appears in X.

    Args:
        df: Full raw DataFrame from loader.load_raw_data().
            All rows are used (no population filter for Stage 1).

    Returns:
        Tuple of (X, y):
            X — DataFrame with ALL_FEATURES columns, shape (n, 17).
            y — Series of ACCEPT labels (0 or 1), name="ACCEPT".

    Raises:
        ValueError: If TARGET_COL ("ACCEPT") is missing from df.
        ValueError: If any FORBIDDEN_COLUMN is detected in the built X.
        ValueError: If any required feature column is absent after engineering.
    """
    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COL}' is missing from the input DataFrame. "
            "Stage 1 requires ACCEPT as the target."
        )

    df_feat = apply_base_features(df)
    y = df_feat[TARGET_COL].copy()
    y.name = TARGET_COL

    missing_features = [c for c in ALL_FEATURES if c not in df_feat.columns]
    if missing_features:
        raise ValueError(
            f"Stage 1 feature engineering produced missing columns: {missing_features}"
        )

    X = df_feat[ALL_FEATURES].copy()

    leaked = FORBIDDEN_COLUMNS & set(X.columns)
    if leaked:
        raise ValueError(
            f"Leakage detected: forbidden columns present in Stage 1 X: "
            f"{sorted(leaked)}. These are post-account variables."
        )

    return X, y


def get_stage1_feature_columns() -> list[str]:
    """Return the ordered list of Stage 1 feature column names."""
    return list(ALL_FEATURES)


def get_stage1_preprocessor() -> Pipeline:
    """Return an unfitted scikit-learn Pipeline for Stage 1 preprocessing.

    Applies StandardScaler to all 17 Stage 1 feature columns.  All features
    are already numeric and NaN-free after base feature engineering, so no
    imputation step is needed here.

    The pipeline MUST be fit on training data ONLY:
        preprocessor.fit_transform(X_train)
        preprocessor.transform(X_val)
        preprocessor.transform(X_test)

    Note:
        This is a standalone preprocessor used when preprocessing needs to be
        applied separately from the estimator. When using model factory
        pipelines (src/models/stage1/*.py), the scaler is already included in
        each model's Pipeline and does not need to be applied separately.

    Returns:
        Unfitted sklearn Pipeline([StandardScaler]).
    """
    from sklearn.preprocessing import StandardScaler  # lazy import avoids top-level dep

    return Pipeline([
        ("scaler", StandardScaler()),
    ])
