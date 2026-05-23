"""Stage 2 feature engineering: Credit Limit Tier Prediction.

Constructs the leakage-safe feature matrix and target for Stage 2 (LIMIT).

Input population:
    Approved applicants only: ACCEPT == 1 and LIMIT is not null.
    This filtering is applied inside build_stage2_features().

Leakage contract:
    At limit-assignment time the bank holds only application information
    visible before the credit decision. Post-account variables do not yet
    exist. FORBIDDEN_COLUMNS are enforced at runtime.

    Additionally ACCEPT is excluded — it's the filter condition, not a
    predictor.

Feature set:
    Identical to Stage 1 — same raw and engineered applicant features.
    Stage 2 uses no additional columns beyond what Stage 1 uses.

Resampling note:
    LIMIT classes are imbalanced. Resampling is handled by
    src/training/resampler.py on training data ONLY, AFTER the
    train/val/test split. This module is NOT responsible for resampling.

Usage:
    from src.features.stage2_features import build_stage2_features

    X, y = build_stage2_features(df_raw)
"""
from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline

from src.features.base_features import apply_base_features

# ─── Constants ────────────────────────────────────────────────────────────────

FORBIDDEN_COLUMNS: frozenset[str] = frozenset({"EARN", "BAL", "BK", "DEL12", "ACCEPT"})

TARGET_COL: str = "LIMIT"

RAW_FEATURES: list[str] = [
    "AGE", "INC", "ED", "MOB", "OATL", "UTL", "AL", "OWN", "DEL", "NSF",
]

ENGINEERED_FEATURES: list[str] = [
    "log_INC", "no_credit_history", "high_utl",
    "has_delinquency", "has_nsf", "DEL_bin", "AGE_bin",
]

ALL_FEATURES: list[str] = RAW_FEATURES + ENGINEERED_FEATURES

LIMIT_CLASS_MAP: dict[int, str] = {1000: "L1000", 5000: "L5000", 10000: "L10000"}
VALID_LIMIT_VALUES: frozenset[float] = frozenset({1000.0, 5000.0, 10000.0})


# ─── Public API ───────────────────────────────────────────────────────────────


def build_stage2_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build the Stage 2 feature matrix and target from the raw dataset.

    Filters to approved applicants, applies base cleaning and feature
    engineering, then selects permitted columns with a leakage assertion.

    Args:
        df: Full raw DataFrame from loader.load_raw_data().
            Filtered internally to rows where ACCEPT == 1 and LIMIT is not null.

    Returns:
        Tuple of (X, y):
            X — DataFrame with ALL_FEATURES columns.
            y — Series of LIMIT values (1000 / 5000 / 10000), name="LIMIT".

    Raises:
        ValueError: If no approved applicants with non-null LIMIT are found.
        ValueError: If any FORBIDDEN_COLUMN is detected in the built X.
        ValueError: If any required feature column is absent after engineering.
    """
    approved = df[(df["ACCEPT"] == 1) & df["LIMIT"].notna()].copy()
    if len(approved) == 0:
        raise ValueError(
            "No approved applicants with non-null LIMIT found in the input DataFrame. "
            "Stage 2 requires at least one row where ACCEPT == 1 and LIMIT is not null."
        )

    df_feat = apply_base_features(approved)
    y = df_feat[TARGET_COL].copy()
    y.name = TARGET_COL

    missing_features = [c for c in ALL_FEATURES if c not in df_feat.columns]
    if missing_features:
        raise ValueError(
            f"Stage 2 feature engineering produced missing columns: {missing_features}"
        )

    X = df_feat[ALL_FEATURES].copy()

    leaked = FORBIDDEN_COLUMNS & set(X.columns)
    if leaked:
        raise ValueError(
            f"Leakage detected: forbidden columns present in Stage 2 X: "
            f"{sorted(leaked)}. These are post-account or filter variables."
        )

    return X, y


def get_stage2_feature_columns() -> list[str]:
    """Return the ordered list of Stage 2 feature column names."""
    return list(ALL_FEATURES)


def encode_limit_target(series: pd.Series) -> pd.Series:
    """Encode raw LIMIT numeric values to string class labels.

    Mapping: 1000 → "L1000", 5000 → "L5000", 10000 → "L10000"

    Args:
        series: Series of LIMIT values (1000 / 5000 / 10000 as int or float).

    Returns:
        Series of string labels with the same index.

    Raises:
        ValueError: If any value is not in {1000, 5000, 10000}.
    """
    invalid_mask = ~series.isin(LIMIT_CLASS_MAP.keys())
    if invalid_mask.any():
        bad = series[invalid_mask].unique().tolist()
        raise ValueError(
            f"Invalid LIMIT values: {bad}. Expected values in {{1000, 5000, 10000}}."
        )
    return series.map(LIMIT_CLASS_MAP)


def get_stage2_preprocessor() -> Pipeline:
    """Return an unfitted scikit-learn Pipeline for Stage 2 preprocessing.

    Applies StandardScaler to all 17 Stage 2 feature columns.  All features
    are already numeric and NaN-free after base feature engineering.

    The pipeline MUST be fit on training data ONLY:
        preprocessor.fit_transform(X_train)
        preprocessor.transform(X_val)
        preprocessor.transform(X_test)

    Note:
        Each Stage 2 model factory pipeline (src/models/stage2/*.py) already
        includes a StandardScaler step.  This standalone preprocessor is
        provided for callers that need preprocessing applied separately.

    Returns:
        Unfitted sklearn Pipeline([StandardScaler]).
    """
    from sklearn.preprocessing import StandardScaler  # lazy import

    return Pipeline([
        ("scaler", StandardScaler()),
    ])
