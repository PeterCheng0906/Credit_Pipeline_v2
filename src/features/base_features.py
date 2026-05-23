"""Base feature engineering: imputation and derived features.

Transformations here are leakage-free and shared across all three stages.
Called internally by each stage's feature builder on the subset of data
appropriate for that stage.

Imputation rules (applied by clean_base_dataframe):
    INC   → median of observed values in the input data
    UTL   → 0.0  (missing = no utilization on record)
    AL    → 0.0  (missing = no average balance on record)
    DEL   → 0.0  (missing = no delinquencies on record)
    NSF   → 0.0  (missing = no NSF events on record)
    MOB   → 0.0  (missing = no months on books)
    OATL  → 0.0  (missing = no open accounts on record)

Engineered features (added by add_base_features):
    log_INC           → log1p(INC), reduces right-skew of income distribution
    no_credit_history → 1 if MOB == 0 and OATL == 0, else 0
    high_utl          → 1 if UTL > 0.3, else 0  (high credit utilization flag)
    has_delinquency   → 1 if DEL > 0, else 0
    has_nsf           → 1 if NSF > 0, else 0
    DEL_bin           → ordinal 0/1/2: no / some / high delinquency
    AGE_bin           → ordinal 0/1/2: under-25 / 25-35 / over-35

Neither EARN, BAL, BK, nor DEL12 appear anywhere in this module.

Usage:
    from src.features.base_features import clean_base_dataframe, add_base_features

    df_clean = clean_base_dataframe(df_raw)
    df_feat  = add_base_features(df_clean)
    # or in one call:
    df_feat  = apply_base_features(df_raw)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ─── Constants ────────────────────────────────────────────────────────────────

ZERO_FILL_COLS: list[str] = ["UTL", "AL", "DEL", "NSF", "MOB", "OATL"]

HIGH_UTL_THRESHOLD: float = 0.3

# DEL_bin: 0 = no delinquency (DEL == 0), 1 = some (0 < DEL ≤ 2), 2 = high (DEL > 2)
DEL_BIN_BREAKS: list[float] = [-np.inf, 0.0, 2.0, np.inf]
DEL_BIN_LABELS: list[str] = ["no_delinquency", "some_delinquency", "high_delinquency"]

# AGE_bin: 0 = under-25, 1 = 25-35, 2 = over-35
AGE_BIN_BREAKS: list[float] = [-np.inf, 24.0, 35.0, np.inf]
AGE_BIN_LABELS: list[str] = ["under_25", "25_35", "over_35"]

ENGINEERED_FEATURE_COLS: list[str] = [
    "log_INC",
    "no_credit_history",
    "high_utl",
    "has_delinquency",
    "has_nsf",
    "DEL_bin",
    "AGE_bin",
]


# ─── Public API ───────────────────────────────────────────────────────────────


def clean_base_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply missingness imputation to base feature columns.

    Does NOT mutate the input — returns a new DataFrame.

    INC is imputed with the median of observed values in the passed-in
    data. In the training pipeline this should be called on training data
    only, and the fitted median propagated to validation/test sets.

    Args:
        df: DataFrame containing at minimum the columns in ZERO_FILL_COLS
            plus INC.

    Returns:
        New DataFrame with missing values filled according to imputation rules.
    """
    out = df.copy()
    inc_median = out["INC"].median()
    out["INC"] = out["INC"].fillna(inc_median)
    for col in ZERO_FILL_COLS:
        if col in out.columns:
            out[col] = out[col].fillna(0.0)
    return out


def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Append engineered feature columns to an already-imputed DataFrame.

    Assumes imputation has already been applied (clean_base_dataframe).
    Does NOT mutate the input — returns a new DataFrame.

    Args:
        df: Imputed DataFrame (output of clean_base_dataframe()).

    Returns:
        DataFrame with ENGINEERED_FEATURE_COLS columns appended.
    """
    out = df.copy()

    out["log_INC"] = np.log1p(out["INC"])
    out["no_credit_history"] = ((out["MOB"] == 0) & (out["OATL"] == 0)).astype(int)
    out["high_utl"] = (out["UTL"] > HIGH_UTL_THRESHOLD).astype(int)
    out["has_delinquency"] = (out["DEL"] > 0).astype(int)
    out["has_nsf"] = (out["NSF"] > 0).astype(int)

    out["DEL_bin"] = (
        pd.cut(out["DEL"], bins=DEL_BIN_BREAKS, labels=False, right=True)
        .fillna(0)
        .astype(int)
    )
    out["AGE_bin"] = (
        pd.cut(out["AGE"], bins=AGE_BIN_BREAKS, labels=False, right=True)
        .fillna(0)
        .astype(int)
    )

    return out


def apply_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply imputation then engineered features in one call.

    Convenience wrapper: clean_base_dataframe → add_base_features.

    Args:
        df: Raw DataFrame from loader.load_raw_data().

    Returns:
        DataFrame with imputed columns and all engineered features appended.
    """
    return add_base_features(clean_base_dataframe(df))


# ─── Legacy aliases (preserve callable names from the Step 1 scaffold) ────────


def impute_base_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Alias for clean_base_dataframe — preserves the original scaffold name."""
    return clean_base_dataframe(df)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Alias for add_base_features — preserves the original scaffold name."""
    return add_base_features(df)
