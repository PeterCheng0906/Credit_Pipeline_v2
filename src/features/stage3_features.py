"""Stage 3 feature engineering: Profitability / Earnings Prediction.

Constructs the feature set for Stage 3 regression.

Input population:
    Accepted applicants with non-null EARN: ACCEPT == 1 and EARN.notna().
    Filtering is applied inside build_stage3_features().

Permitted features (Stage 3 only):
    All Stage 1/2 applicant features PLUS post-account variables:
        LIMIT  → credit tier assigned (observable after activation)
        DEL12  → 12-month delinquency count (account history)
        BAL    → current outstanding balance
        BK     → bankruptcy flag

    Post-account variables are safe here because Stage 3 models are for
    retrospective profitability analysis — the account already exists.

Design note on PROFIT target:
    PROFIT = EARN - BAL * BK

    This computes net income: earnings minus the full outstanding balance
    for accounts that went bankrupt (BK == 1), otherwise just EARN.

    PROFIT is a RETROSPECTIVE analysis quantity only. The deployed prediction
    model targets EARN because BAL and BK are not available for new accounts
    at underwriting time.

    NaN in BAL or BK is treated as 0 (no balance / not bankrupt) when
    computing PROFIT.

Usage:
    from src.features.stage3_features import build_stage3_features

    X, y = build_stage3_features(df_raw, target="EARN")
    X, y = build_stage3_features(df_raw, target="PROFIT")
"""
from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline

from src.features.base_features import apply_base_features

# ─── Constants ────────────────────────────────────────────────────────────────

POST_ACCOUNT_FEATURES: list[str] = ["LIMIT", "DEL12", "BK", "BAL"]

RAW_APPLICANT_FEATURES: list[str] = [
    "AGE", "INC", "ED", "MOB", "OATL", "UTL", "AL", "OWN", "DEL", "NSF",
]

ENGINEERED_FEATURES: list[str] = [
    "log_INC", "no_credit_history", "high_utl",
    "has_delinquency", "has_nsf", "DEL_bin", "AGE_bin",
]

ALL_FEATURES: list[str] = RAW_APPLICANT_FEATURES + ENGINEERED_FEATURES + POST_ACCOUNT_FEATURES

TARGET_COL: str = "EARN"
VALID_TARGETS: frozenset[str] = frozenset({"EARN", "PROFIT"})

# Post-account imputation defaults (NaN means "no event on record")
_POST_ACCOUNT_FILL: dict[str, float] = {"DEL12": 0.0, "BK": 0.0, "BAL": 0.0}


# ─── Public API ───────────────────────────────────────────────────────────────


def build_stage3_features(
    df: pd.DataFrame,
    target: str = "EARN",
) -> tuple[pd.DataFrame, pd.Series]:
    """Build the Stage 3 feature matrix and target from the raw dataset.

    Filters to accepted applicants with known EARN, applies base and
    post-account feature engineering, then selects permitted columns.

    Stage 3 X intentionally includes post-account variables (LIMIT, DEL12,
    BK, BAL) because this stage models retrospective profitability on existing
    accounts — these variables are observable at analysis time.

    Args:
        df:     Full raw DataFrame from loader.load_raw_data().
                Filtered internally to ACCEPT == 1 and EARN.notna().
        target: "EARN" (default) or "PROFIT" (EARN - BAL * BK).

    Returns:
        Tuple of (X, y):
            X — DataFrame with ALL_FEATURES columns (excludes EARN, ACCEPT,
                and PROFIT even when target=="PROFIT").
            y — Series of the chosen target values.

    Raises:
        ValueError: If target is not in {"EARN", "PROFIT"}.
        ValueError: If no accepted applicants with non-null EARN are found.
        ValueError: If required columns for the chosen target are missing.
    """
    if target not in VALID_TARGETS:
        raise ValueError(
            f"target must be one of {sorted(VALID_TARGETS)}. Got: {target!r}"
        )

    accepted = df[(df["ACCEPT"] == 1) & df["EARN"].notna()].copy()
    if len(accepted) == 0:
        raise ValueError(
            "No accepted applicants with non-null EARN found in the input DataFrame. "
            "Stage 3 requires ACCEPT == 1 and EARN is not null."
        )

    # Impute post-account features before engineering
    for col, fill_val in _POST_ACCOUNT_FILL.items():
        if col in accepted.columns:
            accepted[col] = accepted[col].fillna(fill_val)

    df_feat = apply_base_features(accepted)

    # Engineer PROFIT target if requested
    if target == "PROFIT":
        df_feat = engineer_profit_targets(df_feat)
        y = df_feat["PROFIT"].copy()
        y.name = "PROFIT"
    else:
        y = df_feat[TARGET_COL].copy()
        y.name = TARGET_COL

    missing_features = [c for c in ALL_FEATURES if c not in df_feat.columns]
    if missing_features:
        raise ValueError(
            f"Stage 3 feature engineering produced missing columns: {missing_features}"
        )

    X = df_feat[ALL_FEATURES].copy()

    # Sanity assertions: EARN and ACCEPT must never appear in X
    assert "EARN" not in X.columns, "EARN must not appear in Stage 3 X"
    assert "ACCEPT" not in X.columns, "ACCEPT must not appear in Stage 3 X"
    if target == "PROFIT":
        assert "PROFIT" not in X.columns, "PROFIT target must not appear in Stage 3 X"

    return X, y


def get_stage3_feature_columns() -> list[str]:
    """Return the ordered list of Stage 3 feature column names."""
    return list(ALL_FEATURES)


def engineer_profit_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add the PROFIT analysis column to the DataFrame.

    PROFIT = EARN - BAL * BK

    Net income calculation: subtract the full outstanding balance for
    accounts that went bankrupt (BK == 1), otherwise keep EARN as-is.
    NaN in BAL or BK is treated as 0 (no balance / not bankrupt).

    This is a RETROSPECTIVE analysis quantity — used in portfolio reporting
    only. The production model predicts EARN directly.

    Args:
        df: Post-acceptance DataFrame with EARN, BAL, BK columns present.

    Returns:
        New DataFrame with a "PROFIT" column appended.

    Raises:
        ValueError: If EARN, BAL, or BK columns are missing.
    """
    for col in ("EARN", "BAL", "BK"):
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' is required for PROFIT target engineering "
                f"but is missing from the DataFrame."
            )
    out = df.copy()
    bal = pd.to_numeric(out["BAL"], errors="coerce").fillna(0.0)
    bk = pd.to_numeric(out["BK"], errors="coerce").fillna(0.0)
    out["PROFIT"] = out["EARN"] - bal * bk
    return out


def get_stage3_preprocessor() -> Pipeline:
    """Return an unfitted scikit-learn Pipeline for Stage 3 preprocessing.

    Applies StandardScaler to all 21 Stage 3 feature columns.  All features
    are already numeric and NaN-free after base feature engineering and
    post-account imputation (DEL12/BK/BAL → 0).

    The pipeline MUST be fit on training data ONLY:
        preprocessor.fit_transform(X_train)
        preprocessor.transform(X_val)
        preprocessor.transform(X_test)

    Note:
        Each Stage 3 model factory pipeline (src/models/stage3/*.py) already
        includes a StandardScaler step where relevant.  This standalone
        preprocessor is provided for callers that need preprocessing applied
        separately from the model.

    Returns:
        Unfitted sklearn Pipeline([StandardScaler]).
    """
    from sklearn.preprocessing import StandardScaler  # lazy import

    return Pipeline([
        ("scaler", StandardScaler()),
    ])
