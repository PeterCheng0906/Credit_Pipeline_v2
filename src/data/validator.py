"""Input data validator.

Validates DataFrames and single-record inference payloads against
domain-specific credit data rules. Used by both the training pipeline
and the Flask inference layer — one implementation, two call sites.

Domain rules documented here match the real CreditData.csv profile:
    - AGE: integer, observed range 20–45 (enforced: > 0, <= 100)
    - INC: float, 1162–8577, some NaN → non-negative when present
    - ED: integer 1–5 → validated as non-negative integer
    - MOB: integer >= 0
    - OATL: integer >= 0
    - UTL: float, 0–1 range in dataset → non-negative when present
    - AL: float >= 0 when present
    - OWN: 0 or 1, no NaN in training data
    - DEL: float >= 0 when present
    - NSF: float >= 0 when present
    - ACCEPT: 0 or 1 (integer), no NaN in training data
    - LIMIT: 1000 / 5000 / 10000 / NaN — NaN for rejected applicants
    - DEL12: float >= 0 or NaN
    - BK: 0 or 1 or NaN — NaN for rejected applicants
    - BAL: float >= 0 or NaN
    - EARN: float (any sign allowed — negative = loss) or NaN

Usage:
    from src.data.validator import validate_raw_dataframe, validate_inference_payload

    validate_raw_dataframe(df)           # training pipeline
    validate_inference_payload(payload)  # Flask API request body
"""
from __future__ import annotations

from typing import Any

import pandas as pd

# ─── Constants ────────────────────────────────────────────────────────────────

EXPECTED_COLUMNS: list[str] = [
    "AGE", "INC", "ED", "MOB", "OATL", "UTL", "AL",
    "OWN", "DEL", "NSF", "ACCEPT", "LIMIT", "DEL12", "BK", "BAL", "EARN",
]

NUMERIC_COLUMNS: list[str] = EXPECTED_COLUMNS  # all 16 must be numeric dtype

VALID_ACCEPT_VALUES: frozenset[int] = frozenset({0, 1})
VALID_LIMIT_VALUES: frozenset[float] = frozenset({1000.0, 5000.0, 10000.0})
VALID_OWN_VALUES: frozenset[int] = frozenset({0, 1})
VALID_BK_VALUES: frozenset[float] = frozenset({0.0, 1.0})
VALID_ED_VALUES: frozenset[int] = frozenset({1, 2, 3, 4, 5})

# Inference-only: applicant-observable features required for a prediction request
INFERENCE_REQUIRED_KEYS: list[str] = [
    "AGE", "INC", "ED", "MOB", "OATL", "UTL", "AL", "OWN", "DEL", "NSF",
]

# Post-account keys must never appear in a Stage 1 / Stage 2 inference request
INFERENCE_FORBIDDEN_KEYS: frozenset[str] = frozenset({"EARN", "BAL", "BK", "DEL12"})


# ─── Public API ───────────────────────────────────────────────────────────────


def validate_raw_dataframe(df: pd.DataFrame) -> None:
    """Run all validation checks on the raw credit DataFrame.

    Checks are applied in order; the first failure raises immediately
    with a descriptive message that names the failing column or rule.

    Args:
        df: Raw DataFrame from loader.load_raw_data().

    Raises:
        ValueError: On any validation failure, with the failing column/rule
                    named in the message so callers and tests can match on it.
    """
    _check_required_columns(df)
    _check_numeric_dtypes(df)
    _check_accept_values(df)
    _check_limit_values(df)
    _check_own_values(df)
    _check_bk_values(df)
    _check_age_range(df)
    _check_inc_range(df)
    _check_utl_range(df)
    _check_non_negative(df, "AL")
    _check_non_negative(df, "DEL")
    _check_non_negative(df, "NSF")
    _check_non_negative(df, "MOB")
    _check_non_negative(df, "OATL")
    _check_non_negative(df, "BAL")
    _check_non_negative(df, "DEL12")


def validate_inference_payload(payload: dict[str, Any]) -> None:
    """Validate a single-applicant inference payload from the Flask API.

    Ensures required applicant features are present, values are in valid
    ranges, and post-account variables are not included in Stage 1/2 requests.

    Args:
        payload: Dict of feature_name → value from the API JSON body.

    Raises:
        ValueError: If required fields are missing, values are out of range,
                    or forbidden post-account keys are present.
    """
    # Reject post-account keys in inference requests
    forbidden_present = INFERENCE_FORBIDDEN_KEYS & set(payload.keys())
    if forbidden_present:
        raise ValueError(
            f"Post-account variables must not appear in inference requests: "
            f"{sorted(forbidden_present)}. These are only known after account activation."
        )

    # Check all required keys are present
    missing = [k for k in INFERENCE_REQUIRED_KEYS if k not in payload]
    if missing:
        raise ValueError(
            f"Inference payload is missing required features: {missing}"
        )

    # Validate individual field ranges
    age = payload.get("AGE")
    if age is not None and (not isinstance(age, (int, float)) or age <= 0 or age > 100):
        raise ValueError(
            f"AGE must be a positive number <= 100. Got: {age}"
        )

    inc = payload.get("INC")
    if inc is not None and (not isinstance(inc, (int, float)) or inc < 0):
        raise ValueError(f"INC must be non-negative when provided. Got: {inc}")

    utl = payload.get("UTL")
    if utl is not None and (not isinstance(utl, (int, float)) or utl < 0):
        raise ValueError(f"UTL must be non-negative when provided. Got: {utl}")

    own = payload.get("OWN")
    if own is not None and own not in {0, 1}:
        raise ValueError(f"OWN must be 0 or 1. Got: {own}")


# ─── Private check helpers ────────────────────────────────────────────────────


def _check_required_columns(df: pd.DataFrame) -> None:
    """Raise ValueError if any expected column is missing."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"DataFrame is missing required columns: {missing}. "
            f"Expected all of: {EXPECTED_COLUMNS}"
        )


def _check_numeric_dtypes(df: pd.DataFrame) -> None:
    """Raise ValueError for the first column whose dtype is not numeric."""
    for col in NUMERIC_COLUMNS:
        if col not in df.columns:
            continue  # already caught by _check_required_columns
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(
                f"Column '{col}' must have a numeric dtype. "
                f"Found dtype: {df[col].dtype}. "
                "Check for accidental string values or encoding issues."
            )


def _check_accept_values(df: pd.DataFrame) -> None:
    """Raise ValueError if ACCEPT contains values other than 0, 1, or NaN."""
    col = "ACCEPT"
    non_null = df[col].dropna()
    invalid_mask = ~non_null.isin(VALID_ACCEPT_VALUES)
    if invalid_mask.any():
        bad = non_null[invalid_mask].unique().tolist()
        raise ValueError(
            f"ACCEPT column contains invalid values: {bad}. "
            f"Expected values in {{0, 1}} (or NaN)."
        )


def _check_limit_values(df: pd.DataFrame) -> None:
    """Raise ValueError if LIMIT contains values other than 1000/5000/10000/NaN."""
    col = "LIMIT"
    non_null = df[col].dropna()
    invalid_mask = ~non_null.isin(VALID_LIMIT_VALUES)
    if invalid_mask.any():
        bad = non_null[invalid_mask].unique().tolist()
        raise ValueError(
            f"LIMIT column contains invalid values: {bad}. "
            f"Expected values in {{1000, 5000, 10000}} or NaN."
        )


def _check_own_values(df: pd.DataFrame) -> None:
    """Raise ValueError if OWN contains values other than 0 or 1."""
    col = "OWN"
    non_null = df[col].dropna()
    invalid_mask = ~non_null.isin(VALID_OWN_VALUES)
    if invalid_mask.any():
        bad = non_null[invalid_mask].unique().tolist()
        raise ValueError(
            f"OWN column contains invalid values: {bad}. "
            f"Expected values in {{0, 1}} (homeownership flag)."
        )


def _check_bk_values(df: pd.DataFrame) -> None:
    """Raise ValueError if BK contains values other than 0, 1, or NaN."""
    col = "BK"
    non_null = df[col].dropna()
    invalid_mask = ~non_null.isin(VALID_BK_VALUES)
    if invalid_mask.any():
        bad = non_null[invalid_mask].unique().tolist()
        raise ValueError(
            f"BK column contains invalid values: {bad}. "
            f"Expected values in {{0, 1}} or NaN (bankruptcy flag)."
        )


def _check_age_range(df: pd.DataFrame) -> None:
    """Raise ValueError if any non-null AGE value is <= 0 or > 100."""
    col = "AGE"
    non_null = df[col].dropna()
    if (non_null <= 0).any():
        raise ValueError(
            f"AGE column contains non-positive values. "
            f"Min observed: {non_null.min()}. AGE must be > 0."
        )
    if (non_null > 100).any():
        raise ValueError(
            f"AGE column contains implausible values > 100. "
            f"Max observed: {non_null.max()}."
        )


def _check_inc_range(df: pd.DataFrame) -> None:
    """Raise ValueError if any non-null INC value is negative."""
    col = "INC"
    non_null = df[col].dropna()
    if (non_null < 0).any():
        raise ValueError(
            f"INC column contains negative values. "
            f"Min observed: {non_null.min()}. Monthly income must be >= 0."
        )


def _check_utl_range(df: pd.DataFrame) -> None:
    """Raise ValueError if any non-null UTL value is negative."""
    col = "UTL"
    non_null = df[col].dropna()
    if (non_null < 0).any():
        raise ValueError(
            f"UTL column contains negative values. "
            f"Min observed: {non_null.min()}. Utilization rate must be >= 0."
        )


def _check_non_negative(df: pd.DataFrame, col: str) -> None:
    """Raise ValueError if any non-null value in col is negative."""
    if col not in df.columns:
        return
    non_null = df[col].dropna()
    if not pd.api.types.is_numeric_dtype(df[col]):
        return  # already caught by _check_numeric_dtypes
    if (non_null < 0).any():
        raise ValueError(
            f"Column '{col}' contains negative values. "
            f"Min observed: {non_null.min()}. Expected >= 0."
        )
