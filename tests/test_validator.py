"""Tests for src.data.validator — validate_raw_dataframe() and validate_inference_payload()."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.validator import (
    EXPECTED_COLUMNS,
    INFERENCE_FORBIDDEN_KEYS,
    INFERENCE_REQUIRED_KEYS,
    validate_inference_payload,
    validate_raw_dataframe,
)


# ─── Helpers ──────────────────────────────────────────────────────────────────

SAMPLE_CSV = Path(__file__).parent / "test_data" / "sample_credit.csv"


def _load_sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_CSV)


def _tamper(df: pd.DataFrame, col: str, value, idx: int = 0) -> pd.DataFrame:
    """Return a copy of df with df[col][idx] set to value."""
    out = df.copy()
    out.loc[idx, col] = value
    return out


# ─── validate_raw_dataframe — happy path ──────────────────────────────────────


class TestValidateRawDataframeHappyPath:
    def test_sample_fixture_passes(self) -> None:
        df = _load_sample()
        validate_raw_dataframe(df)  # must not raise

    def test_accepts_production_data(self) -> None:
        from src.data.loader import load_raw_data
        df = load_raw_data()
        validate_raw_dataframe(df)  # production CSV must also pass


# ─── validate_raw_dataframe — missing/extra columns ───────────────────────────


class TestRequiredColumns:
    def test_missing_one_column_raises(self) -> None:
        df = _load_sample().drop(columns=["EARN"])
        with pytest.raises(ValueError, match="missing required columns"):
            validate_raw_dataframe(df)

    def test_missing_multiple_columns_raises(self) -> None:
        df = _load_sample().drop(columns=["AGE", "INC", "ACCEPT"])
        with pytest.raises(ValueError, match="missing required columns"):
            validate_raw_dataframe(df)

    def test_extra_columns_are_allowed(self) -> None:
        df = _load_sample()
        df["EXTRA"] = 0
        validate_raw_dataframe(df)  # extra columns must not cause failure


# ─── validate_raw_dataframe — numeric dtypes ──────────────────────────────────


class TestNumericDtypes:
    def test_string_age_raises(self) -> None:
        df = _load_sample().copy()
        df["AGE"] = df["AGE"].astype(str)
        with pytest.raises(ValueError, match="AGE"):
            validate_raw_dataframe(df)


# ─── validate_raw_dataframe — ACCEPT ──────────────────────────────────────────


class TestAcceptValues:
    def test_invalid_accept_value_raises(self) -> None:
        df = _tamper(_load_sample(), "ACCEPT", 2)
        with pytest.raises(ValueError, match="ACCEPT"):
            validate_raw_dataframe(df)

    def test_nan_accept_is_allowed(self) -> None:
        df = _tamper(_load_sample(), "ACCEPT", float("nan"))
        validate_raw_dataframe(df)  # NaN is valid


# ─── validate_raw_dataframe — LIMIT ───────────────────────────────────────────


class TestLimitValues:
    def test_invalid_limit_raises(self) -> None:
        accepted_idx = _load_sample().query("ACCEPT == 1").index[0]
        df = _tamper(_load_sample(), "LIMIT", 2500.0, idx=accepted_idx)
        with pytest.raises(ValueError, match="LIMIT"):
            validate_raw_dataframe(df)

    def test_nan_limit_allowed_for_rejected(self) -> None:
        df = _load_sample()
        # All rejected rows should already have NaN LIMIT in fixture
        validate_raw_dataframe(df)  # must not raise


# ─── validate_raw_dataframe — OWN ─────────────────────────────────────────────


class TestOwnValues:
    def test_invalid_own_raises(self) -> None:
        df = _tamper(_load_sample(), "OWN", 2)
        with pytest.raises(ValueError, match="OWN"):
            validate_raw_dataframe(df)


# ─── validate_raw_dataframe — BK ──────────────────────────────────────────────


class TestBkValues:
    def test_invalid_bk_raises(self) -> None:
        df = _tamper(_load_sample(), "BK", 3.0)
        with pytest.raises(ValueError, match="BK"):
            validate_raw_dataframe(df)

    def test_nan_bk_allowed(self) -> None:
        df = _load_sample()
        validate_raw_dataframe(df)  # fixture has NaN BK for rejected rows


# ─── validate_raw_dataframe — AGE ─────────────────────────────────────────────


class TestAgeRange:
    def test_zero_age_raises(self) -> None:
        df = _tamper(_load_sample(), "AGE", 0)
        with pytest.raises(ValueError, match="AGE"):
            validate_raw_dataframe(df)

    def test_negative_age_raises(self) -> None:
        df = _tamper(_load_sample(), "AGE", -1)
        with pytest.raises(ValueError, match="AGE"):
            validate_raw_dataframe(df)

    def test_age_over_100_raises(self) -> None:
        df = _tamper(_load_sample(), "AGE", 101)
        with pytest.raises(ValueError, match="AGE"):
            validate_raw_dataframe(df)

    def test_age_100_is_valid(self) -> None:
        df = _tamper(_load_sample(), "AGE", 100)
        validate_raw_dataframe(df)


# ─── validate_raw_dataframe — INC ─────────────────────────────────────────────


class TestIncRange:
    def test_negative_inc_raises(self) -> None:
        df = _tamper(_load_sample(), "INC", -1.0)
        with pytest.raises(ValueError, match="INC"):
            validate_raw_dataframe(df)

    def test_zero_inc_allowed(self) -> None:
        df = _tamper(_load_sample(), "INC", 0.0)
        validate_raw_dataframe(df)


# ─── validate_raw_dataframe — UTL ─────────────────────────────────────────────


class TestUtlRange:
    def test_negative_utl_raises(self) -> None:
        df = _tamper(_load_sample(), "UTL", -0.01)
        with pytest.raises(ValueError, match="UTL"):
            validate_raw_dataframe(df)


# ─── validate_raw_dataframe — non-negative columns ────────────────────────────


class TestNonNegativeColumns:
    @pytest.mark.parametrize("col", ["AL", "DEL", "NSF", "MOB", "OATL", "BAL", "DEL12"])
    def test_negative_value_raises(self, col: str) -> None:
        df = _tamper(_load_sample(), col, -1.0)
        with pytest.raises(ValueError, match=col):
            validate_raw_dataframe(df)


# ─── validate_inference_payload — happy path ──────────────────────────────────


class TestValidateInferencePayloadHappyPath:
    def test_valid_payload_passes(self, valid_inference_payload: dict) -> None:
        validate_inference_payload(valid_inference_payload)  # must not raise

    def test_optional_fields_absent_is_fine(self) -> None:
        payload = {
            "AGE": 28, "INC": 3200.0, "ED": 2, "MOB": 12, "OATL": 1,
            "UTL": 0.15, "AL": 800.0, "OWN": 1, "DEL": 0.0, "NSF": 0.0,
        }
        validate_inference_payload(payload)


# ─── validate_inference_payload — forbidden keys ──────────────────────────────


class TestInferenceForbiddenKeys:
    @pytest.mark.parametrize("forbidden_key", list(INFERENCE_FORBIDDEN_KEYS))
    def test_post_account_key_raises(
        self, valid_inference_payload: dict, forbidden_key: str
    ) -> None:
        payload = {**valid_inference_payload, forbidden_key: 0.0}
        with pytest.raises(ValueError, match="Post-account"):
            validate_inference_payload(payload)


# ─── validate_inference_payload — missing required keys ───────────────────────


class TestInferenceMissingKeys:
    def test_missing_required_key_raises(self, valid_inference_payload: dict) -> None:
        payload = {k: v for k, v in valid_inference_payload.items() if k != "AGE"}
        with pytest.raises(ValueError, match="missing required"):
            validate_inference_payload(payload)

    def test_empty_payload_raises(self) -> None:
        with pytest.raises(ValueError, match="missing required"):
            validate_inference_payload({})


# ─── validate_inference_payload — field-level validation ──────────────────────


class TestInferenceFieldValidation:
    def test_invalid_age_zero_raises(self, valid_inference_payload: dict) -> None:
        payload = {**valid_inference_payload, "AGE": 0}
        with pytest.raises(ValueError, match="AGE"):
            validate_inference_payload(payload)

    def test_invalid_age_negative_raises(self, valid_inference_payload: dict) -> None:
        payload = {**valid_inference_payload, "AGE": -5}
        with pytest.raises(ValueError, match="AGE"):
            validate_inference_payload(payload)

    def test_invalid_age_over_100_raises(self, valid_inference_payload: dict) -> None:
        payload = {**valid_inference_payload, "AGE": 150}
        with pytest.raises(ValueError, match="AGE"):
            validate_inference_payload(payload)

    def test_negative_inc_raises(self, valid_inference_payload: dict) -> None:
        payload = {**valid_inference_payload, "INC": -100.0}
        with pytest.raises(ValueError, match="INC"):
            validate_inference_payload(payload)

    def test_negative_utl_raises(self, valid_inference_payload: dict) -> None:
        payload = {**valid_inference_payload, "UTL": -0.1}
        with pytest.raises(ValueError, match="UTL"):
            validate_inference_payload(payload)

    def test_invalid_own_raises(self, valid_inference_payload: dict) -> None:
        payload = {**valid_inference_payload, "OWN": 5}
        with pytest.raises(ValueError, match="OWN"):
            validate_inference_payload(payload)

    def test_own_zero_valid(self, valid_inference_payload: dict) -> None:
        payload = {**valid_inference_payload, "OWN": 0}
        validate_inference_payload(payload)

    def test_own_one_valid(self, valid_inference_payload: dict) -> None:
        payload = {**valid_inference_payload, "OWN": 1}
        validate_inference_payload(payload)
