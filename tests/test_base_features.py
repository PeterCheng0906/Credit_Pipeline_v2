"""Tests for src.features.base_features — clean_base_dataframe() and add_base_features()."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.base_features import (
    HIGH_UTL_THRESHOLD,
    add_base_features,
    apply_base_features,
    clean_base_dataframe,
)


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _minimal_df() -> pd.DataFrame:
    """Minimal DataFrame with explicit NaN patterns for targeted unit tests."""
    return pd.DataFrame({
        "AGE":    [22, 30, 40],
        "INC":    [2000.0, None, 5000.0],   # row 1 INC is NaN
        "ED":     [1, 2, 3],
        "MOB":    [0, 24, 60],              # row 0 has MOB=0
        "OATL":   [0, 3, 5],               # row 0 has OATL=0
        "UTL":    [0.15, 0.40, None],       # row 1 UTL > threshold; row 2 is NaN
        "AL":     [None, 2000.0, 4000.0],   # row 0 AL is NaN
        "OWN":    [0, 1, 1],
        "DEL":    [0.0, 1.5, 3.0],          # bin 0, 1, 2 respectively
        "NSF":    [0.0, None, 2.0],         # row 1 NSF is NaN
        "ACCEPT": [0, 1, 1],
        "LIMIT":  [None, 5000.0, 10000.0],
        "DEL12":  [None, 0.0, 1.0],
        "BK":     [None, 0.0, 0.0],
        "BAL":    [None, 1000.0, 3000.0],
        "EARN":   [None, 80.0, 300.0],
    })


# ─── clean_base_dataframe — imputation ────────────────────────────────────────


class TestCleanBaseDataframe:
    def test_inc_nan_filled_with_median(self) -> None:
        df = _minimal_df()
        result = clean_base_dataframe(df)
        # median of [2000.0, 5000.0] (ignoring NaN) = 3500.0
        assert result.loc[1, "INC"] == pytest.approx(3500.0)

    def test_inc_non_null_unchanged(self) -> None:
        df = _minimal_df()
        result = clean_base_dataframe(df)
        assert result.loc[0, "INC"] == pytest.approx(2000.0)
        assert result.loc[2, "INC"] == pytest.approx(5000.0)

    def test_utl_nan_filled_with_zero(self) -> None:
        df = _minimal_df()
        result = clean_base_dataframe(df)
        assert result.loc[2, "UTL"] == pytest.approx(0.0)

    def test_al_nan_filled_with_zero(self) -> None:
        df = _minimal_df()
        result = clean_base_dataframe(df)
        assert result.loc[0, "AL"] == pytest.approx(0.0)

    def test_del_nan_would_be_zero(self) -> None:
        df = _minimal_df()
        df.loc[0, "DEL"] = None
        result = clean_base_dataframe(df)
        assert result.loc[0, "DEL"] == pytest.approx(0.0)

    def test_nsf_nan_filled_with_zero(self) -> None:
        df = _minimal_df()
        result = clean_base_dataframe(df)
        assert result.loc[1, "NSF"] == pytest.approx(0.0)

    def test_mob_nan_filled_with_zero(self) -> None:
        df = _minimal_df()
        df.loc[0, "MOB"] = None
        result = clean_base_dataframe(df)
        assert result.loc[0, "MOB"] == pytest.approx(0.0)

    def test_oatl_nan_filled_with_zero(self) -> None:
        df = _minimal_df()
        df.loc[0, "OATL"] = None
        result = clean_base_dataframe(df)
        assert result.loc[0, "OATL"] == pytest.approx(0.0)

    def test_does_not_mutate_input(self) -> None:
        df = _minimal_df()
        original_inc_null = df["INC"].isna().sum()
        _ = clean_base_dataframe(df)
        assert df["INC"].isna().sum() == original_inc_null

    def test_no_nan_in_filled_columns_after_imputation(self) -> None:
        df = _minimal_df()
        result = clean_base_dataframe(df)
        for col in ["INC", "UTL", "AL", "NSF"]:
            assert result[col].isna().sum() == 0, f"{col} still has NaN after imputation"


# ─── add_base_features — engineered columns ───────────────────────────────────


class TestAddBaseFeatures:
    def test_log_inc_created(self) -> None:
        df = clean_base_dataframe(_minimal_df())
        result = add_base_features(df)
        assert "log_INC" in result.columns

    def test_log_inc_equals_log1p(self) -> None:
        df = clean_base_dataframe(_minimal_df())
        result = add_base_features(df)
        expected = np.log1p(df["INC"])
        np.testing.assert_allclose(result["log_INC"].values, expected.values)

    def test_log_inc_finite(self) -> None:
        df = clean_base_dataframe(_minimal_df())
        result = add_base_features(df)
        assert np.isfinite(result["log_INC"]).all()

    def test_no_credit_history_both_zero(self) -> None:
        # Row 0 has MOB=0 and OATL=0 → should be 1
        df = clean_base_dataframe(_minimal_df())
        result = add_base_features(df)
        assert result.loc[0, "no_credit_history"] == 1

    def test_no_credit_history_mob_nonzero(self) -> None:
        # Row 1 has MOB=24 → should be 0 even if OATL happened to be 0
        df = clean_base_dataframe(_minimal_df())
        result = add_base_features(df)
        assert result.loc[1, "no_credit_history"] == 0

    def test_high_utl_above_threshold(self) -> None:
        df = clean_base_dataframe(_minimal_df())
        result = add_base_features(df)
        # Row 1: UTL=0.40 > 0.30 → high_utl=1
        assert result.loc[1, "high_utl"] == 1

    def test_high_utl_below_threshold(self) -> None:
        df = clean_base_dataframe(_minimal_df())
        result = add_base_features(df)
        # Row 0: UTL=0.15 → high_utl=0
        assert result.loc[0, "high_utl"] == 0

    def test_high_utl_at_threshold_is_zero(self) -> None:
        df = _minimal_df()
        df.loc[0, "UTL"] = HIGH_UTL_THRESHOLD  # exactly 0.30 → not > threshold
        df = clean_base_dataframe(df)
        result = add_base_features(df)
        assert result.loc[0, "high_utl"] == 0

    def test_has_delinquency_positive_del(self) -> None:
        df = clean_base_dataframe(_minimal_df())
        result = add_base_features(df)
        assert result.loc[1, "has_delinquency"] == 1  # DEL=1.5
        assert result.loc[2, "has_delinquency"] == 1  # DEL=3.0

    def test_has_delinquency_zero_del(self) -> None:
        df = clean_base_dataframe(_minimal_df())
        result = add_base_features(df)
        assert result.loc[0, "has_delinquency"] == 0  # DEL=0.0

    def test_has_nsf_positive(self) -> None:
        df = clean_base_dataframe(_minimal_df())
        result = add_base_features(df)
        assert result.loc[2, "has_nsf"] == 1  # NSF=2.0 (after imputation NSF[1]=0)

    def test_del_bin_no_delinquency(self) -> None:
        df = clean_base_dataframe(_minimal_df())
        result = add_base_features(df)
        assert result.loc[0, "DEL_bin"] == 0  # DEL=0.0

    def test_del_bin_some_delinquency(self) -> None:
        df = clean_base_dataframe(_minimal_df())
        result = add_base_features(df)
        assert result.loc[1, "DEL_bin"] == 1  # DEL=1.5 → (0, 2]

    def test_del_bin_high_delinquency(self) -> None:
        df = clean_base_dataframe(_minimal_df())
        result = add_base_features(df)
        assert result.loc[2, "DEL_bin"] == 2  # DEL=3.0 → (2, inf)

    def test_age_bin_under_25(self) -> None:
        df = clean_base_dataframe(_minimal_df())
        result = add_base_features(df)
        assert result.loc[0, "AGE_bin"] == 0  # AGE=22 → under_25

    def test_age_bin_25_to_35(self) -> None:
        df = clean_base_dataframe(_minimal_df())
        result = add_base_features(df)
        assert result.loc[1, "AGE_bin"] == 1  # AGE=30 → 25_35

    def test_age_bin_over_35(self) -> None:
        df = clean_base_dataframe(_minimal_df())
        result = add_base_features(df)
        assert result.loc[2, "AGE_bin"] == 2  # AGE=40 → over_35

    def test_does_not_mutate_input(self) -> None:
        df = clean_base_dataframe(_minimal_df())
        before_cols = list(df.columns)
        _ = add_base_features(df)
        assert list(df.columns) == before_cols


# ─── apply_base_features — integration ───────────────────────────────────────


class TestApplyBaseFeatures:
    def test_applies_imputation_then_engineering(self, sample_df: pd.DataFrame) -> None:
        result = apply_base_features(sample_df)
        # After clean: no NaN in INC, UTL, AL, DEL, NSF
        for col in ["INC", "UTL", "AL", "DEL", "NSF"]:
            assert result[col].isna().sum() == 0, f"{col} still has NaN"
        # After engineer: all feature cols present
        for col in ["log_INC", "no_credit_history", "high_utl", "DEL_bin", "AGE_bin"]:
            assert col in result.columns

    def test_does_not_mutate_input(self, sample_df: pd.DataFrame) -> None:
        original_shape = sample_df.shape
        original_inc_nulls = sample_df["INC"].isna().sum()
        _ = apply_base_features(sample_df)
        assert sample_df.shape == original_shape
        assert sample_df["INC"].isna().sum() == original_inc_nulls

    def test_output_has_more_columns_than_input(self, sample_df: pd.DataFrame) -> None:
        result = apply_base_features(sample_df)
        assert len(result.columns) > len(sample_df.columns)
