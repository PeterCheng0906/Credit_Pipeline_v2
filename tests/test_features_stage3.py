"""Tests for src.features.stage3_features — build_stage3_features() and helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.stage3_features import (
    ALL_FEATURES,
    ENGINEERED_FEATURES,
    POST_ACCOUNT_FEATURES,
    RAW_APPLICANT_FEATURES,
    TARGET_COL,
    build_stage3_features,
    engineer_profit_targets,
    get_stage3_feature_columns,
)


# ─── Output type and shape ────────────────────────────────────────────────────


class TestStage3OutputTypes:
    def test_earn_target_returns_tuple(self, sample_df: pd.DataFrame) -> None:
        result = build_stage3_features(sample_df, target="EARN")
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_profit_target_returns_tuple(self, sample_df: pd.DataFrame) -> None:
        result = build_stage3_features(sample_df, target="PROFIT")
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_x_is_dataframe(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage3_features(sample_df)
        assert isinstance(X, pd.DataFrame)

    def test_y_earn_is_series(self, sample_df: pd.DataFrame) -> None:
        _, y = build_stage3_features(sample_df, target="EARN")
        assert isinstance(y, pd.Series)

    def test_y_profit_is_series(self, sample_df: pd.DataFrame) -> None:
        _, y = build_stage3_features(sample_df, target="PROFIT")
        assert isinstance(y, pd.Series)

    def test_y_earn_name(self, sample_df: pd.DataFrame) -> None:
        _, y = build_stage3_features(sample_df, target="EARN")
        assert y.name == "EARN"

    def test_y_profit_name(self, sample_df: pd.DataFrame) -> None:
        _, y = build_stage3_features(sample_df, target="PROFIT")
        assert y.name == "PROFIT"

    def test_row_count_matches_accepted_with_earn(
        self, sample_df: pd.DataFrame
    ) -> None:
        accepted_count = int(
            ((sample_df["ACCEPT"] == 1) & sample_df["EARN"].notna()).sum()
        )
        X, y = build_stage3_features(sample_df)
        assert len(X) == accepted_count
        assert len(y) == accepted_count


# ─── Feature exclusion ────────────────────────────────────────────────────────


class TestStage3ExcludedColumns:
    def test_earn_not_in_x(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage3_features(sample_df, target="EARN")
        assert "EARN" not in X.columns

    def test_accept_not_in_x(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage3_features(sample_df, target="EARN")
        assert "ACCEPT" not in X.columns

    def test_profit_not_in_x_when_target_profit(
        self, sample_df: pd.DataFrame
    ) -> None:
        X, _ = build_stage3_features(sample_df, target="PROFIT")
        assert "PROFIT" not in X.columns

    def test_earn_not_in_x_when_target_profit(
        self, sample_df: pd.DataFrame
    ) -> None:
        X, _ = build_stage3_features(sample_df, target="PROFIT")
        assert "EARN" not in X.columns


# ─── Post-account features ARE permitted in Stage 3 ──────────────────────────


class TestStage3PostAccountFeatures:
    @pytest.mark.parametrize("pa_col", POST_ACCOUNT_FEATURES)
    def test_post_account_column_present_in_x(
        self, sample_df: pd.DataFrame, pa_col: str
    ) -> None:
        X, _ = build_stage3_features(sample_df)
        assert pa_col in X.columns, (
            f"Post-account feature '{pa_col}' should be in Stage 3 X"
        )

    def test_limit_in_x(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage3_features(sample_df)
        assert "LIMIT" in X.columns

    def test_del12_in_x(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage3_features(sample_df)
        assert "DEL12" in X.columns

    def test_bk_in_x(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage3_features(sample_df)
        assert "BK" in X.columns

    def test_bal_in_x(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage3_features(sample_df)
        assert "BAL" in X.columns


# ─── Feature presence ─────────────────────────────────────────────────────────


class TestStage3FeaturePresence:
    def test_all_raw_applicant_features_in_x(
        self, sample_df: pd.DataFrame
    ) -> None:
        X, _ = build_stage3_features(sample_df)
        for col in RAW_APPLICANT_FEATURES:
            assert col in X.columns, f"Raw feature '{col}' missing from Stage 3 X"

    @pytest.mark.parametrize("eng_col", ENGINEERED_FEATURES)
    def test_engineered_feature_in_x(
        self, sample_df: pd.DataFrame, eng_col: str
    ) -> None:
        X, _ = build_stage3_features(sample_df)
        assert eng_col in X.columns

    def test_x_columns_match_all_features(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage3_features(sample_df)
        assert list(X.columns) == ALL_FEATURES

    def test_get_stage3_feature_columns_matches_all_features(self) -> None:
        assert get_stage3_feature_columns() == ALL_FEATURES


# ─── PROFIT target correctness ────────────────────────────────────────────────


class TestStage3ProfitTarget:
    def test_profit_formula_earn_minus_bal_times_bk(
        self, sample_df: pd.DataFrame
    ) -> None:
        X, y_profit = build_stage3_features(sample_df, target="PROFIT")
        _, y_earn = build_stage3_features(sample_df, target="EARN")
        expected = y_earn.values - X["BAL"].fillna(0.0).values * X["BK"].fillna(0.0).values
        np.testing.assert_allclose(y_profit.values, expected, rtol=1e-10)

    def test_profit_equals_earn_when_bk_zero(
        self, sample_df: pd.DataFrame
    ) -> None:
        X, y_profit = build_stage3_features(sample_df, target="PROFIT")
        _, y_earn = build_stage3_features(sample_df, target="EARN")
        non_bk_mask = X["BK"].fillna(0.0) == 0.0
        np.testing.assert_allclose(
            y_profit[non_bk_mask].values,
            y_earn[non_bk_mask].values,
            rtol=1e-10,
        )

    def test_profit_reduces_earn_when_bk_one(
        self, sample_df: pd.DataFrame
    ) -> None:
        X, y_profit = build_stage3_features(sample_df, target="PROFIT")
        _, y_earn = build_stage3_features(sample_df, target="EARN")
        bk_mask = X["BK"].fillna(0.0) == 1.0
        if bk_mask.any():
            bal = X.loc[bk_mask, "BAL"].fillna(0.0)
            expected = y_earn[bk_mask].values - bal.values
            np.testing.assert_allclose(
                y_profit[bk_mask].values, expected, rtol=1e-10
            )


# ─── engineer_profit_targets — unit tests ─────────────────────────────────────


class TestEngineerProfitTargets:
    def _make_df(self) -> pd.DataFrame:
        return pd.DataFrame({
            "EARN": [100.0, 200.0, 50.0],
            "BAL":  [500.0, 0.0,   400.0],
            "BK":   [1.0,   0.0,   1.0],
        })

    def test_profit_column_created(self) -> None:
        df = self._make_df()
        result = engineer_profit_targets(df)
        assert "PROFIT" in result.columns

    def test_profit_values_correct(self) -> None:
        df = self._make_df()
        result = engineer_profit_targets(df)
        # Row 0: 100 - 500*1 = -400
        # Row 1: 200 - 0*0   = 200
        # Row 2: 50  - 400*1 = -350
        expected = [-400.0, 200.0, -350.0]
        np.testing.assert_allclose(result["PROFIT"].values, expected)

    def test_nan_bal_treated_as_zero(self) -> None:
        df = pd.DataFrame({"EARN": [100.0], "BAL": [None], "BK": [1.0]})
        result = engineer_profit_targets(df)
        assert result.loc[0, "PROFIT"] == pytest.approx(100.0)

    def test_nan_bk_treated_as_zero(self) -> None:
        df = pd.DataFrame({"EARN": [100.0], "BAL": [500.0], "BK": [None]})
        result = engineer_profit_targets(df)
        assert result.loc[0, "PROFIT"] == pytest.approx(100.0)

    def test_does_not_mutate_input(self) -> None:
        df = self._make_df()
        original_cols = list(df.columns)
        _ = engineer_profit_targets(df)
        assert list(df.columns) == original_cols

    def test_missing_earn_raises(self) -> None:
        df = pd.DataFrame({"BAL": [100.0], "BK": [0.0]})
        with pytest.raises(ValueError, match="EARN"):
            engineer_profit_targets(df)

    def test_missing_bal_raises(self) -> None:
        df = pd.DataFrame({"EARN": [100.0], "BK": [0.0]})
        with pytest.raises(ValueError, match="BAL"):
            engineer_profit_targets(df)

    def test_missing_bk_raises(self) -> None:
        df = pd.DataFrame({"EARN": [100.0], "BAL": [100.0]})
        with pytest.raises(ValueError, match="BK"):
            engineer_profit_targets(df)


# ─── Immutability ─────────────────────────────────────────────────────────────


class TestStage3Immutability:
    def test_input_not_mutated_earn_target(self, sample_df: pd.DataFrame) -> None:
        original_shape = sample_df.shape
        original_earn_nulls = sample_df["EARN"].isna().sum()
        _ = build_stage3_features(sample_df, target="EARN")
        assert sample_df.shape == original_shape
        assert sample_df["EARN"].isna().sum() == original_earn_nulls

    def test_input_not_mutated_profit_target(self, sample_df: pd.DataFrame) -> None:
        original_cols = list(sample_df.columns)
        _ = build_stage3_features(sample_df, target="PROFIT")
        assert list(sample_df.columns) == original_cols
        assert "PROFIT" not in sample_df.columns


# ─── Error handling ───────────────────────────────────────────────────────────


class TestStage3Errors:
    def test_invalid_target_raises(self, sample_df: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="target"):
            build_stage3_features(sample_df, target="INVALID")

    def test_no_accepted_applicants_raises(self, sample_df: pd.DataFrame) -> None:
        all_rejected = sample_df.copy()
        all_rejected["ACCEPT"] = 0
        with pytest.raises(ValueError, match="accepted"):
            build_stage3_features(all_rejected)

    def test_all_earn_null_raises(self, sample_df: pd.DataFrame) -> None:
        no_earn = sample_df.copy()
        no_earn["EARN"] = None
        with pytest.raises(ValueError, match="accepted"):
            build_stage3_features(no_earn)
