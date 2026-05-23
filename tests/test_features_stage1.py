"""Tests for src.features.stage1_features — build_stage1_features()."""
from __future__ import annotations

import pandas as pd
import pytest

from src.features.stage1_features import (
    ALL_FEATURES,
    ENGINEERED_FEATURES,
    FORBIDDEN_COLUMNS,
    RAW_FEATURES,
    TARGET_COL,
    build_stage1_features,
    get_stage1_feature_columns,
)


# ─── Output type and shape ────────────────────────────────────────────────────


class TestStage1OutputTypes:
    def test_returns_tuple_of_two(self, sample_df: pd.DataFrame) -> None:
        result = build_stage1_features(sample_df)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_x_is_dataframe(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage1_features(sample_df)
        assert isinstance(X, pd.DataFrame)

    def test_y_is_series(self, sample_df: pd.DataFrame) -> None:
        _, y = build_stage1_features(sample_df)
        assert isinstance(y, pd.Series)

    def test_y_name_is_accept(self, sample_df: pd.DataFrame) -> None:
        _, y = build_stage1_features(sample_df)
        assert y.name == TARGET_COL

    def test_x_row_count_matches_input(self, sample_df: pd.DataFrame) -> None:
        X, y = build_stage1_features(sample_df)
        assert len(X) == len(sample_df)
        assert len(y) == len(sample_df)


# ─── Target values ────────────────────────────────────────────────────────────


class TestStage1TargetValues:
    def test_y_contains_only_0_and_1(self, sample_df: pd.DataFrame) -> None:
        _, y = build_stage1_features(sample_df)
        assert set(y.unique()).issubset({0, 1})

    def test_y_has_both_classes(self, sample_df: pd.DataFrame) -> None:
        _, y = build_stage1_features(sample_df)
        assert 0 in y.values
        assert 1 in y.values


# ─── Leakage prevention ───────────────────────────────────────────────────────


class TestStage1LeakagePrevention:
    @pytest.mark.parametrize("forbidden_col", sorted(FORBIDDEN_COLUMNS))
    def test_forbidden_column_not_in_x(
        self, sample_df: pd.DataFrame, forbidden_col: str
    ) -> None:
        X, _ = build_stage1_features(sample_df)
        assert forbidden_col not in X.columns, (
            f"Leakage: {forbidden_col} must not appear in Stage 1 X"
        )

    def test_accept_not_in_x(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage1_features(sample_df)
        assert "ACCEPT" not in X.columns

    def test_no_post_account_vars_in_x(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage1_features(sample_df)
        post_account = {"EARN", "BAL", "BK", "DEL12", "LIMIT"}
        overlap = post_account & set(X.columns)
        assert overlap == set(), f"Post-account columns found in X: {overlap}"


# ─── Feature presence ─────────────────────────────────────────────────────────


class TestStage1FeaturePresence:
    def test_all_raw_features_in_x(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage1_features(sample_df)
        for col in RAW_FEATURES:
            assert col in X.columns, f"Raw feature '{col}' missing from Stage 1 X"

    @pytest.mark.parametrize("eng_col", ENGINEERED_FEATURES)
    def test_engineered_feature_in_x(
        self, sample_df: pd.DataFrame, eng_col: str
    ) -> None:
        X, _ = build_stage1_features(sample_df)
        assert eng_col in X.columns, f"Engineered feature '{eng_col}' missing from Stage 1 X"

    def test_x_columns_match_all_features(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage1_features(sample_df)
        assert list(X.columns) == ALL_FEATURES

    def test_get_stage1_feature_columns_matches_all_features(self) -> None:
        assert get_stage1_feature_columns() == ALL_FEATURES


# ─── Data quality ─────────────────────────────────────────────────────────────


class TestStage1DataQuality:
    def test_no_nan_in_imputed_columns(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage1_features(sample_df)
        for col in ["INC", "UTL", "AL", "DEL", "NSF"]:
            assert X[col].isna().sum() == 0, f"{col} has NaN in Stage 1 X"

    def test_log_inc_is_finite(self, sample_df: pd.DataFrame) -> None:
        import numpy as np
        X, _ = build_stage1_features(sample_df)
        assert np.isfinite(X["log_INC"]).all()

    def test_high_utl_is_binary(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage1_features(sample_df)
        assert set(X["high_utl"].unique()).issubset({0, 1})

    def test_del_bin_values_in_range(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage1_features(sample_df)
        assert set(X["DEL_bin"].unique()).issubset({0, 1, 2})

    def test_age_bin_values_in_range(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage1_features(sample_df)
        assert set(X["AGE_bin"].unique()).issubset({0, 1, 2})


# ─── Immutability ─────────────────────────────────────────────────────────────


class TestStage1Immutability:
    def test_input_dataframe_not_mutated(self, sample_df: pd.DataFrame) -> None:
        original_cols = list(sample_df.columns)
        original_shape = sample_df.shape
        original_inc_nulls = sample_df["INC"].isna().sum()
        _ = build_stage1_features(sample_df)
        assert list(sample_df.columns) == original_cols
        assert sample_df.shape == original_shape
        assert sample_df["INC"].isna().sum() == original_inc_nulls


# ─── Error handling ───────────────────────────────────────────────────────────


class TestStage1Errors:
    def test_missing_accept_column_raises(self, sample_df: pd.DataFrame) -> None:
        df = sample_df.drop(columns=["ACCEPT"])
        with pytest.raises(ValueError, match="ACCEPT"):
            build_stage1_features(df)
