"""Tests for src.features.stage2_features — build_stage2_features() and helpers."""
from __future__ import annotations

import pandas as pd
import pytest

from src.features.stage2_features import (
    ALL_FEATURES,
    ENGINEERED_FEATURES,
    FORBIDDEN_COLUMNS,
    RAW_FEATURES,
    TARGET_COL,
    build_stage2_features,
    encode_limit_target,
    get_stage2_feature_columns,
)


# ─── Output type and shape ────────────────────────────────────────────────────


class TestStage2OutputTypes:
    def test_returns_tuple_of_two(self, sample_df: pd.DataFrame) -> None:
        result = build_stage2_features(sample_df)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_x_is_dataframe(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage2_features(sample_df)
        assert isinstance(X, pd.DataFrame)

    def test_y_is_series(self, sample_df: pd.DataFrame) -> None:
        _, y = build_stage2_features(sample_df)
        assert isinstance(y, pd.Series)

    def test_y_name_is_limit(self, sample_df: pd.DataFrame) -> None:
        _, y = build_stage2_features(sample_df)
        assert y.name == TARGET_COL

    def test_row_count_matches_approved_in_fixture(
        self, sample_df: pd.DataFrame
    ) -> None:
        approved_count = int(
            ((sample_df["ACCEPT"] == 1) & sample_df["LIMIT"].notna()).sum()
        )
        X, y = build_stage2_features(sample_df)
        assert len(X) == approved_count
        assert len(y) == approved_count


# ─── Population filter — approved only ───────────────────────────────────────


class TestStage2PopulationFilter:
    def test_all_y_values_from_approved_applicants(
        self, sample_df: pd.DataFrame
    ) -> None:
        X, y = build_stage2_features(sample_df)
        # y must not contain NaN (rejected rows have NaN LIMIT)
        assert y.isna().sum() == 0

    def test_y_contains_only_valid_limit_values(
        self, sample_df: pd.DataFrame
    ) -> None:
        _, y = build_stage2_features(sample_df)
        assert set(y.unique()).issubset({1000.0, 5000.0, 10000.0})

    def test_all_three_limit_tiers_present_in_fixture(
        self, sample_df: pd.DataFrame
    ) -> None:
        _, y = build_stage2_features(sample_df)
        assert 1000.0 in y.values
        assert 5000.0 in y.values
        assert 10000.0 in y.values


# ─── Leakage prevention ───────────────────────────────────────────────────────


class TestStage2LeakagePrevention:
    @pytest.mark.parametrize("forbidden_col", sorted(FORBIDDEN_COLUMNS))
    def test_forbidden_column_not_in_x(
        self, sample_df: pd.DataFrame, forbidden_col: str
    ) -> None:
        X, _ = build_stage2_features(sample_df)
        assert forbidden_col not in X.columns, (
            f"Leakage: {forbidden_col} must not appear in Stage 2 X"
        )

    def test_accept_not_in_x(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage2_features(sample_df)
        assert "ACCEPT" not in X.columns

    def test_limit_not_in_x(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage2_features(sample_df)
        assert "LIMIT" not in X.columns

    def test_no_post_account_vars_in_x(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage2_features(sample_df)
        post_account = {"EARN", "BAL", "BK", "DEL12"}
        overlap = post_account & set(X.columns)
        assert overlap == set(), f"Post-account columns found in Stage 2 X: {overlap}"


# ─── Feature presence ─────────────────────────────────────────────────────────


class TestStage2FeaturePresence:
    def test_all_raw_features_in_x(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage2_features(sample_df)
        for col in RAW_FEATURES:
            assert col in X.columns, f"Raw feature '{col}' missing from Stage 2 X"

    @pytest.mark.parametrize("eng_col", ENGINEERED_FEATURES)
    def test_engineered_feature_in_x(
        self, sample_df: pd.DataFrame, eng_col: str
    ) -> None:
        X, _ = build_stage2_features(sample_df)
        assert eng_col in X.columns, f"Engineered feature '{eng_col}' missing from Stage 2 X"

    def test_x_columns_match_all_features(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage2_features(sample_df)
        assert list(X.columns) == ALL_FEATURES

    def test_get_stage2_feature_columns_matches_all_features(self) -> None:
        assert get_stage2_feature_columns() == ALL_FEATURES


# ─── Data quality ─────────────────────────────────────────────────────────────


class TestStage2DataQuality:
    def test_no_nan_in_imputed_columns(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage2_features(sample_df)
        for col in ["INC", "UTL", "AL", "DEL", "NSF"]:
            assert X[col].isna().sum() == 0, f"{col} has NaN in Stage 2 X"

    def test_high_utl_is_binary(self, sample_df: pd.DataFrame) -> None:
        X, _ = build_stage2_features(sample_df)
        assert set(X["high_utl"].unique()).issubset({0, 1})


# ─── Immutability ─────────────────────────────────────────────────────────────


class TestStage2Immutability:
    def test_input_dataframe_not_mutated(self, sample_df: pd.DataFrame) -> None:
        original_cols = list(sample_df.columns)
        original_shape = sample_df.shape
        original_accept_dist = sample_df["ACCEPT"].value_counts().to_dict()
        _ = build_stage2_features(sample_df)
        assert list(sample_df.columns) == original_cols
        assert sample_df.shape == original_shape
        assert sample_df["ACCEPT"].value_counts().to_dict() == original_accept_dist


# ─── Error handling ───────────────────────────────────────────────────────────


class TestStage2Errors:
    def test_no_approved_applicants_raises(self, sample_df: pd.DataFrame) -> None:
        all_rejected = sample_df.copy()
        all_rejected["ACCEPT"] = 0
        with pytest.raises(ValueError, match="approved"):
            build_stage2_features(all_rejected)

    def test_empty_dataframe_raises(self) -> None:
        empty_df = pd.DataFrame(
            columns=[
                "AGE", "INC", "ED", "MOB", "OATL", "UTL", "AL",
                "OWN", "DEL", "NSF", "ACCEPT", "LIMIT", "DEL12", "BK", "BAL", "EARN",
            ]
        )
        with pytest.raises(ValueError, match="approved"):
            build_stage2_features(empty_df)


# ─── encode_limit_target ──────────────────────────────────────────────────────


class TestEncodeLimitTarget:
    def test_1000_maps_to_l1000(self) -> None:
        s = pd.Series([1000.0])
        assert encode_limit_target(s).iloc[0] == "L1000"

    def test_5000_maps_to_l5000(self) -> None:
        s = pd.Series([5000.0])
        assert encode_limit_target(s).iloc[0] == "L5000"

    def test_10000_maps_to_l10000(self) -> None:
        s = pd.Series([10000.0])
        assert encode_limit_target(s).iloc[0] == "L10000"

    def test_invalid_value_raises(self) -> None:
        s = pd.Series([2500.0])
        with pytest.raises(ValueError, match="Invalid LIMIT"):
            encode_limit_target(s)

    def test_mixed_valid_values(self) -> None:
        s = pd.Series([1000.0, 5000.0, 10000.0])
        result = encode_limit_target(s)
        assert list(result) == ["L1000", "L5000", "L10000"]
