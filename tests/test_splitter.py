"""Tests for src.data.splitter — train_val_test_split_df, save/load, assert_no_overlap."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.splitter import (
    assert_no_overlap,
    load_splits,
    save_splits,
    train_val_test_split_df,
)

TRAIN_SIZE = 0.70
VAL_SIZE   = 0.15
TEST_SIZE  = 0.15


# ─── Happy-path: output types and shapes ─────────────────────────────────────


class TestSplitOutputTypes:
    def test_returns_three_dataframes(self, sample_df: pd.DataFrame) -> None:
        result = train_val_test_split_df(sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE)
        assert len(result) == 3
        for split in result:
            assert isinstance(split, pd.DataFrame)

    def test_total_rows_preserved(self, sample_df: pd.DataFrame) -> None:
        train, val, test = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE
        )
        assert len(train) + len(val) + len(test) == len(sample_df)

    def test_column_names_preserved(self, sample_df: pd.DataFrame) -> None:
        train, val, test = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE
        )
        for split in (train, val, test):
            assert list(split.columns) == list(sample_df.columns)

    def test_approximate_train_size(self, sample_df: pd.DataFrame) -> None:
        train, _, _ = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE
        )
        expected = len(sample_df) * TRAIN_SIZE
        assert abs(len(train) - expected) <= 3

    def test_approximate_val_size(self, sample_df: pd.DataFrame) -> None:
        _, val, _ = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE
        )
        expected = len(sample_df) * VAL_SIZE
        assert abs(len(val) - expected) <= 3

    def test_approximate_test_size(self, sample_df: pd.DataFrame) -> None:
        _, _, test = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE
        )
        expected = len(sample_df) * TEST_SIZE
        assert abs(len(test) - expected) <= 3


# ─── Determinism ──────────────────────────────────────────────────────────────


class TestDeterminism:
    def test_same_result_on_repeated_calls(self, sample_df: pd.DataFrame) -> None:
        train1, val1, test1 = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE, random_seed=42
        )
        train2, val2, test2 = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE, random_seed=42
        )
        assert set(train1.index) == set(train2.index)
        assert set(val1.index)   == set(val2.index)
        assert set(test1.index)  == set(test2.index)

    def test_different_seeds_give_different_splits(
        self, sample_df: pd.DataFrame
    ) -> None:
        train42, _, _ = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE, random_seed=42
        )
        train99, _, _ = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE, random_seed=99
        )
        assert set(train42.index) != set(train99.index)


# ─── Overlap prevention ───────────────────────────────────────────────────────


class TestNoOverlap:
    def test_no_overlap_across_splits(self, sample_df: pd.DataFrame) -> None:
        train, val, test = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE
        )
        # assert_no_overlap should not raise
        assert_no_overlap(train, val, test)

    def test_train_val_disjoint(self, sample_df: pd.DataFrame) -> None:
        train, val, test = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE
        )
        assert set(train.index).isdisjoint(set(val.index))

    def test_train_test_disjoint(self, sample_df: pd.DataFrame) -> None:
        train, val, test = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE
        )
        assert set(train.index).isdisjoint(set(test.index))

    def test_val_test_disjoint(self, sample_df: pd.DataFrame) -> None:
        train, val, test = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE
        )
        assert set(val.index).isdisjoint(set(test.index))

    def test_assert_no_overlap_raises_on_duplicate(
        self, sample_df: pd.DataFrame
    ) -> None:
        train, val, test = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE
        )
        with pytest.raises(AssertionError, match="Overlap"):
            assert_no_overlap(train, train, test)  # same split twice → overlap


# ─── Stratification ───────────────────────────────────────────────────────────


class TestStratification:
    def test_target_distribution_roughly_preserved(
        self, sample_df: pd.DataFrame
    ) -> None:
        train, _, _ = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE, stratify=True
        )
        original_positive_rate = sample_df["ACCEPT"].mean()
        train_positive_rate = train["ACCEPT"].mean()
        assert abs(train_positive_rate - original_positive_rate) < 0.15

    def test_both_classes_appear_in_train(self, sample_df: pd.DataFrame) -> None:
        train, _, _ = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE, stratify=True
        )
        assert set(train["ACCEPT"].unique()).issuperset({0, 1})

    def test_no_stratify_still_works(self, sample_df: pd.DataFrame) -> None:
        train, val, test = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE, stratify=False
        )
        assert len(train) + len(val) + len(test) == len(sample_df)


# ─── Error handling ───────────────────────────────────────────────────────────


class TestSplitErrors:
    def test_missing_target_raises(self, sample_df: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="ACCEPT"):
            train_val_test_split_df(sample_df, "ACCEPT_MISSING", TRAIN_SIZE, VAL_SIZE, TEST_SIZE)

    def test_ratios_not_summing_to_one_raises(self, sample_df: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="sum"):
            train_val_test_split_df(sample_df, "ACCEPT", 0.6, 0.2, 0.1)

    def test_negative_ratio_raises(self, sample_df: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="positive"):
            train_val_test_split_df(sample_df, "ACCEPT", 0.8, -0.1, 0.3)

    def test_zero_ratio_raises(self, sample_df: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="positive"):
            train_val_test_split_df(sample_df, "ACCEPT", 1.0, 0.0, 0.0)


# ─── Save / load roundtrip ────────────────────────────────────────────────────


class TestSaveLoadSplits:
    def test_save_creates_three_csv_files(
        self, sample_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        train, val, test = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE
        )
        save_splits(train, val, test, output_dir=tmp_path, stage_name="stage1")
        assert (tmp_path / "stage1_train.csv").exists()
        assert (tmp_path / "stage1_val.csv").exists()
        assert (tmp_path / "stage1_test.csv").exists()

    def test_load_restores_row_counts(
        self, sample_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        train, val, test = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE
        )
        save_splits(train, val, test, output_dir=tmp_path, stage_name="stage1")
        loaded_train, loaded_val, loaded_test = load_splits(tmp_path, "stage1")
        assert len(loaded_train) == len(train)
        assert len(loaded_val)   == len(val)
        assert len(loaded_test)  == len(test)

    def test_load_restores_column_names(
        self, sample_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        train, val, test = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE
        )
        save_splits(train, val, test, output_dir=tmp_path, stage_name="stage1")
        loaded_train, _, _ = load_splits(tmp_path, "stage1")
        assert list(loaded_train.columns) == list(train.columns)

    def test_load_restores_accept_values(
        self, sample_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        train, val, test = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE
        )
        save_splits(train, val, test, output_dir=tmp_path, stage_name="stage1")
        loaded_train, _, _ = load_splits(tmp_path, "stage1")
        assert set(loaded_train["ACCEPT"].unique()).issubset({0, 1})

    def test_load_raises_if_files_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="stage99"):
            load_splits(tmp_path, "stage99")

    def test_save_creates_parent_dirs(
        self, sample_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        deep_dir = tmp_path / "a" / "b" / "c"
        train, val, test = train_val_test_split_df(
            sample_df, "ACCEPT", TRAIN_SIZE, VAL_SIZE, TEST_SIZE
        )
        save_splits(train, val, test, output_dir=deep_dir, stage_name="stage1")
        assert (deep_dir / "stage1_train.csv").exists()
