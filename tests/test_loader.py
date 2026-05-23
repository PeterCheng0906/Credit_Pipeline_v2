"""Tests for src.data.loader — load_raw_data()."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import load_raw_data
from src.data.validator import EXPECTED_COLUMNS


# ─── Happy-path tests ─────────────────────────────────────────────────────────


class TestLoadRawDataHappyPath:
    def test_returns_dataframe(self, sample_csv_path: Path) -> None:
        df = load_raw_data(path=sample_csv_path)
        assert isinstance(df, pd.DataFrame)

    def test_all_16_columns_present(self, sample_csv_path: Path) -> None:
        df = load_raw_data(path=sample_csv_path)
        assert list(df.columns) == EXPECTED_COLUMNS

    def test_row_count_matches_fixture(self, sample_csv_path: Path) -> None:
        df = load_raw_data(path=sample_csv_path)
        assert len(df) == 35

    def test_column_names_unchanged(self, sample_csv_path: Path) -> None:
        """Column names must not be renamed or reordered by the loader."""
        df = load_raw_data(path=sample_csv_path)
        assert df.columns.tolist() == EXPECTED_COLUMNS

    def test_no_mutation_of_accept(self, sample_csv_path: Path) -> None:
        """ACCEPT values must be exactly {0, 1} — loader must not impute."""
        df = load_raw_data(path=sample_csv_path)
        assert set(df["ACCEPT"].dropna().unique()).issubset({0, 1})

    def test_missing_values_preserved(self, sample_csv_path: Path) -> None:
        """Loader must not impute missing values."""
        df = load_raw_data(path=sample_csv_path)
        assert df["INC"].isna().sum() > 0, "Fixture has NaN in INC; loader must not impute"

    def test_load_via_config(self) -> None:
        """load_raw_data() with no args should resolve path from config.yaml."""
        df = load_raw_data()
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_explicit_config_dict(self) -> None:
        """load_raw_data(config=...) should accept an explicit config dict."""
        from src.utils.config_loader import load_config
        config = load_config()
        df = load_raw_data(config=config)
        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == EXPECTED_COLUMNS

    def test_path_takes_precedence_over_config(self, sample_csv_path: Path) -> None:
        """Explicit path must be used even if a config is also provided."""
        from src.utils.config_loader import load_config
        config = load_config()
        df = load_raw_data(config=config, path=sample_csv_path)
        assert len(df) == 35  # fixture row count, not production row count


# ─── Error-path tests ─────────────────────────────────────────────────────────


class TestLoadRawDataErrors:
    def test_raises_file_not_found_for_missing_path(self, tmp_path: Path) -> None:
        missing = tmp_path / "nonexistent.csv"
        with pytest.raises(FileNotFoundError, match="not found"):
            load_raw_data(path=missing)

    def test_raises_value_error_for_missing_column(self, tmp_path: Path) -> None:
        bad_csv = tmp_path / "bad.csv"
        bad_df = pd.DataFrame({"AGE": [25], "INC": [3000.0]})  # missing 14 columns
        bad_df.to_csv(bad_csv, index=False)
        with pytest.raises(ValueError, match="missing required columns"):
            load_raw_data(path=bad_csv)

    def test_raises_value_error_for_bad_accept(self, tmp_path: Path) -> None:
        bad_csv = tmp_path / "bad_accept.csv"
        df = pd.read_csv(
            Path(__file__).parent / "test_data" / "sample_credit.csv"
        )
        df.loc[0, "ACCEPT"] = 99
        df.to_csv(bad_csv, index=False)
        with pytest.raises(ValueError, match="ACCEPT"):
            load_raw_data(path=bad_csv)

    def test_raises_value_error_for_negative_age(self, tmp_path: Path) -> None:
        bad_csv = tmp_path / "bad_age.csv"
        df = pd.read_csv(
            Path(__file__).parent / "test_data" / "sample_credit.csv"
        )
        df.loc[0, "AGE"] = -5
        df.to_csv(bad_csv, index=False)
        with pytest.raises(ValueError, match="AGE"):
            load_raw_data(path=bad_csv)

    def test_raises_value_error_for_bad_limit(self, tmp_path: Path) -> None:
        bad_csv = tmp_path / "bad_limit.csv"
        df = pd.read_csv(
            Path(__file__).parent / "test_data" / "sample_credit.csv"
        )
        # Set LIMIT to an invalid value on an accepted row
        accepted_idx = df[df["ACCEPT"] == 1].index[0]
        df.loc[accepted_idx, "LIMIT"] = 9999.0
        df.to_csv(bad_csv, index=False)
        with pytest.raises(ValueError, match="LIMIT"):
            load_raw_data(path=bad_csv)
