"""Deterministic train / validation / test splitter.

This module owns the single authoritative split for each pipeline stage.

Design contract:
    - Split ratios and random seed come exclusively from config.yaml.
    - Splits are optionally stratified on the target column.
    - Splits are saved to data/splits/ as CSVs immediately, creating an
      audit trail that proves the test set was locked before any training.
    - Called EXACTLY ONCE per stage, at the top of run_stage{N}.py.
    - resampler.py is ALWAYS called AFTER this module, never before.

Overlap guarantee:
    The original DataFrame index is preserved in all returned splits.
    assert_no_overlap() uses index equality to verify zero row overlap.
    Callers should ensure df.index is unique before calling; if not, this
    module resets it automatically.

Usage:
    from src.data.splitter import train_val_test_split_df, save_splits, load_splits

    train, val, test = train_val_test_split_df(
        df, target_col="ACCEPT", train_size=0.70, val_size=0.15, test_size=0.15
    )
    save_splits(train, val, test, output_dir="data/splits", stage_name="stage1")
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ─── Public API ───────────────────────────────────────────────────────────────


def train_val_test_split_df(
    df: pd.DataFrame,
    target_col: str,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    stratify: bool = True,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified split into train, validation, and test sets.

    Returns three DataFrames with the original index preserved (not reset),
    so assert_no_overlap() can verify zero overlap via index comparison.
    Callers that need a clean integer index should call .reset_index(drop=True).

    Stratification falls back to random splitting if any class has fewer than
    2 samples in a sub-population (e.g. very small fixtures).

    Args:
        df:          Input DataFrame to split.
        target_col:  Column to stratify on (e.g. "ACCEPT", "LIMIT").
        train_size:  Fraction of data for training. Default 0.70.
        val_size:    Fraction for validation. Default 0.15.
        test_size:   Fraction for test. Default 0.15.
        stratify:    Whether to stratify on target_col.
        random_seed: Seed for reproducible splits.

    Returns:
        (train_df, val_df, test_df) — all with original index preserved.

    Raises:
        ValueError: If target_col is missing from df.
        ValueError: If split sizes do not sum to 1.0 (within 1e-6 tolerance).
        ValueError: If any split size is non-positive.
    """
    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' is not in the DataFrame. "
            f"Available columns: {list(df.columns)}"
        )

    total = train_size + val_size + test_size
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"Split sizes must sum to 1.0. Got train={train_size}, "
            f"val={val_size}, test={test_size} → sum={total:.6f}"
        )
    if any(s <= 0 for s in (train_size, val_size, test_size)):
        raise ValueError(
            f"All split sizes must be positive. Got: "
            f"train={train_size}, val={val_size}, test={test_size}"
        )

    # Ensure unique index so assert_no_overlap works correctly.
    if not df.index.is_unique:
        logger.warning("DataFrame index is not unique — resetting before split.")
        df = df.reset_index(drop=True)

    # ── First split: train vs (val + test) ──────────────────────────────────
    strat1 = df[target_col] if stratify else None
    try:
        train_df, temp_df = train_test_split(
            df, train_size=train_size, stratify=strat1, random_state=random_seed
        )
    except ValueError:
        logger.warning(
            "Stratified split failed for train/temp (too few samples per class). "
            "Falling back to random split."
        )
        train_df, temp_df = train_test_split(
            df, train_size=train_size, random_state=random_seed
        )

    # ── Second split: val vs test from the remainder ─────────────────────────
    val_frac = val_size / (val_size + test_size)
    strat2 = temp_df[target_col] if stratify else None
    try:
        val_df, test_df = train_test_split(
            temp_df, train_size=val_frac, stratify=strat2, random_state=random_seed
        )
    except ValueError:
        logger.warning(
            "Stratified split failed for val/test (too few samples per class). "
            "Falling back to random split."
        )
        val_df, test_df = train_test_split(
            temp_df, train_size=val_frac, random_state=random_seed
        )

    assert_no_overlap(train_df, val_df, test_df)

    logger.info(
        "Split sizes — train: %d, val: %d, test: %d (total: %d)",
        len(train_df), len(val_df), len(test_df), len(df),
    )
    return train_df, val_df, test_df


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path,
    stage_name: str,
) -> None:
    """Save train/val/test DataFrames as CSVs in output_dir.

    File names: {stage_name}_train.csv, {stage_name}_val.csv, {stage_name}_test.csv

    Args:
        train_df:   Training split.
        val_df:     Validation split.
        test_df:    Test split.
        output_dir: Directory to write CSVs (created if it does not exist).
        stage_name: Stage identifier, e.g. "stage1".
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_df, split_name in [
        (train_df, "train"), (val_df, "val"), (test_df, "test")
    ]:
        path = output_dir / f"{stage_name}_{split_name}.csv"
        split_df.to_csv(path, index=True)
        logger.info("Saved %s split (%d rows) → %s", split_name, len(split_df), path)


def load_splits(
    output_dir: str | Path,
    stage_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load previously saved train/val/test CSVs from disk.

    Args:
        output_dir: Directory containing the split CSVs.
        stage_name: Stage identifier used when saving (e.g. "stage1").

    Returns:
        (train_df, val_df, test_df) with the saved index restored.

    Raises:
        FileNotFoundError: If any of the three expected CSV files are missing.
    """
    output_dir = Path(output_dir)
    splits = {}
    for split_name in ("train", "val", "test"):
        path = output_dir / f"{stage_name}_{split_name}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Split file not found: {path}. "
                f"Run save_splits() first for stage '{stage_name}'."
            )
        splits[split_name] = pd.read_csv(path, index_col=0)
    return splits["train"], splits["val"], splits["test"]


def assert_no_overlap(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Assert that train, val, and test DataFrames share no row indices.

    Raises:
        AssertionError: If any index value appears in more than one split.
    """
    train_idx = set(train_df.index)
    val_idx = set(val_df.index)
    test_idx = set(test_df.index)

    tv = train_idx & val_idx
    tt = train_idx & test_idx
    vt = val_idx & test_idx

    if tv or tt or vt:
        raise AssertionError(
            f"Overlapping rows detected: "
            f"train∩val={len(tv)}, train∩test={len(tt)}, val∩test={len(vt)}"
        )


# ─── Legacy convenience wrapper (matches original scaffold signature) ─────────


def split_dataframe(
    df: pd.DataFrame,
    target_col: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_seed: int,
    stage: str,
    splits_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split and save in one call. Convenience wrapper used by run_stage{N}.py.

    Args:
        df:          Input DataFrame.
        target_col:  Target column for stratification.
        train_ratio: Training fraction (e.g. 0.70).
        val_ratio:   Validation fraction (e.g. 0.15).
        test_ratio:  Test fraction (e.g. 0.15).
        random_seed: Reproducibility seed.
        stage:       Stage name for output file naming (e.g. "stage1").
        splits_dir:  Directory to save split CSVs.

    Returns:
        (train_df, val_df, test_df).
    """
    train_df, val_df, test_df = train_val_test_split_df(
        df=df,
        target_col=target_col,
        train_size=train_ratio,
        val_size=val_ratio,
        test_size=test_ratio,
        stratify=True,
        random_seed=random_seed,
    )
    save_splits(train_df, val_df, test_df, output_dir=splits_dir, stage_name=stage)
    return train_df, val_df, test_df
