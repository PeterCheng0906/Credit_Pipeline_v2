"""Raw data loader.

Single responsibility: read CreditData.csv from the path resolved via
config.yaml (or an explicit override) and return a validated DataFrame.
No transformations happen here — no imputation, no feature engineering.

Design contract:
    - The file path is never hardcoded. It comes from config["paths"]["raw_data"].
    - load_raw_data() calls validate_raw_dataframe() before returning.
    - This module is the only entry point for reading source data.

Usage:
    from src.data.loader import load_raw_data

    df = load_raw_data()                        # reads path from config.yaml
    df = load_raw_data(config=my_config)        # explicit config dict
    df = load_raw_data(path="/tmp/test.csv")    # explicit path override (tests)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data.validator import validate_raw_dataframe
from src.utils.config_loader import get_project_root, load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_raw_data(
    config: dict[str, Any] | None = None,
    path: str | Path | None = None,
) -> pd.DataFrame:
    """Load raw credit data from CSV and validate its schema.

    Resolution order:
        1. Explicit ``path`` argument — used as-is (test overrides, CLI flags).
        2. ``config["paths"]["raw_data"]`` — relative to project root.
        3. Auto-load config from ``config/config.yaml`` and resolve path.

    Args:
        config: Optional config dict from :func:`src.utils.config_loader.load_config`.
                Ignored when ``path`` is supplied.
        path:   Explicit path to the CSV file.  Takes precedence over config.

    Returns:
        Validated raw DataFrame with all 16 original columns intact.
        Columns are not renamed, reordered, or imputed.

    Raises:
        FileNotFoundError: If the resolved file path does not exist.
        ValueError: On any validation failure (schema, ranges, forbidden values).
    """
    resolved: Path

    if path is not None:
        resolved = Path(path)
    else:
        if config is None:
            config = load_config()
        relative = config["paths"]["raw_data"]
        resolved = get_project_root() / relative

    if not resolved.exists():
        raise FileNotFoundError(
            f"Raw data file not found: {resolved}. "
            "Check config['paths']['raw_data'] or the explicit path argument."
        )

    logger.info("Loading raw data from %s", resolved)
    df = pd.read_csv(resolved)
    logger.info("Loaded %d rows × %d columns", len(df), len(df.columns))

    validate_raw_dataframe(df)
    logger.info("Validation passed.")

    return df
