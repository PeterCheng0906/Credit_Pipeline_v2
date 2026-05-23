"""Pytest configuration and shared fixtures for the cla-credit-pipeline test suite."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

# Ensure the project root is on sys.path so `import src.*` works when
# running pytest from any working directory without `pip install -e .`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SAMPLE_CSV = PROJECT_ROOT / "tests" / "test_data" / "sample_credit.csv"


@pytest.fixture(scope="session")
def sample_csv_path() -> Path:
    """Return the absolute path to the deterministic 35-row test fixture."""
    return SAMPLE_CSV


@pytest.fixture(scope="session")
def sample_df() -> pd.DataFrame:
    """Load the 35-row test fixture as a raw DataFrame (no validation applied)."""
    return pd.read_csv(SAMPLE_CSV)


@pytest.fixture()
def valid_inference_payload() -> dict:
    """Minimal valid Stage 1 / Stage 2 inference payload."""
    return {
        "AGE": 30,
        "INC": 4500.0,
        "ED": 3,
        "MOB": 24,
        "OATL": 2,
        "UTL": 0.25,
        "AL": 1200.0,
        "OWN": 0,
        "DEL": 0.0,
        "NSF": 0.0,
    }
