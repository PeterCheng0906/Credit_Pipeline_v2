"""Configuration loader utility.

Loads and validates the project configuration from config/config.yaml.
Provides typed access to all configuration values.

Usage:
    from src.utils.config_loader import load_config, get_project_root

    config = load_config()
    seed   = config["random_seed"]
    paths  = config["paths"]
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the absolute path to the project root directory.

    Derived from the location of this file:
        src/utils/config_loader.py → parents[2] = project root.

    Returns:
        Absolute Path to the project root.
    """
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load project configuration from config/config.yaml.

    Args:
        config_path: Explicit path to config.yaml. If None, resolves
                     automatically to <project_root>/config/config.yaml.

    Returns:
        Nested dictionary containing all configuration values.

    Raises:
        FileNotFoundError: If the config file does not exist at the resolved path.
        yaml.YAMLError: If the config file contains invalid YAML.
    """
    if config_path is None:
        config_path = get_project_root() / "config" / "config.yaml"

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            "Ensure you are running from the project root or pass config_path explicitly."
        )

    with open(config_path, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    return config


def resolve_path(config: dict[str, Any], key: str) -> Path:
    """Resolve a relative path from the config to an absolute path.

    Args:
        config: Full config dictionary from load_config().
        key: Dot-separated key path into config["paths"] (e.g., "raw_data").

    Returns:
        Absolute Path anchored to the project root.

    Example:
        resolve_path(config, "raw_data")
        # Returns: /absolute/path/to/project/data/raw/CreditData.csv
    """
    relative = config["paths"][key]
    return get_project_root() / relative
