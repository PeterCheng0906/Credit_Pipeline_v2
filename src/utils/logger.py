"""Centralized logging configuration.

All pipeline modules obtain a named logger via get_logger(__name__).
Format and level are sourced from config.yaml when available,
with sensible defaults for cases where config is not yet loaded.

Usage:
    from src.utils.logger import get_logger

    logger = get_logger(__name__)
    logger.info("Stage 1 pipeline starting.")
    logger.warning("Class imbalance detected: %s", counts)
"""
from __future__ import annotations

import logging
import sys


_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Get a named logger with consistent formatting.

    Attaches a StreamHandler to stdout if the logger has no handlers yet.
    Safe to call multiple times with the same name.

    Args:
        name: Logger name. Use __name__ from the calling module.
        level: Logging level (default: INFO).

    Returns:
        Configured Logger instance.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(fmt=_FORMAT, datefmt=_DATEFMT)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False

    logger.setLevel(level)
    return logger
