"""Structured evaluation report builder.

Collects metrics from all models at a given stage and writes:
    - A structured JSON report to reports/stage_N_report.json
    - A CSV metrics comparison table to reports/stage_N_metrics.csv

Design contract:
    - Called ONCE after ALL models at a stage have been trained and evaluated.
    - Reads metrics from the LOCKED test set only.
    - Never called during model selection (which uses the val set).
    - The JSON report is the single source of truth for evaluation results.
      It is consumed by the Flask demo's /model/info route.

Output JSON format:
    {
        "stage": int,
        "run_timestamp": str,
        "data_shape": {"train": int, "val": int, "test": int},
        "feature_list": [str, ...],
        "models": {
            "model_name": {
                "val_<primary_metric>": float,
                "test_accuracy": float,
                "test_f1": float,
                ...
            },
            ...
        },
        "best_model": str,
        "best_val_metric": float,
    }
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


# ─── Generic JSON / CSV utilities ─────────────────────────────────────────────


def save_json_report(report: dict[str, Any], output_path: str | Path) -> None:
    """Write a report dictionary to a pretty-printed JSON file.

    Parent directories are created automatically.

    Args:
        report:      Arbitrary report dictionary.
        output_path: Destination .json file path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)


def load_json_report(output_path: str | Path) -> dict[str, Any]:
    """Load a JSON report from disk.

    Args:
        output_path: Path to the .json file.

    Returns:
        Report dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    output_path = Path(output_path)
    if not output_path.exists():
        raise FileNotFoundError(
            f"Report not found: {output_path}"
        )
    with open(output_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_metrics_table(
    metrics: list[dict[str, Any]],
    output_path: str | Path,
) -> None:
    """Write a list of per-model metric dicts to a CSV file.

    Each dict in the list becomes one row. The union of all keys becomes
    the header. Missing values are written as empty strings.

    Parent directories are created automatically.

    Args:
        metrics:     List of metric dictionaries (one per model).
        output_path: Destination .csv file path.

    Raises:
        ValueError: If metrics is empty.
    """
    if not metrics:
        raise ValueError("metrics list must not be empty.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build header from union of all keys (preserving first-occurrence order)
    seen: dict[str, None] = {}
    for row in metrics:
        for k in row:
            seen[k] = None
    fieldnames = list(seen)

    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in metrics:
            writer.writerow(row)


# ─── Stage-level report builder (full implementation deferred to Step 8) ──────


def build_stage_report(
    stage: int,
    model_metrics: dict[str, dict[str, Any]],
    best_model_name: str,
    metadata: dict[str, Any],
    reports_dir: str | Path,
) -> dict[str, Any]:
    """Build and save a structured evaluation report for one pipeline stage.

    Assembles the full report dict, writes it to
    ``reports_dir/stage{N}_report.json``, and returns it.

    Args:
        stage:            Pipeline stage number (1, 2, or 3).
        model_metrics:    model_name → metric dict from evaluation functions.
        best_model_name:  Model selected on the validation set.
        metadata:         run_timestamp, data_shape, feature_list, etc.
        reports_dir:      Directory to write ``stage_N_report.json``.

    Returns:
        Full report dictionary (also written to disk).
    """
    reports_dir = Path(reports_dir)
    report: dict[str, Any] = {
        "stage":         stage,
        "best_model":    best_model_name,
        "models":        model_metrics,
        **metadata,
    }
    report_path = reports_dir / f"stage{stage}_report.json"
    save_json_report(report, report_path)
    return report


def load_stage_report(stage: int, reports_dir: str | Path) -> dict[str, Any]:
    """Load a previously saved stage report from disk.

    Args:
        stage:       Stage number (1, 2, or 3).
        reports_dir: Directory containing stage_N_report.json.

    Returns:
        Report dictionary.

    Raises:
        FileNotFoundError: If the report file does not exist.
    """
    reports_dir = Path(reports_dir)
    report_path = reports_dir / f"stage{stage}_report.json"
    if not report_path.exists():
        raise FileNotFoundError(
            f"Report not found: {report_path}. Run the Stage {stage} pipeline first."
        )
    with open(report_path, "r", encoding="utf-8") as fh:
        return json.load(fh)
