"""Full pipeline orchestrator: runs all three stages sequentially.

Entry point for the complete CLA Credit Decision Pipeline:
    Stage 1: Credit Approval Prediction   (target: ACCEPT)
    Stage 2: Credit Limit Tier Prediction (target: LIMIT)
    Stage 3: Earnings / Profitability     (target: EARN + PROFIT analysis)

Each stage is independent and can also be run individually via
run_stage{N}.py. This script calls them in sequence, then prints a
clean cross-stage summary by reading the three report JSON files.

Orchestration contract:
    This script ONLY calls the stage-level run_stageN_pipeline() functions.
    It does NOT duplicate any training logic, feature engineering, or
    evaluation code.

Usage:
    python pipelines/run_all.py
    # or after pip install -e .:
    cla-train
    # or via Makefile:
    make train
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config_loader import load_config, resolve_path
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)

_DIVIDER = "=" * 62
_SUBDIV  = "-" * 62


# ─── Public entry points ──────────────────────────────────────────────────────


def run_all_pipeline(
    data_path:   str | Path | None = None,
    output_dir:  str | Path | None = None,
    include_svm: bool = True,
) -> dict[str, dict[str, Any]]:
    """Execute all three pipeline stages sequentially.

    Delegates entirely to the stage-level run functions — no training logic
    lives here.

    Args:
        data_path:   Override for raw CSV path (used in tests / CI).
        output_dir:  Override for all output directories.
        include_svm: Passed to Stage 2; set False to skip SVC and speed up runs.

    Returns:
        Dict with keys "stage1", "stage2", "stage3" mapping to their report dicts.
    """
    from pipelines.run_stage1 import run_stage1_pipeline
    from pipelines.run_stage2 import run_stage2_pipeline
    from pipelines.run_stage3 import run_stage3_pipeline

    config = load_config()
    set_seed(config["random_seed"])

    logger.info(_DIVIDER)
    logger.info("CLA Credit Decision Pipeline — Full Run (Stages 1 → 2 → 3)")
    logger.info(_DIVIDER)
    logger.info("Random seed : %d", config["random_seed"])
    logger.info("Data path   : %s",
                data_path if data_path else config["paths"]["raw_data"])

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    logger.info("")
    logger.info("┌── STAGE 1: Credit Approval Prediction ──────────────────┐")
    s1_report = run_stage1_pipeline(data_path=data_path, output_dir=output_dir)
    logger.info("└── Stage 1 done ──────────────────────────────────────────┘")

    # ── Stage 2 ───────────────────────────────────────────────────────────────
    logger.info("")
    logger.info("┌── STAGE 2: Credit Limit Tier Prediction ────────────────┐")
    s2_report = run_stage2_pipeline(
        data_path=data_path,
        output_dir=output_dir,
        include_svm=include_svm,
    )
    logger.info("└── Stage 2 done ──────────────────────────────────────────┘")

    # ── Stage 3 ───────────────────────────────────────────────────────────────
    logger.info("")
    logger.info("┌── STAGE 3: Earnings / Profitability Prediction ─────────┐")
    s3_report = run_stage3_pipeline(data_path=data_path, output_dir=output_dir)
    logger.info("└── Stage 3 done ──────────────────────────────────────────┘")

    logger.info("")
    logger.info(_DIVIDER)
    logger.info("All stages complete.")
    logger.info(_DIVIDER)

    return {"stage1": s1_report, "stage2": s2_report, "stage3": s3_report}


def print_pipeline_summary(reports_dir: str | Path | None = None) -> None:
    """Read saved report JSON files and print a formatted cross-stage summary.

    Designed to be called after run_all_pipeline() completes, or as a
    standalone diagnostics tool to inspect already-saved reports.

    Handles missing report files gracefully — prints a placeholder line
    so a partial run still produces a useful summary.

    Args:
        reports_dir: Path to the reports/ directory.  When None, resolves
                     from config.yaml via resolve_path().
    """
    config = load_config()
    if reports_dir is None:
        reports_dir = resolve_path(config, "reports_dir")
    reports_dir = Path(reports_dir)

    s1 = _safe_load_report(reports_dir / "stage1_report.json")
    s2 = _safe_load_report(reports_dir / "stage2_report.json")
    s3 = _safe_load_report(reports_dir / "stage3_report.json")
    sp = _safe_load_report(reports_dir / "stage3_profit_report.json")

    lines: list[str] = []
    lines.append("")
    lines.append(_DIVIDER)
    lines.append("  CLA CREDIT PIPELINE — FULL RESULTS SUMMARY")
    lines.append(_DIVIDER)

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    lines.append("")
    lines.append("  STAGE 1 — Credit Approval Prediction  (target: ACCEPT)")
    lines.append(_SUBDIV)
    if s1 is None:
        lines.append("  [report not found — run Stage 1 first]")
    else:
        best      = s1.get("best_model", "n/a")
        bm        = s1.get("models", {}).get(best, {})
        val_auc   = bm.get("val_roc_auc",   float("nan"))
        test_auc  = bm.get("test_roc_auc",  float("nan"))
        test_f1   = bm.get("test_f1",       float("nan"))
        threshold = s1.get("optimal_threshold",
                           bm.get("test_threshold", float("nan")))
        lines.append(f"  Best model         : {best}")
        lines.append(f"  Val  AUC           : {_fmt(val_auc)}")
        lines.append(f"  Test AUC           : {_fmt(test_auc)}")
        lines.append(f"  Test F1            : {_fmt(test_f1)}")
        lines.append(f"  Selected threshold : {_fmt(threshold)}")

    # ── Stage 2 ───────────────────────────────────────────────────────────────
    lines.append("")
    lines.append("  STAGE 2 — Credit Limit Tier Prediction (target: LIMIT)")
    lines.append(_SUBDIV)
    if s2 is None:
        lines.append("  [report not found — run Stage 2 first]")
    else:
        best     = s2.get("best_model", "n/a")
        bm       = s2.get("models", {}).get(best, {})
        val_mf1  = bm.get("val_macro_f1",     float("nan"))
        test_mf1 = bm.get("test_macro_f1",    float("nan"))
        test_wf1 = bm.get("test_weighted_f1", float("nan"))
        nn_in    = "neural_net" in s2.get("models", {})
        lines.append(f"  Best model         : {best}")
        lines.append(f"  Val  macro-F1      : {_fmt(val_mf1)}")
        lines.append(f"  Test macro-F1      : {_fmt(test_mf1)}")
        lines.append(f"  Test weighted-F1   : {_fmt(test_wf1)}")
        lines.append(
            f"  Neural net in run  : "
            f"{'yes  (MLP trained & compared)' if nn_in else 'no'}"
        )

    # ── Stage 3 ───────────────────────────────────────────────────────────────
    lines.append("")
    lines.append("  STAGE 3 — Earnings Prediction          (target: EARN, deployed)")
    lines.append(_SUBDIV)
    if s3 is None:
        lines.append("  [report not found — run Stage 3 first]")
    else:
        best      = s3.get("best_model", "n/a")
        bm        = s3.get("models", {}).get(best, {})
        val_rmse  = bm.get("val_rmse",  float("nan"))
        test_rmse = bm.get("test_rmse", float("nan"))
        test_r2   = bm.get("test_r2",   float("nan"))
        lines.append(f"  Best model         : {best}")
        lines.append(f"  Val  RMSE          : {_fmt(val_rmse,  decimals=4)}")
        lines.append(f"  Test RMSE          : {_fmt(test_rmse, decimals=4)}")
        lines.append(f"  Test R²            : {_fmt(test_r2)}")

    # ── PROFIT secondary experiment ───────────────────────────────────────────
    lines.append("")
    lines.append("  PROFIT EXPERIMENT  — Retrospective analysis (not deployed)")
    lines.append(_SUBDIV)
    if sp is None:
        lines.append("  [report not found — run Stage 3 first]")
    else:
        best_p     = sp.get("best_model", "n/a")
        bm_p       = sp.get("models", {}).get(best_p, {})
        val_rmse_p = bm_p.get("val_rmse", float("nan"))
        lines.append(f"  Best model         : {best_p}")
        lines.append(f"  Val  RMSE          : {_fmt(val_rmse_p, decimals=2)}")
        lines.append("  Definition         : PROFIT = EARN - BAL * BK")
        lines.append(
            "  NOTE: NOT DEPLOYED — BAL and BK are post-account variables "
            "unavailable at application time."
        )

    lines.append("")
    lines.append(_DIVIDER)
    lines.append("")

    print("\n".join(lines))


# ─── Private helpers ──────────────────────────────────────────────────────────


def _safe_load_report(path: Path) -> dict[str, Any] | None:
    """Load a JSON report; return None if the file does not exist or is unreadable."""
    if not path.exists():
        return None
    try:
        import json
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Could not read report %s: %s", path, exc)
        return None


def _fmt(value: float | None, decimals: int = 4) -> str:
    """Format a numeric value for display; return 'n/a' for NaN / None."""
    import math
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.{decimals}f}"


# ─── CLI entry point ──────────────────────────────────────────────────────────


def main() -> None:
    """Execute the full three-stage pipeline then print the summary (CLI entry)."""
    run_all_pipeline()
    print_pipeline_summary()


if __name__ == "__main__":
    main()
