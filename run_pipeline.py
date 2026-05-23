#!/usr/bin/env python
"""Root-level convenience wrapper for the CLA Credit Decision Pipeline.

Provides a single entry point to run any stage (or all stages) from the
project root without remembering which sub-module to invoke.

This script is a PURE ORCHESTRATION SHIM — it imports and calls the
stage-level run functions from pipelines/.  No training, feature
engineering, or evaluation logic lives here.

Usage examples
--------------
Full pipeline (all three stages):
    python run_pipeline.py --stage all

Individual stages (preferred / business-friendly aliases):
    python run_pipeline.py --stage approval   # Stage 1: ACCEPT prediction
    python run_pipeline.py --stage limit      # Stage 2: LIMIT tier prediction
    python run_pipeline.py --stage profit     # Stage 3: EARN + PROFIT analysis

Numeric / technical aliases (equally valid):
    python run_pipeline.py --stage stage1
    python run_pipeline.py --stage stage2
    python run_pipeline.py --stage stage3

Additional flags:
    --no-svm         Skip the SVC model in Stage 2 (faster on large datasets)
    --data PATH      Override raw CSV path (useful for CI / testing)
    --output PATH    Override output directory (useful for CI / testing)

Makefile equivalents:
    make train         → --stage all
    make train-stage1  → --stage approval
    make train-stage2  → --stage limit
    make train-stage3  → --stage profit
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure the project root is importable when run as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parent))


# ─── Stage alias map ──────────────────────────────────────────────────────────

# Maps every accepted --stage value to a canonical name used internally.
_STAGE_ALIASES: dict[str, str] = {
    "all":    "all",
    "approval": "stage1",
    "stage1": "stage1",
    "1":      "stage1",
    "limit":  "stage2",
    "stage2": "stage2",
    "2":      "stage2",
    "profit": "stage3",
    "stage3": "stage3",
    "3":      "stage3",
}

_VALID_STAGES = sorted(set(_STAGE_ALIASES.keys()))


# ─── Argument parsing ─────────────────────────────────────────────────────────


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_pipeline",
        description=(
            "CLA Credit Decision Pipeline — orchestration entry point.\n\n"
            "Run the full three-stage pipeline or an individual stage."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EPILOG,
    )
    parser.add_argument(
        "--stage",
        required=True,
        metavar="STAGE",
        help=(
            "Which stage(s) to run. "
            f"Accepted values: {', '.join(_VALID_STAGES)}. "
            "Use 'all' to run all three stages sequentially."
        ),
    )
    parser.add_argument(
        "--no-svm",
        action="store_true",
        default=False,
        help="Skip SVC model in Stage 2 (faster on large datasets).",
    )
    parser.add_argument(
        "--data",
        metavar="PATH",
        default=None,
        help="Override the raw CSV data path from config.yaml.",
    )
    parser.add_argument(
        "--output",
        metavar="PATH",
        default=None,
        help="Override the output directory root from config.yaml.",
    )
    return parser


_EPILOG = """\
Examples
--------
  python run_pipeline.py --stage all
  python run_pipeline.py --stage approval
  python run_pipeline.py --stage limit   --no-svm
  python run_pipeline.py --stage profit
  python run_pipeline.py --stage stage1  --data data/raw/CreditData.csv
"""


# ─── Dispatch ─────────────────────────────────────────────────────────────────


def _resolve_stage(raw: str) -> str:
    """Normalise a --stage value to its canonical name.

    Raises SystemExit with a clear error message for unrecognised values.
    """
    key = raw.strip().lower()
    if key not in _STAGE_ALIASES:
        print(
            f"error: unrecognised --stage value '{raw}'.\n"
            f"Valid choices: {', '.join(_VALID_STAGES)}\n\n"
            "Run  python run_pipeline.py --help  for usage.",
            file=sys.stderr,
        )
        sys.exit(2)
    return _STAGE_ALIASES[key]


def _run(stage: str, data_path: str | None, output_dir: str | None,
         include_svm: bool) -> None:
    """Dispatch to the appropriate pipeline function."""
    from pipelines.run_all import print_pipeline_summary, run_all_pipeline
    from pipelines.run_stage1 import run_stage1_pipeline
    from pipelines.run_stage2 import run_stage2_pipeline
    from pipelines.run_stage3 import run_stage3_pipeline

    if stage == "all":
        run_all_pipeline(
            data_path=data_path,
            output_dir=output_dir,
            include_svm=include_svm,
        )
        print_pipeline_summary(
            reports_dir=Path(output_dir) / "reports" if output_dir else None
        )

    elif stage == "stage1":
        run_stage1_pipeline(data_path=data_path, output_dir=output_dir)
        print_pipeline_summary(
            reports_dir=Path(output_dir) / "reports" if output_dir else None
        )

    elif stage == "stage2":
        run_stage2_pipeline(
            data_path=data_path,
            output_dir=output_dir,
            include_svm=include_svm,
        )
        print_pipeline_summary(
            reports_dir=Path(output_dir) / "reports" if output_dir else None
        )

    elif stage == "stage3":
        run_stage3_pipeline(data_path=data_path, output_dir=output_dir)
        print_pipeline_summary(
            reports_dir=Path(output_dir) / "reports" if output_dir else None
        )

    else:  # pragma: no cover — covered by _resolve_stage guard
        print(f"Internal error: unhandled stage '{stage}'", file=sys.stderr)
        sys.exit(1)


# ─── Main ─────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and dispatch to the requested pipeline stage."""
    parser = _build_parser()
    args   = parser.parse_args(argv)

    stage = _resolve_stage(args.stage)
    _run(
        stage=stage,
        data_path=args.data,
        output_dir=args.output,
        include_svm=not args.no_svm,
    )


if __name__ == "__main__":
    main()
