"""Tests for pipeline orchestration layer (run_all.py + run_pipeline.py).

Covers:
  - run_pipeline.py --help returns exit code 0
  - Invalid --stage gives clear error (exit code 2)
  - All documented stage aliases resolve correctly
  - run_all.py imports cleanly and exposes required public API
  - print_pipeline_summary handles missing report files gracefully
  - print_pipeline_summary reads and displays real report data
  - run_pipeline.py does not duplicate model training logic
  - Stage dispatch calls the correct stage function
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_PIPELINE = PROJECT_ROOT / "run_pipeline.py"
SAMPLE_CSV   = Path(__file__).parent / "test_data" / "sample_credit.csv"


# ─── CLI smoke tests (subprocess) ─────────────────────────────────────────────


def test_run_pipeline_help_exits_zero():
    """--help must print usage and exit with code 0."""
    result = subprocess.run(
        [sys.executable, str(RUN_PIPELINE), "--help"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, f"--help exited {result.returncode}:\n{result.stderr}"
    assert "stage" in result.stdout.lower()


def test_run_pipeline_missing_stage_flag_errors():
    """Running without --stage must give a clear error (exit code != 0)."""
    result = subprocess.run(
        [sys.executable, str(RUN_PIPELINE)],
        capture_output=True, text=True,
    )
    assert result.returncode != 0


def test_run_pipeline_invalid_stage_clear_error():
    """An unrecognised stage name must exit with code 2 and name the bad value."""
    result = subprocess.run(
        [sys.executable, str(RUN_PIPELINE), "--stage", "neural_net_only"],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "neural_net_only" in result.stderr or "neural_net_only" in result.stdout


# ─── Stage alias resolution ────────────────────────────────────────────────────


class TestStageAliasResolution:
    """Confirm every documented alias maps to the expected canonical stage."""

    @pytest.mark.parametrize("alias,expected", [
        ("all",      "all"),
        ("approval", "stage1"),
        ("stage1",   "stage1"),
        ("1",        "stage1"),
        ("limit",    "stage2"),
        ("stage2",   "stage2"),
        ("2",        "stage2"),
        ("profit",   "stage3"),
        ("stage3",   "stage3"),
        ("3",        "stage3"),
    ])
    def test_alias_resolves(self, alias: str, expected: str):
        from run_pipeline import _resolve_stage
        assert _resolve_stage(alias) == expected

    def test_invalid_alias_exits(self):
        from run_pipeline import _resolve_stage
        with pytest.raises(SystemExit) as exc_info:
            _resolve_stage("badstage")
        assert exc_info.value.code == 2

    def test_limit_nn_is_not_a_valid_stage(self):
        """limit-nn must NOT be an alias — NN is trained inside Stage 2."""
        from run_pipeline import _STAGE_ALIASES
        assert "limit-nn" not in _STAGE_ALIASES
        assert "limit_nn" not in _STAGE_ALIASES


# ─── Import smoke tests ────────────────────────────────────────────────────────


def test_run_all_imports_cleanly():
    """pipelines.run_all must import without error and expose required symbols."""
    import importlib
    mod = importlib.import_module("pipelines.run_all")
    assert hasattr(mod, "main"),                  "run_all missing main()"
    assert hasattr(mod, "run_all_pipeline"),       "run_all missing run_all_pipeline()"
    assert hasattr(mod, "print_pipeline_summary"), "run_all missing print_pipeline_summary()"


def test_run_pipeline_imports_cleanly():
    """run_pipeline.py must import without error and expose main."""
    import importlib
    mod = importlib.import_module("run_pipeline")
    assert hasattr(mod, "main")


# ─── print_pipeline_summary ───────────────────────────────────────────────────


class TestPrintPipelineSummary:

    def test_missing_reports_does_not_raise(self, tmp_path, capsys):
        """Summary must complete gracefully even if all report files are absent."""
        from pipelines.run_all import print_pipeline_summary
        empty_dir = tmp_path / "reports"
        empty_dir.mkdir()
        print_pipeline_summary(reports_dir=empty_dir)  # must not raise
        out = capsys.readouterr().out
        assert "not found" in out

    def test_partial_reports_does_not_raise(self, tmp_path, capsys):
        """Only stage1 report present — must still print without error."""
        from pipelines.run_all import print_pipeline_summary
        rpt_dir = tmp_path / "reports"
        rpt_dir.mkdir()
        _write_fake_s1_report(rpt_dir)
        print_pipeline_summary(reports_dir=rpt_dir)
        out = capsys.readouterr().out
        assert "random_forest" in out

    def test_summary_shows_best_models(self, tmp_path, capsys):
        """With all four reports present, summary must name each best model."""
        from pipelines.run_all import print_pipeline_summary
        rpt_dir = tmp_path / "reports"
        rpt_dir.mkdir()
        _write_fake_s1_report(rpt_dir)
        _write_fake_s2_report(rpt_dir)
        _write_fake_s3_report(rpt_dir)
        _write_fake_profit_report(rpt_dir)
        print_pipeline_summary(reports_dir=rpt_dir)
        out = capsys.readouterr().out
        assert "random_forest" in out
        assert "ensemble"      in out
        assert "linear_regression" in out
        assert "gradient_boosting" in out

    def test_summary_shows_neural_net_flag(self, tmp_path, capsys):
        """Stage 2 summary must confirm neural_net was included in the run."""
        from pipelines.run_all import print_pipeline_summary
        rpt_dir = tmp_path / "reports"
        rpt_dir.mkdir()
        _write_fake_s2_report(rpt_dir)
        print_pipeline_summary(reports_dir=rpt_dir)
        out = capsys.readouterr().out
        assert "yes" in out.lower() or "mlp" in out.lower() or "neural" in out.lower()

    def test_summary_mentions_profit_not_deployed(self, tmp_path, capsys):
        """PROFIT summary must clearly state it is not deployed."""
        from pipelines.run_all import print_pipeline_summary
        rpt_dir = tmp_path / "reports"
        rpt_dir.mkdir()
        _write_fake_profit_report(rpt_dir)
        print_pipeline_summary(reports_dir=rpt_dir)
        out = capsys.readouterr().out
        assert "NOT DEPLOYED" in out or "not deployed" in out.lower()

    def test_summary_reads_real_reports(self, capsys):
        """Integration: if real reports exist, summary must not raise."""
        real_reports = PROJECT_ROOT / "reports"
        if not real_reports.exists():
            pytest.skip("No real reports directory — skipping integration test")
        from pipelines.run_all import print_pipeline_summary
        print_pipeline_summary(reports_dir=real_reports)
        out = capsys.readouterr().out
        assert len(out) > 10, "Expected non-trivial summary output"


# ─── Dispatch unit tests (mocking stage pipelines) ────────────────────────────


class TestDispatch:

    def test_stage_all_calls_all_three_stages(self, tmp_path):
        """--stage all must call run_stage1, run_stage2, run_stage3."""
        with (
            patch("pipelines.run_stage1.run_stage1_pipeline", return_value={"stage": 1}) as m1,
            patch("pipelines.run_stage2.run_stage2_pipeline", return_value={"stage": 2}) as m2,
            patch("pipelines.run_stage3.run_stage3_pipeline", return_value={"stage": 3}) as m3,
        ):
            from pipelines.run_all import run_all_pipeline
            result = run_all_pipeline(output_dir=tmp_path)
        m1.assert_called_once()
        m2.assert_called_once()
        m3.assert_called_once()
        assert "stage1" in result
        assert "stage2" in result
        assert "stage3" in result

    def test_stage1_only_does_not_call_stage2_or_3(self, tmp_path):
        """--stage approval must call only run_stage1_pipeline."""
        with (
            patch("pipelines.run_stage1.run_stage1_pipeline", return_value={"stage": 1}) as m1,
            patch("pipelines.run_stage2.run_stage2_pipeline", return_value={"stage": 2}) as m2,
            patch("pipelines.run_stage3.run_stage3_pipeline", return_value={"stage": 3}) as m3,
        ):
            from run_pipeline import _run
            _run("stage1", data_path=None, output_dir=str(tmp_path), include_svm=True)
        m1.assert_called_once()
        m2.assert_not_called()
        m3.assert_not_called()

    def test_stage2_include_svm_flag_passed(self, tmp_path):
        """--no-svm must propagate include_svm=False to Stage 2."""
        with patch("pipelines.run_stage2.run_stage2_pipeline", return_value={"stage": 2}) as m2:
            from run_pipeline import _run
            _run("stage2", data_path=None, output_dir=str(tmp_path), include_svm=False)
        _, kwargs = m2.call_args
        assert kwargs.get("include_svm") is False or m2.call_args[1].get("include_svm") is False \
            or (m2.call_args[0] and False in m2.call_args[0])

    def test_no_model_logic_in_run_pipeline(self):
        """run_pipeline.py must not define or import any fit/train logic."""
        import ast
        src = RUN_PIPELINE.read_text(encoding="utf-8")
        tree = ast.parse(src)
        # Collect top-level imports (not inside functions)
        top_imports: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)) and isinstance(
                getattr(node, "col_offset", 1), int
            ) and node.col_offset == 0:
                if isinstance(node, ast.ImportFrom) and node.module:
                    top_imports.append(node.module)
        # sklearn, numpy, pandas must NOT be top-level imports in run_pipeline.py
        for forbidden in ("sklearn", "numpy", "pandas"):
            assert not any(forbidden in m for m in top_imports), (
                f"run_pipeline.py should not import {forbidden} at top level"
            )


# ─── End-to-end orchestration smoke test ──────────────────────────────────────


class TestOrchestrationEndToEnd:

    def test_run_all_pipeline_returns_three_keys(self, tmp_path):
        """run_all_pipeline on fixture data must return {stage1, stage2, stage3}."""
        from pipelines.run_all import run_all_pipeline
        result = run_all_pipeline(
            data_path=SAMPLE_CSV,
            output_dir=tmp_path,
            include_svm=False,
        )
        assert set(result.keys()) == {"stage1", "stage2", "stage3"}

    def test_run_all_writes_three_report_jsons(self, tmp_path):
        """Each stage must write its own report JSON."""
        from pipelines.run_all import run_all_pipeline
        run_all_pipeline(
            data_path=SAMPLE_CSV,
            output_dir=tmp_path,
            include_svm=False,
        )
        for n in (1, 2, 3):
            p = tmp_path / "reports" / f"stage{n}_report.json"
            assert p.exists(), f"Missing {p}"

    def test_run_all_summary_printed(self, tmp_path, capsys):
        """print_pipeline_summary after a full run must show all three stages."""
        from pipelines.run_all import print_pipeline_summary, run_all_pipeline
        run_all_pipeline(
            data_path=SAMPLE_CSV,
            output_dir=tmp_path,
            include_svm=False,
        )
        print_pipeline_summary(reports_dir=tmp_path / "reports")
        out = capsys.readouterr().out
        assert "STAGE 1" in out
        assert "STAGE 2" in out
        assert "STAGE 3" in out
        assert "PROFIT" in out


# ─── Fake report helpers ──────────────────────────────────────────────────────


def _write_fake_s1_report(reports_dir: Path) -> None:
    report = {
        "stage": 1,
        "best_model": "random_forest",
        "models": {
            "random_forest": {
                "val_roc_auc": 0.984,
                "test_roc_auc": 0.981,
                "test_f1": 0.953,
                "test_threshold": 0.40,
            }
        },
        "optimal_threshold": 0.40,
    }
    (reports_dir / "stage1_report.json").write_text(json.dumps(report))


def _write_fake_s2_report(reports_dir: Path) -> None:
    report = {
        "stage": 2,
        "best_model": "ensemble",
        "models": {
            "ensemble": {
                "val_macro_f1":    0.852,
                "test_macro_f1":   0.922,
                "test_weighted_f1": 0.965,
            },
            "neural_net": {
                "val_macro_f1": 0.737,
            },
        },
    }
    (reports_dir / "stage2_report.json").write_text(json.dumps(report))


def _write_fake_s3_report(reports_dir: Path) -> None:
    report = {
        "stage": 3,
        "best_model": "linear_regression",
        "models": {
            "linear_regression": {
                "val_rmse":  4.69,
                "test_rmse": 4.70,
                "test_r2":   0.9957,
            }
        },
    }
    (reports_dir / "stage3_report.json").write_text(json.dumps(report))


def _write_fake_profit_report(reports_dir: Path) -> None:
    report = {
        "stage": "3_profit",
        "best_model": "gradient_boosting",
        "models": {
            "gradient_boosting": {
                "val_rmse": 184.62,
            }
        },
    }
    (reports_dir / "stage3_profit_report.json").write_text(json.dumps(report))
