"""Tests for Stage 1 approval model training pipeline.

Covers:
  - Model factory contracts (return sklearn Pipeline, have predict_proba)
  - Leakage prevention (forbidden columns absent from X)
  - End-to-end pipeline run on the 35-row test fixture (smoke test)
  - Model artifact round-trip (save → load → predict)
  - Report JSON structure
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.features.stage1_features import (
    FORBIDDEN_COLUMNS,
    build_stage1_features,
    get_stage1_feature_columns,
)

# ─── Fixtures ─────────────────────────────────────────────────────────────────

SAMPLE_CSV = Path(__file__).parent / "test_data" / "sample_credit.csv"


@pytest.fixture(scope="module")
def sample_raw_df() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_CSV)


@pytest.fixture(scope="module")
def stage1_Xy(sample_raw_df) -> tuple[pd.DataFrame, pd.Series]:
    return build_stage1_features(sample_raw_df)


# ─── Model factory tests ───────────────────────────────────────────────────────


class TestModelFactories:
    """Each factory must return a fitted-able sklearn Pipeline."""

    @pytest.mark.parametrize("factory_module,factory_name", [
        ("src.models.stage1.logistic",          "build_pipeline"),
        ("src.models.stage1.decision_tree",     "build_pipeline"),
        ("src.models.stage1.random_forest",     "build_pipeline"),
        ("src.models.stage1.gradient_boosting", "build_pipeline"),
    ])
    def test_factory_returns_pipeline(self, factory_module, factory_name):
        import importlib
        mod = importlib.import_module(factory_module)
        build = getattr(mod, factory_name)
        pipeline = build(random_seed=42)
        from sklearn.pipeline import Pipeline
        assert isinstance(pipeline, Pipeline)

    @pytest.mark.parametrize("factory_module", [
        "src.models.stage1.logistic",
        "src.models.stage1.decision_tree",
        "src.models.stage1.random_forest",
        "src.models.stage1.gradient_boosting",
    ])
    def test_pipeline_has_required_methods(self, factory_module):
        import importlib
        pipeline = importlib.import_module(factory_module).build_pipeline(random_seed=0)
        assert hasattr(pipeline, "fit"),            "Pipeline must have .fit()"
        assert hasattr(pipeline, "predict"),        "Pipeline must have .predict()"
        assert hasattr(pipeline, "predict_proba"), "Pipeline must have .predict_proba()"

    @pytest.mark.parametrize("factory_module", [
        "src.models.stage1.logistic",
        "src.models.stage1.decision_tree",
        "src.models.stage1.random_forest",
        "src.models.stage1.gradient_boosting",
    ])
    def test_pipeline_fits_and_predicts(self, factory_module, stage1_Xy):
        import importlib
        X, y = stage1_Xy
        pipeline = importlib.import_module(factory_module).build_pipeline(random_seed=7)
        pipeline.fit(X, y)

        preds = pipeline.predict(X)
        assert preds.shape == (len(y),), "predict() shape mismatch"
        assert set(preds).issubset({0, 1}), "Binary predictions must be 0 or 1"

        probas = pipeline.predict_proba(X)
        assert probas.shape == (len(y), 2), "predict_proba() must return (n, 2)"
        assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-6), \
            "Row probabilities must sum to 1"


# ─── Leakage prevention tests ─────────────────────────────────────────────────


class TestLeakagePrevention:
    """Forbidden post-account variables must never appear in Stage 1 X."""

    def test_forbidden_columns_absent_from_X(self, stage1_Xy):
        X, _ = stage1_Xy
        for col in FORBIDDEN_COLUMNS:
            assert col not in X.columns, \
                f"Leakage: forbidden column '{col}' found in Stage 1 X"

    def test_all_feature_columns_present(self, stage1_Xy):
        X, _ = stage1_Xy
        for col in get_stage1_feature_columns():
            assert col in X.columns, f"Expected feature '{col}' missing from X"

    def test_target_not_in_X(self, stage1_Xy):
        X, _ = stage1_Xy
        assert "ACCEPT" not in X.columns, "Target column ACCEPT must not be in X"

    def test_y_name_is_accept(self, stage1_Xy):
        _, y = stage1_Xy
        assert y.name == "ACCEPT"

    def test_raw_dataframe_not_mutated(self, sample_raw_df):
        original_cols = list(sample_raw_df.columns)
        original_shape = sample_raw_df.shape
        build_stage1_features(sample_raw_df)
        assert list(sample_raw_df.columns) == original_cols
        assert sample_raw_df.shape == original_shape


# ─── Threshold tuner tests ─────────────────────────────────────────────────────


class TestThresholdTuner:
    def test_sweep_returns_expected_keys(self):
        from src.training.threshold_tuner import sweep_thresholds
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 2, 50)
        y_prob = rng.random(50)
        result = sweep_thresholds(y_true, y_prob)
        for key in ("thresholds", "precision", "recall", "f1", "optimal_threshold"):
            assert key in result, f"Missing key '{key}' in sweep_thresholds result"

    def test_optimal_threshold_in_valid_range(self):
        from src.training.threshold_tuner import select_optimal_threshold
        rng = np.random.default_rng(1)
        y_true = rng.integers(0, 2, 80)
        y_prob = rng.random(80)
        t = select_optimal_threshold(y_true, y_prob)
        assert 0.10 <= t <= 0.90

    def test_perfect_predictions_threshold(self):
        from src.training.threshold_tuner import select_optimal_threshold
        y_true = np.array([0, 0, 0, 1, 1, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.15, 0.9, 0.85, 0.95, 0.8, 0.92])
        t = select_optimal_threshold(y_true, y_prob)
        # Perfect separation — any threshold between 0.2 and 0.8 is optimal
        assert 0.10 <= t <= 0.90

    def test_threshold_curve_saved(self, tmp_path):
        from src.training.threshold_tuner import select_optimal_threshold
        rng = np.random.default_rng(2)
        save_path = tmp_path / "threshold_curve.png"
        select_optimal_threshold(
            rng.integers(0, 2, 60),
            rng.random(60),
            save_path=save_path,
        )
        assert save_path.exists() and save_path.stat().st_size > 0

    def test_invalid_metric_raises(self):
        from src.training.threshold_tuner import sweep_thresholds
        with pytest.raises(ValueError, match="metric"):
            sweep_thresholds(np.array([0, 1]), np.array([0.3, 0.7]), metric="invalid")


# ─── End-to-end pipeline smoke test ───────────────────────────────────────────


class TestStage1PipelineEndToEnd:
    """Run the full pipeline on the 35-row fixture. Must complete without error."""

    def test_pipeline_runs_and_returns_report(self, tmp_path):
        from pipelines.run_stage1 import run_stage1_pipeline
        report = run_stage1_pipeline(
            data_path=SAMPLE_CSV,
            output_dir=tmp_path,
        )
        assert isinstance(report, dict)

    def test_report_has_required_keys(self, tmp_path):
        from pipelines.run_stage1 import run_stage1_pipeline
        report = run_stage1_pipeline(
            data_path=SAMPLE_CSV,
            output_dir=tmp_path,
        )
        for key in ("stage", "best_model", "models", "feature_list",
                    "optimal_threshold", "data_shape"):
            assert key in report, f"Missing key '{key}' in stage1 report"

    def test_report_stage_is_1(self, tmp_path):
        from pipelines.run_stage1 import run_stage1_pipeline
        report = run_stage1_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        assert report["stage"] == 1

    def test_best_model_is_recognised_name(self, tmp_path):
        from pipelines.run_stage1 import run_stage1_pipeline
        report = run_stage1_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        assert report["best_model"] in report["models"]

    def test_model_pkl_files_created(self, tmp_path):
        from pipelines.run_stage1 import run_stage1_pipeline
        run_stage1_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        stage1_dir = tmp_path / "models" / "stage1"
        pkl_files = list(stage1_dir.glob("*.pkl"))
        assert len(pkl_files) >= 4, "At least 4 model .pkl files expected"

    def test_best_model_pkl_exists(self, tmp_path):
        from pipelines.run_stage1 import run_stage1_pipeline
        run_stage1_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        best_pkl = tmp_path / "models" / "stage1" / "best_model.pkl"
        assert best_pkl.exists()

    def test_report_json_written_to_disk(self, tmp_path):
        from pipelines.run_stage1 import run_stage1_pipeline
        run_stage1_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        report_path = tmp_path / "reports" / "stage1_report.json"
        assert report_path.exists() and report_path.stat().st_size > 0

    def test_metrics_csv_written(self, tmp_path):
        from pipelines.run_stage1 import run_stage1_pipeline
        run_stage1_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        csv_path = tmp_path / "reports" / "tables" / "stage1_metrics.csv"
        assert csv_path.exists() and csv_path.stat().st_size > 0

    def test_confusion_png_created(self, tmp_path):
        from pipelines.run_stage1 import run_stage1_pipeline
        run_stage1_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        fig_path = tmp_path / "reports" / "figures" / "stage1_confusion.png"
        assert fig_path.exists() and fig_path.stat().st_size > 0

    def test_splits_csv_created(self, tmp_path):
        from pipelines.run_stage1 import run_stage1_pipeline
        run_stage1_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        for split in ("train", "val", "test"):
            path = tmp_path / "splits" / f"stage1_{split}.csv"
            assert path.exists(), f"Split file missing: {path}"


# ─── Model save/load round-trip ───────────────────────────────────────────────


class TestModelArtifactRoundTrip:
    def test_saved_model_loads_and_predicts(self, tmp_path, stage1_Xy):
        from src.artifacts.model_io import load_model, save_model
        from src.models.stage1.random_forest import build_pipeline

        X, y = stage1_Xy
        pipeline = build_pipeline(random_seed=0)
        pipeline.fit(X, y)

        pkl_path = tmp_path / "stage1" / "rf_test.pkl"
        save_model(pipeline, pkl_path, metadata={"model_name": "test_rf"})
        assert pkl_path.exists()

        loaded = load_model(pkl_path)
        preds_original = pipeline.predict(X)
        preds_loaded   = loaded.predict(X)
        np.testing.assert_array_equal(preds_original, preds_loaded)

    def test_loaded_model_predict_proba_matches(self, tmp_path, stage1_Xy):
        from src.artifacts.model_io import load_model, save_model
        from src.models.stage1.logistic import build_pipeline

        X, y = stage1_Xy
        pipeline = build_pipeline(random_seed=0)
        pipeline.fit(X, y)

        pkl_path = tmp_path / "lr_round_trip.pkl"
        save_model(pipeline, pkl_path)
        loaded = load_model(pkl_path)
        np.testing.assert_allclose(
            pipeline.predict_proba(X),
            loaded.predict_proba(X),
        )


# ─── Import smoke test ────────────────────────────────────────────────────────


def test_run_stage1_imports_cleanly():
    """Importing the module must not execute any training or I/O."""
    import importlib
    mod = importlib.import_module("pipelines.run_stage1")
    assert hasattr(mod, "main")
    assert hasattr(mod, "run_stage1_pipeline")
