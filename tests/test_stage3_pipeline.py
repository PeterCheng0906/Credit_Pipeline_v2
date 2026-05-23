"""Tests for Stage 3 earnings / profitability training pipeline.

Covers:
  - Model factory contracts (return sklearn Pipeline, have predict method)
  - Stage 3 feature engineering (21 features, leakage prevention)
  - PROFIT target engineering
  - Preprocessor contract (Pipeline with StandardScaler)
  - Regression metrics computation
  - End-to-end pipeline smoke test on 35-row fixture
  - Model artifact round-trip (save → load → predict)
  - Report JSON structure
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.features.stage3_features import (
    ALL_FEATURES,
    build_stage3_features,
    engineer_profit_targets,
    get_stage3_feature_columns,
    get_stage3_preprocessor,
)

SAMPLE_CSV = Path(__file__).parent / "test_data" / "sample_credit.csv"


# ─── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def sample_raw_df() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_CSV)


@pytest.fixture(scope="module")
def stage3_Xy(sample_raw_df) -> tuple[pd.DataFrame, pd.Series]:
    X, y = build_stage3_features(sample_raw_df, target="EARN")
    return X, y


# ─── Model factory tests ───────────────────────────────────────────────────────


class TestStage3ModelFactories:

    @pytest.mark.parametrize("factory_module", [
        "src.models.stage3.linear",
        "src.models.stage3.ridge",
        "src.models.stage3.random_forest",
        "src.models.stage3.gradient_boosting",
        "src.models.stage3.elastic_net",
    ])
    def test_factory_returns_pipeline(self, factory_module):
        import importlib
        from sklearn.pipeline import Pipeline
        mod = importlib.import_module(factory_module)
        p = mod.build_pipeline(random_seed=0)
        assert isinstance(p, Pipeline)

    @pytest.mark.parametrize("factory_module", [
        "src.models.stage3.linear",
        "src.models.stage3.ridge",
        "src.models.stage3.random_forest",
        "src.models.stage3.gradient_boosting",
        "src.models.stage3.elastic_net",
    ])
    def test_pipeline_has_predict(self, factory_module):
        import importlib
        mod = importlib.import_module(factory_module)
        p = mod.build_pipeline(random_seed=0)
        assert hasattr(p, "predict")

    @pytest.mark.parametrize("factory_module", [
        "src.models.stage3.linear",
        "src.models.stage3.ridge",
        "src.models.stage3.random_forest",
        "src.models.stage3.gradient_boosting",
        "src.models.stage3.elastic_net",
    ])
    def test_pipeline_fits_and_predicts_continuous(self, factory_module, stage3_Xy):
        import importlib
        X, y = stage3_Xy
        mod = importlib.import_module(factory_module)
        p = mod.build_pipeline(random_seed=7)
        p.fit(X, y)

        preds = p.predict(X)
        assert preds.shape == (len(y),)
        assert np.issubdtype(preds.dtype, np.floating), "Regressor must output floats"
        assert not np.any(np.isnan(preds)), "Predictions must not contain NaN"

    def test_linear_regression_included_in_candidates(self):
        from pipelines.run_stage3 import _build_model_candidates
        from src.utils.config_loader import load_config
        cfg = load_config()
        candidates = _build_model_candidates(cfg, 42)
        assert "linear_regression" in candidates

    def test_ridge_included_in_candidates(self):
        from pipelines.run_stage3 import _build_model_candidates
        from src.utils.config_loader import load_config
        cfg = load_config()
        candidates = _build_model_candidates(cfg, 42)
        assert "ridge" in candidates

    def test_random_forest_included_in_candidates(self):
        from pipelines.run_stage3 import _build_model_candidates
        from src.utils.config_loader import load_config
        cfg = load_config()
        candidates = _build_model_candidates(cfg, 42)
        assert "random_forest" in candidates

    def test_gradient_boosting_included_in_candidates(self):
        from pipelines.run_stage3 import _build_model_candidates
        from src.utils.config_loader import load_config
        cfg = load_config()
        candidates = _build_model_candidates(cfg, 42)
        assert "gradient_boosting" in candidates


# ─── Feature engineering tests ────────────────────────────────────────────────


class TestStage3Features:

    def test_feature_matrix_shape(self, stage3_Xy):
        X, _ = stage3_Xy
        assert X.shape[1] == len(ALL_FEATURES), (
            f"Expected {len(ALL_FEATURES)} features, got {X.shape[1]}"
        )

    def test_feature_columns_match_expected(self, stage3_Xy):
        X, _ = stage3_Xy
        for col in get_stage3_feature_columns():
            assert col in X.columns, f"Expected feature '{col}' missing from Stage 3 X"

    def test_target_is_earn(self, stage3_Xy):
        _, y = stage3_Xy
        assert y.name == "EARN"

    def test_earn_values_are_numeric(self, stage3_Xy):
        _, y = stage3_Xy
        assert pd.api.types.is_numeric_dtype(y)
        assert y.notna().all()

    def test_only_accepted_applicants(self, sample_raw_df):
        """Stage 3 must include only rows where ACCEPT == 1."""
        X, y = build_stage3_features(sample_raw_df, target="EARN")
        n_approved = (sample_raw_df["ACCEPT"] == 1).sum()
        assert len(X) <= n_approved

    def test_earn_not_a_feature(self, stage3_Xy):
        X, _ = stage3_Xy
        assert "EARN" not in X.columns

    def test_accept_not_a_feature(self, stage3_Xy):
        X, _ = stage3_Xy
        assert "ACCEPT" not in X.columns

    def test_profit_not_a_feature(self, stage3_Xy):
        X, _ = stage3_Xy
        assert "PROFIT" not in X.columns

    def test_post_account_features_present(self, stage3_Xy):
        """Stage 3 X must include post-account features (LIMIT, DEL12, BK, BAL)."""
        X, _ = stage3_Xy
        for col in ("LIMIT", "DEL12", "BK", "BAL"):
            assert col in X.columns, f"Post-account feature '{col}' missing from Stage 3 X"

    def test_no_null_values_in_X(self, stage3_Xy):
        X, _ = stage3_Xy
        null_counts = X.isnull().sum()
        assert null_counts.sum() == 0, f"Null values found:\n{null_counts[null_counts > 0]}"

    def test_raw_dataframe_not_mutated(self, sample_raw_df):
        original_shape = sample_raw_df.shape
        original_cols  = list(sample_raw_df.columns)
        build_stage3_features(sample_raw_df, target="EARN")
        assert sample_raw_df.shape == original_shape
        assert list(sample_raw_df.columns) == original_cols

    def test_no_accepted_applicants_raises(self):
        df = pd.read_csv(SAMPLE_CSV)
        df_rejected = df[df["ACCEPT"] == 0].copy()
        with pytest.raises(ValueError, match="No accepted"):
            build_stage3_features(df_rejected, target="EARN")

    def test_invalid_target_raises(self, sample_raw_df):
        with pytest.raises(ValueError, match="target"):
            build_stage3_features(sample_raw_df, target="BAD_TARGET")


# ─── PROFIT target engineering ────────────────────────────────────────────────


class TestProfitTargetEngineering:

    def test_profit_column_added(self, sample_raw_df):
        approved = sample_raw_df[sample_raw_df["ACCEPT"] == 1].copy()
        result = engineer_profit_targets(approved)
        assert "PROFIT" in result.columns

    def test_profit_formula_correct(self):
        """PROFIT = EARN - BAL * BK."""
        df = pd.DataFrame({
            "EARN": [100.0, 200.0, 300.0],
            "BAL":  [50.0,   0.0,  80.0],
            "BK":   [1.0,    1.0,   0.0],
        })
        result = engineer_profit_targets(df)
        expected = pd.Series([50.0, 200.0, 300.0])
        np.testing.assert_array_almost_equal(result["PROFIT"].values, expected.values)

    def test_profit_nan_bal_treated_as_zero(self):
        df = pd.DataFrame({
            "EARN": [100.0],
            "BAL":  [np.nan],
            "BK":   [1.0],
        })
        result = engineer_profit_targets(df)
        assert result["PROFIT"].iloc[0] == pytest.approx(100.0)

    def test_profit_nan_bk_treated_as_zero(self):
        df = pd.DataFrame({
            "EARN": [100.0],
            "BAL":  [50.0],
            "BK":   [np.nan],
        })
        result = engineer_profit_targets(df)
        assert result["PROFIT"].iloc[0] == pytest.approx(100.0)

    def test_profit_original_df_not_mutated(self, sample_raw_df):
        approved = sample_raw_df[sample_raw_df["ACCEPT"] == 1].copy()
        original_shape = approved.shape
        engineer_profit_targets(approved)
        assert approved.shape == original_shape

    def test_profit_target_build(self, sample_raw_df):
        X, y = build_stage3_features(sample_raw_df, target="PROFIT")
        assert y.name == "PROFIT"
        assert pd.api.types.is_numeric_dtype(y)
        assert y.notna().all()

    def test_profit_missing_column_raises(self):
        df = pd.DataFrame({"EARN": [1.0], "BAL": [1.0]})  # missing BK
        with pytest.raises(ValueError, match="BK"):
            engineer_profit_targets(df)


# ─── Preprocessor tests ───────────────────────────────────────────────────────


class TestStage3Preprocessor:

    def test_preprocessor_returns_pipeline(self):
        from sklearn.pipeline import Pipeline
        pp = get_stage3_preprocessor()
        assert isinstance(pp, Pipeline)

    def test_preprocessor_has_scaler(self):
        from sklearn.preprocessing import StandardScaler
        pp = get_stage3_preprocessor()
        assert isinstance(pp.named_steps.get("scaler"), StandardScaler)

    def test_preprocessor_transforms_shape(self, stage3_Xy):
        X, _ = stage3_Xy
        pp = get_stage3_preprocessor()
        X_scaled = pp.fit_transform(X)
        assert X_scaled.shape == X.shape


# ─── Regression metrics tests ─────────────────────────────────────────────────


class TestRegressionMetrics:

    def test_perfect_prediction_rmse_zero(self):
        from src.evaluation.regression_metrics import regression_metrics
        y = np.array([1.0, 2.0, 3.0])
        m = regression_metrics(y, y)
        assert m["rmse"] == pytest.approx(0.0, abs=1e-9)
        assert m["mae"]  == pytest.approx(0.0, abs=1e-9)
        assert m["r2"]   == pytest.approx(1.0, abs=1e-9)

    def test_metrics_keys(self):
        from src.evaluation.regression_metrics import regression_metrics
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 1.9, 3.2])
        m = regression_metrics(y_true, y_pred, model_name="test")
        for key in ("mae", "rmse", "r2", "mean_residual", "model_name"):
            assert key in m, f"Missing key: {key}"
        assert m["model_name"] == "test"

    def test_rmse_positive(self):
        from src.evaluation.regression_metrics import regression_metrics
        y_true = np.array([10.0, 20.0, 30.0])
        y_pred = np.array([12.0, 18.0, 33.0])
        m = regression_metrics(y_true, y_pred)
        assert m["rmse"] > 0

    def test_residual_diagnostics_keys(self):
        from src.evaluation.regression_metrics import compute_residual_diagnostics
        y = np.array([1.0, 2.0, 3.0, 4.0])
        d = compute_residual_diagnostics(y, y + 0.1)
        assert "residual_std"  in d
        assert "mean_residual" in d

    def test_actual_vs_predicted_plot_created(self, tmp_path):
        from src.evaluation.regression_metrics import save_actual_vs_predicted_plot
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        out = tmp_path / "avp.png"
        save_actual_vs_predicted_plot(y, y + 0.5, output_path=out, title="Test")
        assert out.exists() and out.stat().st_size > 0

    def test_residuals_plot_created(self, tmp_path):
        from src.evaluation.regression_metrics import save_residuals_plot
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        out = tmp_path / "res.png"
        save_residuals_plot(y, y + 0.5, output_path=out, title="Test")
        assert out.exists() and out.stat().st_size > 0


# ─── End-to-end pipeline smoke test ───────────────────────────────────────────


class TestStage3PipelineEndToEnd:

    def test_pipeline_returns_report_dict(self, tmp_path):
        from pipelines.run_stage3 import run_stage3_pipeline
        report = run_stage3_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        assert isinstance(report, dict)

    def test_report_required_keys(self, tmp_path):
        from pipelines.run_stage3 import run_stage3_pipeline
        report = run_stage3_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        for key in ("stage", "best_model", "models", "feature_list", "data_shape"):
            assert key in report, f"Missing key '{key}'"

    def test_report_stage_is_3(self, tmp_path):
        from pipelines.run_stage3 import run_stage3_pipeline
        report = run_stage3_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        assert report["stage"] == 3

    def test_best_model_key_in_models(self, tmp_path):
        from pipelines.run_stage3 import run_stage3_pipeline
        report = run_stage3_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        assert report["best_model"] in report["models"]

    def test_at_least_four_model_pkls(self, tmp_path):
        from pipelines.run_stage3 import run_stage3_pipeline
        run_stage3_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        pkls = list((tmp_path / "models" / "stage3").glob("*.pkl"))
        assert len(pkls) >= 4

    def test_best_model_pkl_exists(self, tmp_path):
        from pipelines.run_stage3 import run_stage3_pipeline
        run_stage3_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        assert (tmp_path / "models" / "stage3" / "best_model.pkl").exists()

    def test_actual_vs_predicted_png_created(self, tmp_path):
        from pipelines.run_stage3 import run_stage3_pipeline
        run_stage3_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        fig = tmp_path / "reports" / "figures" / "stage3_actual_vs_predicted.png"
        assert fig.exists() and fig.stat().st_size > 0

    def test_residuals_png_created(self, tmp_path):
        from pipelines.run_stage3 import run_stage3_pipeline
        run_stage3_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        fig = tmp_path / "reports" / "figures" / "stage3_residuals.png"
        assert fig.exists() and fig.stat().st_size > 0

    def test_model_comparison_png_created(self, tmp_path):
        from pipelines.run_stage3 import run_stage3_pipeline
        run_stage3_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        fig = tmp_path / "reports" / "figures" / "stage3_model_comparison.png"
        assert fig.exists() and fig.stat().st_size > 0

    def test_stage3_metrics_csv_created(self, tmp_path):
        from pipelines.run_stage3 import run_stage3_pipeline
        run_stage3_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        csv = tmp_path / "reports" / "tables" / "stage3_metrics.csv"
        assert csv.exists() and csv.stat().st_size > 0

    def test_report_json_written(self, tmp_path):
        from pipelines.run_stage3 import run_stage3_pipeline
        run_stage3_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        rpt = tmp_path / "reports" / "stage3_report.json"
        assert rpt.exists() and rpt.stat().st_size > 0

    def test_splits_csv_written(self, tmp_path):
        from pipelines.run_stage3 import run_stage3_pipeline
        run_stage3_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        for split in ("train", "val", "test"):
            p = tmp_path / "splits" / f"stage3_{split}.csv"
            assert p.exists(), f"Missing split file: {p}"

    def test_profit_report_json_written(self, tmp_path):
        from pipelines.run_stage3 import run_stage3_pipeline
        run_stage3_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        rpt = tmp_path / "reports" / "stage3_profit_report.json"
        assert rpt.exists() and rpt.stat().st_size > 0

    def test_profit_metrics_csv_written(self, tmp_path):
        from pipelines.run_stage3 import run_stage3_pipeline
        run_stage3_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path)
        csv = tmp_path / "reports" / "tables" / "stage3_profit_metrics.csv"
        assert csv.exists() and csv.stat().st_size > 0


# ─── Model artifact round-trip ─────────────────────────────────────────────────


class TestStage3ArtifactRoundTrip:

    def test_save_load_predict(self, tmp_path, stage3_Xy):
        from src.artifacts.model_io import load_model, save_model
        from src.models.stage3.random_forest import build_pipeline

        X, y = stage3_Xy
        p = build_pipeline(random_seed=0)
        p.fit(X, y)

        path = tmp_path / "stage3_rf_test.pkl"
        save_model(p, path, metadata={"model_name": "rf_test", "target": "EARN"})
        assert path.exists()

        loaded = load_model(path)
        np.testing.assert_array_almost_equal(p.predict(X), loaded.predict(X))


# ─── Import smoke test ─────────────────────────────────────────────────────────


def test_run_stage3_imports_cleanly():
    import importlib
    mod = importlib.import_module("pipelines.run_stage3")
    assert hasattr(mod, "main")
    assert hasattr(mod, "run_stage3_pipeline")
