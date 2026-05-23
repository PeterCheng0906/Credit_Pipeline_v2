"""Tests for Stage 2 credit limit tier training pipeline.

Covers:
  - Model factory contracts (return sklearn Pipeline, have predict_proba)
  - Leakage prevention (forbidden columns absent from Stage 2 X)
  - Resampler contract (split-before-resample; val/test unchanged)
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

from src.features.stage2_features import (
    FORBIDDEN_COLUMNS,
    build_stage2_features,
    encode_limit_target,
    get_stage2_feature_columns,
)

SAMPLE_CSV = Path(__file__).parent / "test_data" / "sample_credit.csv"


# ─── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def sample_raw_df() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_CSV)


@pytest.fixture(scope="module")
def stage2_Xy(sample_raw_df) -> tuple[pd.DataFrame, pd.Series]:
    X, y_raw = build_stage2_features(sample_raw_df)
    y = encode_limit_target(y_raw.astype(int))
    return X, y


# ─── Model factory tests ───────────────────────────────────────────────────────


class TestStage2ModelFactories:

    @pytest.mark.parametrize("factory_module", [
        "src.models.stage2.multinomial_lr",
        "src.models.stage2.random_forest",
        "src.models.stage2.gradient_boosting",
        "src.models.stage2.neural_net",
        "src.models.stage2.ensemble",
        "src.models.stage2.svm",
    ])
    def test_factory_returns_pipeline(self, factory_module):
        import importlib
        from sklearn.pipeline import Pipeline
        mod = importlib.import_module(factory_module)
        p = mod.build_pipeline(random_seed=0)
        assert isinstance(p, Pipeline)

    @pytest.mark.parametrize("factory_module", [
        "src.models.stage2.multinomial_lr",
        "src.models.stage2.random_forest",
        "src.models.stage2.gradient_boosting",
        "src.models.stage2.neural_net",
        "src.models.stage2.ensemble",
        "src.models.stage2.svm",
    ])
    def test_pipeline_has_predict_proba(self, factory_module):
        import importlib
        mod = importlib.import_module(factory_module)
        p = mod.build_pipeline(random_seed=0)
        assert hasattr(p, "predict_proba")

    @pytest.mark.parametrize("factory_module", [
        "src.models.stage2.multinomial_lr",
        "src.models.stage2.random_forest",
        "src.models.stage2.gradient_boosting",
        "src.models.stage2.neural_net",
        "src.models.stage2.ensemble",
    ])
    def test_pipeline_fits_and_predicts_multiclass(self, factory_module, stage2_Xy):
        import importlib
        X, y = stage2_Xy
        mod = importlib.import_module(factory_module)
        p = mod.build_pipeline(random_seed=7)
        p.fit(X, y)

        preds  = p.predict(X)
        probas = p.predict_proba(X)

        assert preds.shape == (len(y),)
        assert set(preds).issubset({"L1000", "L5000", "L10000"})
        assert probas.shape == (len(y), 3)
        assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-6)

    def test_neural_net_included_in_candidates(self):
        """MLP neural net must be part of the Stage 2 candidate set."""
        from pipelines.run_stage2 import _build_model_candidates
        from src.utils.config_loader import load_config
        cfg = load_config()
        candidates = _build_model_candidates(cfg, 42, include_svm=False)
        assert "neural_net" in candidates

    def test_gradient_boosting_included_in_candidates(self):
        from pipelines.run_stage2 import _build_model_candidates
        from src.utils.config_loader import load_config
        cfg = load_config()
        candidates = _build_model_candidates(cfg, 42, include_svm=False)
        assert "gradient_boosting" in candidates

    def test_ensemble_included_in_candidates(self):
        from pipelines.run_stage2 import _build_model_candidates
        from src.utils.config_loader import load_config
        cfg = load_config()
        candidates = _build_model_candidates(cfg, 42, include_svm=False)
        assert "ensemble" in candidates


# ─── Leakage prevention ────────────────────────────────────────────────────────


class TestStage2LeakagePrevention:

    def test_forbidden_columns_absent_from_X(self, stage2_Xy):
        X, _ = stage2_Xy
        for col in FORBIDDEN_COLUMNS:
            assert col not in X.columns, f"Leakage: '{col}' in Stage 2 X"

    def test_limit_not_a_feature(self, stage2_Xy):
        X, _ = stage2_Xy
        assert "LIMIT" not in X.columns

    def test_accept_not_a_feature(self, stage2_Xy):
        X, _ = stage2_Xy
        assert "ACCEPT" not in X.columns

    def test_y_name_is_limit(self, sample_raw_df):
        _, y_raw = build_stage2_features(sample_raw_df)
        assert y_raw.name == "LIMIT"

    def test_y_values_are_valid_limit_tiers(self, sample_raw_df):
        _, y_raw = build_stage2_features(sample_raw_df)
        assert set(y_raw.dropna().unique()).issubset({1000.0, 5000.0, 10000.0})

    def test_encoded_y_is_string_labels(self, stage2_Xy):
        _, y = stage2_Xy
        assert set(y.unique()).issubset({"L1000", "L5000", "L10000"})

    def test_all_expected_features_present(self, stage2_Xy):
        X, _ = stage2_Xy
        for col in get_stage2_feature_columns():
            assert col in X.columns

    def test_raw_dataframe_not_mutated(self, sample_raw_df):
        original_shape = sample_raw_df.shape
        original_cols  = list(sample_raw_df.columns)
        build_stage2_features(sample_raw_df)
        assert sample_raw_df.shape == original_shape
        assert list(sample_raw_df.columns) == original_cols

    def test_no_approved_applicants_raises(self):
        df = pd.read_csv(SAMPLE_CSV)
        df_rejected = df[df["ACCEPT"] == 0].copy()
        with pytest.raises(ValueError, match="No approved"):
            build_stage2_features(df_rejected)


# ─── Resampler tests ───────────────────────────────────────────────────────────


class TestResampler:

    def test_resampling_balances_classes(self):
        from src.training.resampler import oversample_training_set
        X = pd.DataFrame(np.ones((10, 3)), columns=["a", "b", "c"])
        X.iloc[6:, :] *= 2   # class distinction
        y = pd.Series(["A"] * 6 + ["B"] * 3 + ["C"] * 1)

        X_res, y_res = oversample_training_set(X, y, random_seed=0)
        counts = pd.Series(np.asarray(y_res)).value_counts()
        assert counts.min() == counts.max(), "All classes must be equally represented"

    def test_resampler_preserves_dataframe_columns(self):
        from src.training.resampler import oversample_training_set
        X = pd.DataFrame({"feat1": [1, 2, 3, 4], "feat2": [5, 6, 7, 8]})
        y = pd.Series(["A", "A", "B", "B"])
        X_res, _ = oversample_training_set(X, y, random_seed=0)
        assert isinstance(X_res, pd.DataFrame)
        assert list(X_res.columns) == ["feat1", "feat2"]

    def test_resampler_preserves_series_name(self):
        from src.training.resampler import oversample_training_set
        X = pd.DataFrame({"f": range(6)})
        y = pd.Series(["A"] * 4 + ["B"] * 2, name="target")
        _, y_res = oversample_training_set(X, y, random_seed=0)
        assert isinstance(y_res, pd.Series)
        assert y_res.name == "target"

    def test_majority_class_unchanged(self):
        from src.training.resampler import oversample_training_set
        X = np.zeros((100, 2))
        y = np.array(["big"] * 90 + ["small"] * 10)
        _, y_res = oversample_training_set(X, y, random_seed=0)
        counts = dict(zip(*np.unique(y_res, return_counts=True)))
        # Majority class count must stay at 90
        assert counts["big"] == 90

    def test_val_test_untouched_after_split(self):
        """Resampler contract: only X_train changes; val/test distributions
        must be identical to what came from the splitter."""
        from src.data.splitter import train_val_test_split_df
        from src.training.resampler import oversample_training_set

        df = pd.read_csv(SAMPLE_CSV)
        X, y_raw = build_stage2_features(df)
        y = encode_limit_target(y_raw.astype(int))

        df_s2 = X.copy(); df_s2["LIMIT"] = y.values
        train_df, val_df, test_df = train_val_test_split_df(
            df_s2, target_col="LIMIT", stratify=True, random_seed=42
        )
        feat_cols = get_stage2_feature_columns()

        val_dist_before  = dict(val_df["LIMIT"].value_counts())
        test_dist_before = dict(test_df["LIMIT"].value_counts())

        # Resample only training data
        oversample_training_set(train_df[feat_cols], train_df["LIMIT"], random_seed=0)

        # Val and test distributions must be unchanged
        assert dict(val_df["LIMIT"].value_counts())  == val_dist_before
        assert dict(test_df["LIMIT"].value_counts()) == test_dist_before


# ─── End-to-end pipeline smoke test ───────────────────────────────────────────


class TestStage2PipelineEndToEnd:

    def test_pipeline_returns_report_dict(self, tmp_path):
        from pipelines.run_stage2 import run_stage2_pipeline
        report = run_stage2_pipeline(
            data_path=SAMPLE_CSV, output_dir=tmp_path, include_svm=False
        )
        assert isinstance(report, dict)

    def test_report_required_keys(self, tmp_path):
        from pipelines.run_stage2 import run_stage2_pipeline
        report = run_stage2_pipeline(
            data_path=SAMPLE_CSV, output_dir=tmp_path, include_svm=False
        )
        for key in ("stage", "best_model", "models", "feature_list",
                    "orig_train_dist", "data_shape"):
            assert key in report, f"Missing key '{key}'"

    def test_report_stage_is_2(self, tmp_path):
        from pipelines.run_stage2 import run_stage2_pipeline
        report = run_stage2_pipeline(
            data_path=SAMPLE_CSV, output_dir=tmp_path, include_svm=False
        )
        assert report["stage"] == 2

    def test_best_model_key_in_models(self, tmp_path):
        from pipelines.run_stage2 import run_stage2_pipeline
        report = run_stage2_pipeline(
            data_path=SAMPLE_CSV, output_dir=tmp_path, include_svm=False
        )
        assert report["best_model"] in report["models"]

    def test_at_least_four_model_pkls(self, tmp_path):
        from pipelines.run_stage2 import run_stage2_pipeline
        run_stage2_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path, include_svm=False)
        pkls = list((tmp_path / "models" / "stage2").glob("*.pkl"))
        assert len(pkls) >= 4

    def test_best_model_pkl_exists(self, tmp_path):
        from pipelines.run_stage2 import run_stage2_pipeline
        run_stage2_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path, include_svm=False)
        assert (tmp_path / "models" / "stage2" / "best_model.pkl").exists()

    def test_confusion_png_created(self, tmp_path):
        from pipelines.run_stage2 import run_stage2_pipeline
        run_stage2_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path, include_svm=False)
        fig = tmp_path / "reports" / "figures" / "stage2_confusion.png"
        assert fig.exists() and fig.stat().st_size > 0

    def test_model_comparison_png_created(self, tmp_path):
        from pipelines.run_stage2 import run_stage2_pipeline
        run_stage2_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path, include_svm=False)
        fig = tmp_path / "reports" / "figures" / "stage2_model_comparison.png"
        assert fig.exists() and fig.stat().st_size > 0

    def test_stage2_metrics_csv_created(self, tmp_path):
        from pipelines.run_stage2 import run_stage2_pipeline
        run_stage2_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path, include_svm=False)
        csv = tmp_path / "reports" / "tables" / "stage2_metrics.csv"
        assert csv.exists() and csv.stat().st_size > 0

    def test_report_json_written(self, tmp_path):
        from pipelines.run_stage2 import run_stage2_pipeline
        run_stage2_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path, include_svm=False)
        rpt = tmp_path / "reports" / "stage2_report.json"
        assert rpt.exists() and rpt.stat().st_size > 0

    def test_splits_csv_written(self, tmp_path):
        from pipelines.run_stage2 import run_stage2_pipeline
        run_stage2_pipeline(data_path=SAMPLE_CSV, output_dir=tmp_path, include_svm=False)
        for split in ("train", "val", "test"):
            p = tmp_path / "splits" / f"stage2_{split}.csv"
            assert p.exists(), f"Missing split file: {p}"


# ─── Model artifact round-trip ─────────────────────────────────────────────────


class TestStage2ArtifactRoundTrip:

    def test_save_load_predict(self, tmp_path, stage2_Xy):
        from src.artifacts.model_io import load_model, save_model
        from src.models.stage2.random_forest import build_pipeline

        X, y = stage2_Xy
        p = build_pipeline(random_seed=0)
        p.fit(X, y)

        path = tmp_path / "stage2_rf_test.pkl"
        save_model(p, path, metadata={"model_name": "rf_test"})
        assert path.exists()

        loaded = load_model(path)
        np.testing.assert_array_equal(p.predict(X), loaded.predict(X))


# ─── Import smoke test ─────────────────────────────────────────────────────────


def test_run_stage2_imports_cleanly():
    import importlib
    mod = importlib.import_module("pipelines.run_stage2")
    assert hasattr(mod, "main")
    assert hasattr(mod, "run_stage2_pipeline")
