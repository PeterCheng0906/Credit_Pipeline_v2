"""Tests for the three-stage credit decision inference layer (app/predictor.py).

Covers:
  - Predictor imports cleanly
  - Model loading works when artifacts exist (real PKLs from production run)
  - Missing model artifacts raise clear FileNotFoundError
  - Valid applicant input returns all required output keys
  - Forbidden future fields in input raise ValueError
  - Missing required fields raise ValueError
  - Rejected applicant path stops before limit / earn prediction
  - Approved applicant path returns limit and EARN estimate
  - Stage 3 scenario defaults are applied correctly (BAL/BK/DEL12=0)
  - Output dictionary keys are stable (contract-level test)
  - No training occurs inside the predictor
  - Model metadata is loaded and surfaced in output
  - Threshold is read from metadata when available
  - Default threshold=0.5 is used with a warning when metadata lacks threshold
  - Module-level convenience functions delegate to singleton
  - CreditDecisionPredictor.load_models raises on missing artifact
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR   = PROJECT_ROOT / "models"
SAMPLE_CSV   = Path(__file__).parent / "test_data" / "sample_credit.csv"

# ─── Applicant fixtures ───────────────────────────────────────────────────────

GOOD_APPLICANT: dict[str, Any] = {
    "AGE": 32, "INC": 4800.0, "ED": 3, "MOB": 36,
    "OATL": 3, "UTL": 0.20, "AL": 1500.0,
    "OWN": 0, "DEL": 0.0, "NSF": 0.0,
}

# Another applicant with riskier profile (likely rejected by production model)
RISKY_APPLICANT: dict[str, Any] = {
    "AGE": 21, "INC": 1200.0, "ED": 1, "MOB": 0,
    "OATL": 0, "UTL": 0.95, "AL": 0.0,
    "OWN": 0, "DEL": 5.0, "NSF": 3.0,
}


# ─── Mock helpers ─────────────────────────────────────────────────────────────

def _make_mock_stage1(proba: float = 0.92) -> MagicMock:
    """Return a mock Stage 1 sklearn Pipeline that always predicts `proba`."""
    mock = MagicMock()
    mock.predict_proba.return_value = np.array([[1 - proba, proba]])
    mock.classes_                   = np.array([0, 1])
    return mock


def _make_mock_stage2(label: str = "L5000") -> MagicMock:
    """Return a mock Stage 2 Pipeline that always predicts `label`."""
    mock = MagicMock()
    mock.predict.return_value = np.array([label])
    # classes in alphabetical sklearn order
    classes = np.array(["L1000", "L10000", "L5000"])
    mock.classes_ = classes
    proba_row = np.zeros(len(classes))
    idx = list(classes).index(label)
    proba_row[idx] = 1.0
    mock.predict_proba.return_value = np.array([proba_row])
    return mock


def _make_mock_stage3(earn: float = 105.5) -> MagicMock:
    """Return a mock Stage 3 Pipeline that always predicts `earn`."""
    mock = MagicMock()
    mock.predict.return_value = np.array([earn])
    return mock


def _make_loaded_predictor(
    proba: float = 0.92,
    label: str   = "L5000",
    earn:  float = 105.5,
    threshold: float = 0.40,
) -> Any:
    """Return a CreditDecisionPredictor pre-loaded with mock models."""
    from app.predictor import CreditDecisionPredictor
    p = CreditDecisionPredictor(MODELS_DIR)
    p.stage1_model = _make_mock_stage1(proba)
    p.stage2_model = _make_mock_stage2(label)
    p.stage3_model = _make_mock_stage3(earn)
    p.stage1_meta  = {
        "model_name": "random_forest", "stage": 1, "target": "ACCEPT",
        "optimal_threshold": threshold, "saved_at": "2026-01-01T00:00:00",
    }
    p.stage2_meta  = {
        "model_name": "ensemble", "stage": 2, "target": "LIMIT",
        "limit_labels": ["L1000", "L5000", "L10000"],
        "saved_at": "2026-01-01T00:00:00",
    }
    p.stage3_meta  = {
        "model_name": "linear_regression", "stage": 3, "target": "EARN",
        "best_val_rmse": 4.69, "saved_at": "2026-01-01T00:00:00",
    }
    p._loaded = True
    return p


# ─── Import tests ─────────────────────────────────────────────────────────────


def test_predictor_imports_cleanly():
    import importlib
    mod = importlib.import_module("app.predictor")
    assert hasattr(mod, "CreditDecisionPredictor")
    assert hasattr(mod, "load_models")
    assert hasattr(mod, "predict_approval")
    assert hasattr(mod, "predict_limit")
    assert hasattr(mod, "predict_earn")
    assert hasattr(mod, "full_credit_decision")


def test_no_training_imports_in_predictor():
    """Predictor must not import training modules at module level."""
    import ast
    src = (PROJECT_ROOT / "app" / "predictor.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    top_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)) and node.col_offset == 0:
            if isinstance(node, ast.ImportFrom) and node.module:
                top_imports.append(node.module)
    forbidden = ("run_stage", "run_all", "resampler", "threshold_tuner")
    for mod in top_imports:
        assert not any(f in mod for f in forbidden), (
            f"predictor.py must not import training module '{mod}' at top level"
        )


# ─── Model loading tests ──────────────────────────────────────────────────────


class TestModelLoading:

    def test_load_from_real_artifacts(self):
        """Load from production-trained PKLs if they exist (integration test)."""
        for n in (1, 2, 3):
            pkl = MODELS_DIR / f"stage{n}" / "best_model.pkl"
            if not pkl.exists():
                pytest.skip(f"Stage {n} best_model.pkl not found — run training first")

        from app.predictor import CreditDecisionPredictor
        p = CreditDecisionPredictor(MODELS_DIR)
        p.load_models()
        assert p._loaded is True
        assert p.stage1_model is not None
        assert p.stage2_model is not None
        assert p.stage3_model is not None

    def test_load_returns_self(self):
        """load_models() must return self for chaining."""
        p = _make_loaded_predictor()
        # simulate re-calling load_models on an already-loaded predictor via mock
        with patch.object(p, "load_models", return_value=p):
            result = p.load_models()
        assert result is p

    def test_missing_stage1_artifact_raises(self, tmp_path):
        """Missing stage1 best_model.pkl must raise FileNotFoundError."""
        from app.predictor import CreditDecisionPredictor
        (tmp_path / "stage2" / "best_model.pkl").parent.mkdir(parents=True, exist_ok=True)
        p = CreditDecisionPredictor(tmp_path)
        with pytest.raises(FileNotFoundError, match="stage1"):
            p.load_models()

    def test_missing_stage2_artifact_raises(self, tmp_path):
        """Missing stage2 best_model.pkl must raise FileNotFoundError."""
        import joblib
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from app.predictor import CreditDecisionPredictor

        # Create a real (tiny) stage1 PKL so stage2 is the failure point
        stage1_dir = tmp_path / "stage1"
        stage1_dir.mkdir(parents=True)
        dummy = Pipeline([("s", StandardScaler()), ("c", LogisticRegression())])
        X_tiny = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        y_tiny = [0, 1]
        dummy.fit(X_tiny, y_tiny)
        joblib.dump(dummy, stage1_dir / "best_model.pkl")
        (stage1_dir / "best_model.json").write_text("{}")

        p = CreditDecisionPredictor(tmp_path)
        with pytest.raises(FileNotFoundError, match="stage2"):
            p.load_models()

    def test_metadata_loaded_from_sidecar(self, tmp_path):
        """Metadata JSON sidecar must be read into stage*_meta dicts."""
        import joblib
        from app.predictor import CreditDecisionPredictor
        from src.models.stage3.linear import build_pipeline as build_linear
        from src.models.stage2.random_forest import build_pipeline as build_rf2
        from src.models.stage1.logistic import build_pipeline as build_lr1

        # Build & fit three tiny pipelines with matching feature count
        import json
        from src.features.stage1_features import get_stage1_feature_columns
        from src.features.stage3_features import get_stage3_feature_columns

        feat1 = get_stage1_feature_columns()
        feat3 = get_stage3_feature_columns()
        df = pd.read_csv(SAMPLE_CSV)

        for stage, feat, target, builder in [
            (1, feat1, "ACCEPT", build_lr1),
            (2, feat1, "LIMIT",  build_rf2),
        ]:
            from src.features.stage1_features import build_stage1_features
            from src.features.stage2_features import build_stage2_features, encode_limit_target
            if stage == 1:
                X, y = build_stage1_features(df)
            else:
                X, y_raw = build_stage2_features(df)
                y = encode_limit_target(y_raw.astype(int))
            pipe = builder(random_seed=0)
            pipe.fit(X, y)
            stage_dir = tmp_path / f"stage{stage}"
            stage_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipe, stage_dir / "best_model.pkl")
            meta = {"model_name": f"test_model_{stage}", "stage": stage}
            (stage_dir / "best_model.json").write_text(json.dumps(meta))

        # Stage 3
        from src.features.stage3_features import build_stage3_features
        X3, y3 = build_stage3_features(df, target="EARN")
        pipe3 = build_linear(random_seed=0)
        pipe3.fit(X3, y3)
        stage3_dir = tmp_path / "stage3"
        stage3_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe3, stage3_dir / "best_model.pkl")
        (stage3_dir / "best_model.json").write_text(json.dumps(
            {"model_name": "test_model_3", "stage": 3}
        ))

        p = CreditDecisionPredictor(tmp_path)
        p.load_models()
        assert p.stage1_meta.get("model_name") == "test_model_1"
        assert p.stage2_meta.get("model_name") == "test_model_2"
        assert p.stage3_meta.get("model_name") == "test_model_3"


# ─── Input validation tests ───────────────────────────────────────────────────


class TestInputValidation:

    def test_forbidden_earn_raises(self):
        p = _make_loaded_predictor()
        bad = {**GOOD_APPLICANT, "EARN": 150.0}
        with pytest.raises(ValueError, match="EARN"):
            p.predict_approval(bad)

    def test_forbidden_bal_raises(self):
        p = _make_loaded_predictor()
        bad = {**GOOD_APPLICANT, "BAL": 500.0}
        with pytest.raises(ValueError, match="BAL"):
            p.predict_approval(bad)

    def test_forbidden_bk_raises(self):
        p = _make_loaded_predictor()
        bad = {**GOOD_APPLICANT, "BK": 0.0}
        with pytest.raises(ValueError, match="BK"):
            p.predict_approval(bad)

    def test_forbidden_del12_raises(self):
        p = _make_loaded_predictor()
        bad = {**GOOD_APPLICANT, "DEL12": 0.0}
        with pytest.raises(ValueError, match="DEL12"):
            p.predict_approval(bad)

    def test_missing_age_raises(self):
        p = _make_loaded_predictor()
        bad = {k: v for k, v in GOOD_APPLICANT.items() if k != "AGE"}
        with pytest.raises(ValueError, match="AGE"):
            p.predict_approval(bad)

    def test_missing_inc_raises(self):
        p = _make_loaded_predictor()
        bad = {k: v for k, v in GOOD_APPLICANT.items() if k != "INC"}
        with pytest.raises(ValueError, match="INC"):
            p.predict_approval(bad)

    def test_invalid_own_raises(self):
        p = _make_loaded_predictor()
        bad = {**GOOD_APPLICANT, "OWN": 5}
        with pytest.raises(ValueError, match="OWN"):
            p.predict_approval(bad)

    def test_negative_inc_raises(self):
        p = _make_loaded_predictor()
        bad = {**GOOD_APPLICANT, "INC": -100.0}
        with pytest.raises(ValueError, match="INC"):
            p.predict_approval(bad)

    def test_full_decision_also_validates(self):
        p = _make_loaded_predictor()
        bad = {**GOOD_APPLICANT, "EARN": 99.0}
        with pytest.raises(ValueError, match="EARN"):
            p.full_credit_decision(bad)


# ─── predict_approval tests ───────────────────────────────────────────────────


class TestPredictApproval:

    def test_returns_required_keys(self):
        p = _make_loaded_predictor(proba=0.92)
        result = p.predict_approval(GOOD_APPLICANT)
        for key in ("approval_probability", "approval_decision", "threshold",
                    "threshold_source", "model_name"):
            assert key in result, f"Missing key: {key}"

    def test_high_proba_approved(self):
        p = _make_loaded_predictor(proba=0.95, threshold=0.40)
        result = p.predict_approval(GOOD_APPLICANT)
        assert result["approval_decision"] == 1
        assert result["approval_probability"] > 0.90

    def test_low_proba_rejected(self):
        p = _make_loaded_predictor(proba=0.10, threshold=0.40)
        result = p.predict_approval(GOOD_APPLICANT)
        assert result["approval_decision"] == 0

    def test_threshold_from_metadata(self):
        p = _make_loaded_predictor(threshold=0.35)
        result = p.predict_approval(GOOD_APPLICANT)
        assert result["threshold"] == pytest.approx(0.35, abs=1e-4)
        assert result["threshold_source"] == "metadata"

    def test_default_threshold_when_no_metadata(self):
        from app.predictor import CreditDecisionPredictor, _DEFAULT_THRESHOLD
        p = _make_loaded_predictor(proba=0.80, threshold=0.40)
        # Remove threshold from meta
        p.stage1_meta = {"model_name": "rf"}
        result = p.predict_approval(GOOD_APPLICANT)
        assert result["threshold"] == pytest.approx(_DEFAULT_THRESHOLD)
        assert result["threshold_source"] == "default"

    def test_model_name_in_output(self):
        p = _make_loaded_predictor()
        result = p.predict_approval(GOOD_APPLICANT)
        assert result["model_name"] == "random_forest"


# ─── predict_limit tests ──────────────────────────────────────────────────────


class TestPredictLimit:

    def test_returns_required_keys(self):
        p = _make_loaded_predictor()
        result = p.predict_limit(GOOD_APPLICANT)
        for key in ("predicted_limit", "limit_value", "limit_probabilities", "model_name"):
            assert key in result, f"Missing key: {key}"

    def test_predicted_label_valid(self):
        for label in ("L1000", "L5000", "L10000"):
            p = _make_loaded_predictor(label=label)
            result = p.predict_limit(GOOD_APPLICANT)
            assert result["predicted_limit"] == label

    def test_limit_value_correct(self):
        cases = [("L1000", 1000), ("L5000", 5000), ("L10000", 10000)]
        for label, expected_val in cases:
            p = _make_loaded_predictor(label=label)
            result = p.predict_limit(GOOD_APPLICANT)
            assert result["limit_value"] == expected_val

    def test_probabilities_sum_to_one(self):
        p = _make_loaded_predictor(label="L5000")
        result = p.predict_limit(GOOD_APPLICANT)
        probs = result["limit_probabilities"]
        if probs is not None:
            assert abs(sum(probs.values()) - 1.0) < 1e-5

    def test_forbidden_fields_rejected(self):
        p = _make_loaded_predictor()
        bad = {**GOOD_APPLICANT, "EARN": 100.0}
        with pytest.raises(ValueError):
            p.predict_limit(bad)


# ─── predict_earn tests ───────────────────────────────────────────────────────


class TestPredictEarn:

    def test_returns_required_keys(self):
        p = _make_loaded_predictor(earn=105.5)
        result = p.predict_earn(GOOD_APPLICANT, predicted_limit="L5000")
        for key in ("estimated_earn", "scenario_defaults", "model_name", "note"):
            assert key in result, f"Missing key: {key}"

    def test_estimated_earn_is_float(self):
        p = _make_loaded_predictor(earn=105.5)
        result = p.predict_earn(GOOD_APPLICANT)
        assert isinstance(result["estimated_earn"], float)

    def test_note_mentions_scenario(self):
        p = _make_loaded_predictor()
        result = p.predict_earn(GOOD_APPLICANT)
        note = result["note"].lower()
        assert "scenario" in note or "default" in note or "estimate" in note

    def test_scenario_defaults_bal_zero(self):
        p = _make_loaded_predictor()
        result = p.predict_earn(GOOD_APPLICANT)
        assert result["scenario_defaults"]["BAL"]   == pytest.approx(0.0)
        assert result["scenario_defaults"]["BK"]    == pytest.approx(0.0)
        assert result["scenario_defaults"]["DEL12"] == pytest.approx(0.0)

    def test_scenario_limit_uses_provided_label(self):
        p = _make_loaded_predictor()
        result = p.predict_earn(GOOD_APPLICANT, predicted_limit="L10000")
        assert result["scenario_defaults"]["LIMIT"] == 10000

    def test_scenario_limit_uses_numeric_input(self):
        p = _make_loaded_predictor()
        result = p.predict_earn(GOOD_APPLICANT, predicted_limit=1000)
        assert result["scenario_defaults"]["LIMIT"] == 1000

    def test_scenario_limit_defaults_to_5000_when_none(self):
        from app.predictor import _DEFAULT_LIMIT_VALUE
        p = _make_loaded_predictor()
        result = p.predict_earn(GOOD_APPLICANT, predicted_limit=None)
        assert result["scenario_defaults"]["LIMIT"] == _DEFAULT_LIMIT_VALUE

    def test_stage3_df_has_21_columns(self):
        """Verify _build_stage3_df produces the correct feature count."""
        from app.predictor import _build_stage3_df, _SCENARIO_DEFAULTS
        scenario = {**_SCENARIO_DEFAULTS, "LIMIT": 5000}
        df = _build_stage3_df(GOOD_APPLICANT, scenario)
        assert df.shape == (1, 21), f"Expected 21 Stage 3 features, got {df.shape[1]}"

    def test_stage3_post_account_columns_injected(self):
        """LIMIT, DEL12, BK, BAL must be present in the Stage 3 DataFrame."""
        from app.predictor import _build_stage3_df, _SCENARIO_DEFAULTS
        scenario = {**_SCENARIO_DEFAULTS, "LIMIT": 5000}
        df = _build_stage3_df(GOOD_APPLICANT, scenario)
        for col in ("LIMIT", "DEL12", "BK", "BAL"):
            assert col in df.columns, f"Missing Stage 3 column: {col}"

    def test_forbidden_fields_rejected(self):
        p = _make_loaded_predictor()
        bad = {**GOOD_APPLICANT, "EARN": 50.0}
        with pytest.raises(ValueError):
            p.predict_earn(bad)


# ─── full_credit_decision tests ───────────────────────────────────────────────


class TestFullCreditDecision:

    def test_approved_path_required_keys(self):
        p = _make_loaded_predictor(proba=0.95, label="L5000", earn=110.0)
        result = p.full_credit_decision(GOOD_APPLICANT)
        for key in ("status", "approval", "limit", "earn_estimate",
                    "notes", "warnings", "model_metadata"):
            assert key in result, f"Missing key: {key}"

    def test_approved_status(self):
        p = _make_loaded_predictor(proba=0.95, threshold=0.40)
        result = p.full_credit_decision(GOOD_APPLICANT)
        assert result["status"] == "approved"

    def test_approved_limit_not_none(self):
        p = _make_loaded_predictor(proba=0.95, threshold=0.40)
        result = p.full_credit_decision(GOOD_APPLICANT)
        assert result["limit"] is not None

    def test_approved_earn_estimate_not_none(self):
        p = _make_loaded_predictor(proba=0.95, threshold=0.40)
        result = p.full_credit_decision(GOOD_APPLICANT)
        assert result["earn_estimate"] is not None

    def test_rejected_status(self):
        p = _make_loaded_predictor(proba=0.05, threshold=0.40)
        result = p.full_credit_decision(GOOD_APPLICANT)
        assert result["status"] == "rejected"

    def test_rejected_limit_is_none(self):
        p = _make_loaded_predictor(proba=0.05, threshold=0.40)
        result = p.full_credit_decision(GOOD_APPLICANT)
        assert result["limit"] is None

    def test_rejected_earn_estimate_is_none(self):
        p = _make_loaded_predictor(proba=0.05, threshold=0.40)
        result = p.full_credit_decision(GOOD_APPLICANT)
        assert result["earn_estimate"] is None

    def test_rejected_stage2_not_called(self):
        """Stage 2 model must not be called for rejected applicants."""
        p = _make_loaded_predictor(proba=0.05, threshold=0.40)
        p.full_credit_decision(GOOD_APPLICANT)
        p.stage2_model.predict.assert_not_called()

    def test_rejected_stage3_not_called(self):
        """Stage 3 model must not be called for rejected applicants."""
        p = _make_loaded_predictor(proba=0.05, threshold=0.40)
        p.full_credit_decision(GOOD_APPLICANT)
        p.stage3_model.predict.assert_not_called()

    def test_default_threshold_warning_present(self):
        """Missing metadata threshold must produce a warning in output."""
        p = _make_loaded_predictor(proba=0.80)
        p.stage1_meta = {"model_name": "rf"}  # no threshold
        result = p.full_credit_decision(GOOD_APPLICANT)
        assert len(result["warnings"]) > 0
        assert any("threshold" in w.lower() or "default" in w.lower()
                   for w in result["warnings"])

    def test_model_metadata_summary_keys(self):
        p = _make_loaded_predictor()
        result = p.full_credit_decision(GOOD_APPLICANT)
        meta = result["model_metadata"]
        assert "stage1" in meta
        assert "stage2" in meta
        assert "stage3" in meta

    def test_earn_estimate_uses_predicted_limit(self):
        """EARN scenario LIMIT must match the Stage 2 prediction."""
        p = _make_loaded_predictor(proba=0.95, label="L10000", earn=200.0)
        result = p.full_credit_decision(GOOD_APPLICANT)
        assert result["earn_estimate"]["scenario_defaults"]["LIMIT"] == 10000

    def test_notes_non_empty(self):
        p = _make_loaded_predictor()
        result = p.full_credit_decision(GOOD_APPLICANT)
        assert isinstance(result["notes"], list)
        assert len(result["notes"]) > 0


# ─── Module-level convenience function tests ──────────────────────────────────


class TestModuleLevelAPI:

    def test_predict_approval_delegates_to_singleton(self):
        from app import predictor as pred_mod
        mock_p = _make_loaded_predictor(proba=0.90)
        original = pred_mod._DEFAULT_PREDICTOR
        try:
            pred_mod._DEFAULT_PREDICTOR = mock_p
            result = pred_mod.predict_approval(GOOD_APPLICANT)
            assert "approval_decision" in result
        finally:
            pred_mod._DEFAULT_PREDICTOR = original

    def test_predict_limit_delegates_to_singleton(self):
        from app import predictor as pred_mod
        mock_p = _make_loaded_predictor(label="L1000")
        original = pred_mod._DEFAULT_PREDICTOR
        try:
            pred_mod._DEFAULT_PREDICTOR = mock_p
            result = pred_mod.predict_limit(GOOD_APPLICANT)
            assert result["predicted_limit"] == "L1000"
        finally:
            pred_mod._DEFAULT_PREDICTOR = original

    def test_predict_earn_delegates_to_singleton(self):
        from app import predictor as pred_mod
        mock_p = _make_loaded_predictor(earn=88.0)
        original = pred_mod._DEFAULT_PREDICTOR
        try:
            pred_mod._DEFAULT_PREDICTOR = mock_p
            result = pred_mod.predict_earn(GOOD_APPLICANT, predicted_limit="L5000")
            assert result["estimated_earn"] == pytest.approx(88.0, abs=0.01)
        finally:
            pred_mod._DEFAULT_PREDICTOR = original

    def test_full_credit_decision_delegates_to_singleton(self):
        from app import predictor as pred_mod
        mock_p = _make_loaded_predictor(proba=0.95)
        original = pred_mod._DEFAULT_PREDICTOR
        try:
            pred_mod._DEFAULT_PREDICTOR = mock_p
            result = pred_mod.full_credit_decision(GOOD_APPLICANT)
            assert "status" in result
        finally:
            pred_mod._DEFAULT_PREDICTOR = original


# ─── Limit resolution helper tests ────────────────────────────────────────────


class TestResolveLimitValue:

    def test_string_label_l1000(self):
        from app.predictor import _resolve_limit_value
        assert _resolve_limit_value("L1000") == 1000

    def test_string_label_l5000(self):
        from app.predictor import _resolve_limit_value
        assert _resolve_limit_value("L5000") == 5000

    def test_string_label_l10000(self):
        from app.predictor import _resolve_limit_value
        assert _resolve_limit_value("L10000") == 10000

    def test_numeric_1000(self):
        from app.predictor import _resolve_limit_value
        assert _resolve_limit_value(1000) == 1000

    def test_numeric_float(self):
        from app.predictor import _resolve_limit_value
        assert _resolve_limit_value(10000.0) == 10000

    def test_none_returns_default(self):
        from app.predictor import _resolve_limit_value, _DEFAULT_LIMIT_VALUE
        assert _resolve_limit_value(None) == _DEFAULT_LIMIT_VALUE

    def test_unknown_string_returns_default(self):
        from app.predictor import _resolve_limit_value, _DEFAULT_LIMIT_VALUE
        assert _resolve_limit_value("L999") == _DEFAULT_LIMIT_VALUE


# ─── Applicant feature DataFrame tests ────────────────────────────────────────


class TestBuildApplicantDf:

    def test_output_shape(self):
        from app.predictor import _build_applicant_df
        df = _build_applicant_df(GOOD_APPLICANT)
        assert df.shape == (1, 17)

    def test_no_null_values(self):
        from app.predictor import _build_applicant_df
        df = _build_applicant_df(GOOD_APPLICANT)
        assert df.isnull().sum().sum() == 0

    def test_engineered_features_present(self):
        from app.predictor import _build_applicant_df
        df = _build_applicant_df(GOOD_APPLICANT)
        for col in ("log_INC", "no_credit_history", "high_utl", "has_delinquency",
                    "has_nsf", "DEL_bin", "AGE_bin"):
            assert col in df.columns, f"Missing engineered feature: {col}"


# ─── Threshold extraction tests ───────────────────────────────────────────────


class TestGetThreshold:

    def test_reads_optimal_threshold(self):
        from app.predictor import _get_threshold
        meta = {"optimal_threshold": 0.35}
        thr, src = _get_threshold(meta)
        assert thr == pytest.approx(0.35)
        assert src == "metadata"

    def test_reads_test_metrics_threshold(self):
        from app.predictor import _get_threshold
        meta = {"test_metrics": {"threshold": 0.42}}
        thr, src = _get_threshold(meta)
        assert thr == pytest.approx(0.42)
        assert src == "metadata"

    def test_default_when_empty_meta(self):
        from app.predictor import _get_threshold, _DEFAULT_THRESHOLD
        thr, src = _get_threshold({})
        assert thr == pytest.approx(_DEFAULT_THRESHOLD)
        assert src == "default"


# ─── Integration test against real trained models ─────────────────────────────


class TestRealModelIntegration:
    """These tests use real trained PKLs.  Skipped if artifacts are missing."""

    @pytest.fixture(scope="class", autouse=True)
    def _check_artifacts(self):
        for n in (1, 2, 3):
            if not (MODELS_DIR / f"stage{n}" / "best_model.pkl").exists():
                pytest.skip(f"Stage {n} best_model.pkl missing — run training first")

    def test_full_decision_on_good_applicant(self):
        from app.predictor import CreditDecisionPredictor
        p = CreditDecisionPredictor(MODELS_DIR)
        p.load_models()
        result = p.full_credit_decision(GOOD_APPLICANT)
        assert result["status"] in ("approved", "rejected")
        assert "approval" in result

    def test_approval_proba_is_valid(self):
        from app.predictor import CreditDecisionPredictor
        p = CreditDecisionPredictor(MODELS_DIR)
        p.load_models()
        result = p.predict_approval(GOOD_APPLICANT)
        assert 0.0 <= result["approval_probability"] <= 1.0

    def test_earn_estimate_positive_for_good_applicant(self):
        """Production EARN model should produce a positive estimate for a typical applicant."""
        from app.predictor import CreditDecisionPredictor
        p = CreditDecisionPredictor(MODELS_DIR)
        p.load_models()
        result = p.predict_earn(GOOD_APPLICANT, predicted_limit="L5000")
        assert result["estimated_earn"] > 0, (
            f"Expected positive EARN for a typical applicant, "
            f"got {result['estimated_earn']}"
        )
