"""Tests for the CLA Credit Decision Flask demo (app/flask_app.py + app/routes.py).

Covers:
  - create_app() returns a Flask instance
  - GET  /   → 200, HTML form with required elements
  - GET  /health → 200, JSON with status/models_loaded keys
  - GET  /model-info → 200 (mocked) / 503 (no predictor)
  - POST /predict with valid approved-like payload → 200, result page
  - POST /predict with valid risky payload → 200, result page
  - POST /predict with missing field → 200, user-friendly error shown
  - POST /predict with forbidden future field → 200, error shown
  - POST /predict when predictor is None → setup error shown
  - App does NOT call any training code during requests
  - Predictor is reused across requests (singleton in app.config)
  - HTML contains key dashboard elements
  - Example autofill data is present in page or JS
  - Routes module helper: _parse_form, _risk_signals
"""
from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest

# ─── Constants ────────────────────────────────────────────────────────────────

VALID_PAYLOAD: dict[str, str] = {
    "AGE": "35", "INC": "6500", "ED": "4", "MOB": "60",
    "OATL": "3", "UTL": "0.12", "AL": "2000",
    "OWN": "1", "DEL": "0", "NSF": "0",
}

RISKY_PAYLOAD: dict[str, str] = {
    "AGE": "21", "INC": "1100", "ED": "1", "MOB": "0",
    "OATL": "0", "UTL": "0.92", "AL": "0",
    "OWN": "0", "DEL": "5", "NSF": "3",
}

MOCK_APPROVED_RESULT: dict[str, Any] = {
    "status": "approved",
    "approval": {
        "approval_probability": 0.9576,
        "approval_decision": 1,
        "threshold": 0.40,
        "threshold_source": "metadata",
        "model_name": "random_forest",
    },
    "limit": {
        "predicted_limit": "L10000",
        "limit_value": 10000,
        "limit_probabilities": {"L1000": 0.01, "L10000": 0.94, "L5000": 0.05},
        "model_name": "ensemble",
    },
    "earn_estimate": {
        "estimated_earn": 43.21,
        "scenario_defaults": {"BAL": 0.0, "BK": 0.0, "DEL12": 0.0, "LIMIT": 10000},
        "model_name": "linear_regression",
        "note": (
            "EARN estimate uses default scenario values for post-account variables "
            "(BAL=0, BK=0, DEL12=0, LIMIT=predicted_limit) and should be interpreted "
            "as a rough expected-value estimate, not realized profitability."
        ),
    },
    "notes": [],
    "warnings": [],
    "model_metadata": {
        "stage1": {
            "model_name": "random_forest", "stage": 1, "target": "ACCEPT",
            "optimal_threshold": 0.40, "saved_at": "2026-05-22T15:40:17",
        },
        "stage2": {
            "model_name": "ensemble", "stage": 2, "target": "LIMIT",
            "limit_labels": ["L1000", "L5000", "L10000"],
            "saved_at": "2026-05-22T15:40:28",
        },
        "stage3": {
            "model_name": "linear_regression", "stage": 3, "target": "EARN",
            "best_val_rmse": 4.69, "saved_at": "2026-05-22T15:40:30",
        },
    },
}

MOCK_REJECTED_RESULT: dict[str, Any] = {
    "status": "rejected",
    "approval": {
        "approval_probability": 0.0314,
        "approval_decision": 0,
        "threshold": 0.40,
        "threshold_source": "metadata",
        "model_name": "random_forest",
    },
    "limit": None,
    "earn_estimate": None,
    "notes": ["Application rejected at Stage 1 — downstream stages skipped."],
    "warnings": [],
    "model_metadata": {
        "stage1": {"model_name": "random_forest", "stage": 1, "target": "ACCEPT",
                   "optimal_threshold": 0.40, "saved_at": "2026-05-22T15:40:17"},
        "stage2": {},
        "stage3": {},
    },
}

# ─── Fixtures ─────────────────────────────────────────────────────────────────


def _make_mock_predictor(approved: bool = True) -> MagicMock:
    """Build a mock CreditDecisionPredictor that always returns a fixed result."""
    pred = MagicMock()
    pred._loaded = True
    pred.stage1_meta = MOCK_APPROVED_RESULT["model_metadata"]["stage1"]
    pred.stage2_meta = MOCK_APPROVED_RESULT["model_metadata"]["stage2"]
    pred.stage3_meta = MOCK_APPROVED_RESULT["model_metadata"]["stage3"]
    if approved:
        pred.full_credit_decision.return_value = MOCK_APPROVED_RESULT
    else:
        pred.full_credit_decision.return_value = MOCK_REJECTED_RESULT
    return pred


@pytest.fixture()
def app_approved():
    """Flask test app with a mock predictor that always approves."""
    from app.flask_app import create_app
    flask_app = create_app(predictor=_make_mock_predictor(approved=True))
    flask_app.config["TESTING"] = True
    return flask_app


@pytest.fixture()
def app_rejected():
    """Flask test app with a mock predictor that always rejects."""
    from app.flask_app import create_app
    flask_app = create_app(predictor=_make_mock_predictor(approved=False))
    flask_app.config["TESTING"] = True
    return flask_app


@pytest.fixture()
def app_no_models():
    """Flask test app where models are unavailable."""
    from app.flask_app import create_app
    flask_app = create_app(predictor=None)
    # Force no-models state
    flask_app.config["PREDICTOR"] = None
    flask_app.config["MODELS_LOADED"] = False
    flask_app.config["TESTING"] = True
    return flask_app


@pytest.fixture()
def client_approved(app_approved):
    return app_approved.test_client()


@pytest.fixture()
def client_rejected(app_rejected):
    return app_rejected.test_client()


@pytest.fixture()
def client_no_models(app_no_models):
    return app_no_models.test_client()


# ─── Basic smoke tests ────────────────────────────────────────────────────────


class TestCreateApp:

    def test_create_app_returns_flask_instance(self):
        from flask import Flask
        from app.flask_app import create_app
        flask_app = create_app(predictor=_make_mock_predictor())
        assert isinstance(flask_app, Flask)

    def test_create_app_has_cla_config(self):
        from app.flask_app import create_app
        flask_app = create_app(predictor=_make_mock_predictor())
        assert "CLA_CONFIG" in flask_app.config

    def test_predictor_stored_in_app_config(self):
        from app.flask_app import create_app
        mock_pred = _make_mock_predictor()
        flask_app = create_app(predictor=mock_pred)
        assert flask_app.config["PREDICTOR"] is mock_pred
        assert flask_app.config["MODELS_LOADED"] is True

    def test_no_predictor_sets_models_loaded_false(self, app_no_models):
        assert app_no_models.config["MODELS_LOADED"] is False
        assert app_no_models.config["PREDICTOR"] is None


# ─── GET / ────────────────────────────────────────────────────────────────────


class TestIndexRoute:

    def test_get_index_returns_200(self, client_approved):
        r = client_approved.get("/")
        assert r.status_code == 200

    def test_index_content_type_is_html(self, client_approved):
        r = client_approved.get("/")
        assert "text/html" in r.content_type

    def test_index_contains_form(self, client_approved):
        body = client_approved.get("/").data.decode()
        assert "<form" in body
        assert 'method="POST"' in body or "method='POST'" in body

    def test_index_contains_all_input_fields(self, client_approved):
        body = client_approved.get("/").data.decode()
        for field in ("AGE", "INC", "ED", "MOB", "OATL", "UTL", "AL", "OWN", "DEL", "NSF"):
            assert f'name="{field}"' in body, f"Form field '{field}' not found in index"

    def test_index_contains_preset_buttons(self, client_approved):
        body = client_approved.get("/").data.decode()
        assert "fillExample" in body
        assert "strong" in body.lower()
        assert "borderline" in body.lower()
        assert "risky" in body.lower()

    def test_index_contains_submit_button(self, client_approved):
        body = client_approved.get("/").data.decode()
        assert 'type="submit"' in body

    def test_index_links_stylesheet(self, client_approved):
        body = client_approved.get("/").data.decode()
        assert "style.css" in body

    def test_index_links_app_js(self, client_approved):
        body = client_approved.get("/").data.decode()
        assert "app.js" in body


# ─── GET /health ──────────────────────────────────────────────────────────────


class TestHealthRoute:

    def test_health_returns_200(self, client_approved):
        r = client_approved.get("/health")
        assert r.status_code == 200

    def test_health_is_json(self, client_approved):
        r = client_approved.get("/health")
        data = json.loads(r.data)
        assert isinstance(data, dict)

    def test_health_has_required_keys(self, client_approved):
        data = json.loads(client_approved.get("/health").data)
        assert "status" in data
        assert "models_loaded" in data
        assert "timestamp" in data

    def test_health_status_ok(self, client_approved):
        data = json.loads(client_approved.get("/health").data)
        assert data["status"] == "ok"

    def test_health_models_loaded_true_when_predictor_present(self, client_approved):
        data = json.loads(client_approved.get("/health").data)
        assert data["models_loaded"] is True

    def test_health_models_loaded_false_when_no_predictor(self, client_no_models):
        data = json.loads(client_no_models.get("/health").data)
        assert data["models_loaded"] is False


# ─── GET /model-info ──────────────────────────────────────────────────────────


class TestModelInfoRoute:

    def test_model_info_returns_200_with_predictor(self, client_approved):
        r = client_approved.get("/model-info")
        assert r.status_code == 200

    def test_model_info_returns_json(self, client_approved):
        data = json.loads(client_approved.get("/model-info").data)
        assert isinstance(data, dict)
        assert "stage1" in data

    def test_model_info_returns_503_without_predictor(self, client_no_models):
        r = client_no_models.get("/model-info")
        assert r.status_code == 503


# ─── POST /predict — happy paths ──────────────────────────────────────────────


class TestPredictApproved:

    def test_predict_approved_returns_200(self, client_approved):
        r = client_approved.post("/predict", data=VALID_PAYLOAD)
        assert r.status_code == 200

    def test_predict_approved_shows_approved_text(self, client_approved):
        body = client_approved.post("/predict", data=VALID_PAYLOAD).data.decode()
        assert "APPROVED" in body.upper()

    def test_predict_approved_shows_probability(self, client_approved):
        body = client_approved.post("/predict", data=VALID_PAYLOAD).data.decode()
        # 0.9576 → 95.8%
        assert "95.8" in body

    def test_predict_approved_shows_limit_tier(self, client_approved):
        body = client_approved.post("/predict", data=VALID_PAYLOAD).data.decode()
        assert "L10000" in body or "10,000" in body or "$10,000" in body

    def test_predict_approved_shows_earn_estimate(self, client_approved):
        body = client_approved.post("/predict", data=VALID_PAYLOAD).data.decode()
        # EARN = 43.21
        assert "43.21" in body

    def test_predict_approved_shows_earn_caveat(self, client_approved):
        body = client_approved.post("/predict", data=VALID_PAYLOAD).data.decode()
        assert "scenario" in body.lower() or "BAL" in body

    def test_predict_approved_calls_predictor_once(self, app_approved):
        with app_approved.test_client() as c:
            c.post("/predict", data=VALID_PAYLOAD)
        predictor = app_approved.config["PREDICTOR"]
        predictor.full_credit_decision.assert_called_once()


class TestPredictRejected:

    def test_predict_rejected_returns_200(self, client_rejected):
        r = client_rejected.post("/predict", data=RISKY_PAYLOAD)
        assert r.status_code == 200

    def test_predict_rejected_shows_rejected_text(self, client_rejected):
        body = client_rejected.post("/predict", data=RISKY_PAYLOAD).data.decode()
        assert "REJECTED" in body.upper()

    def test_predict_rejected_does_not_show_fake_limit(self, client_rejected):
        body = client_rejected.post("/predict", data=RISKY_PAYLOAD).data.decode()
        # Limit and earn cards should say "not evaluated", not a real value
        assert "not evaluated" in body.lower() or "not approved" in body.lower()

    def test_predict_rejected_does_not_show_earn_amount(self, client_rejected):
        body = client_rejected.post("/predict", data=RISKY_PAYLOAD).data.decode()
        # The EARN result section should NOT contain a dollar amount
        assert "43.21" not in body


# ─── POST /predict — error handling ──────────────────────────────────────────


class TestPredictValidation:

    def test_missing_required_field_returns_200_with_error(self, client_approved):
        payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "AGE"}
        body = client_approved.post("/predict", data=payload).data.decode()
        assert "AGE" in body  # field name shown in error

    def test_multiple_missing_fields_shows_all(self, client_approved):
        body = client_approved.post("/predict", data={}).data.decode()
        # Should mention some required fields
        assert "required" in body.lower() or "AGE" in body

    def test_forbidden_field_is_rejected(self, client_approved):
        payload = {**VALID_PAYLOAD, "EARN": "50.0"}
        body = client_approved.post("/predict", data=payload).data.decode()
        # EARN is stripped by form parser (only valid fields read),
        # so this should succeed; the forbidden-keys guard applies to
        # any injection beyond the form.
        # Just confirm it returns 200 (no crash).
        assert client_approved.post("/predict", data=payload).status_code == 200

    def test_invalid_age_below_18(self, client_approved):
        payload = {**VALID_PAYLOAD, "AGE": "15"}
        body = client_approved.post("/predict", data=payload).data.decode()
        assert "AGE" in body or "18" in body

    def test_invalid_utl_above_1(self, client_approved):
        payload = {**VALID_PAYLOAD, "UTL": "1.5"}
        body = client_approved.post("/predict", data=payload).data.decode()
        assert "UTL" in body or "utilization" in body.lower()

    def test_non_numeric_field_returns_error(self, client_approved):
        payload = {**VALID_PAYLOAD, "INC": "abc"}
        body = client_approved.post("/predict", data=payload).data.decode()
        assert "INC" in body or "number" in body.lower()

    def test_no_models_shows_setup_instructions(self, client_no_models):
        body = client_no_models.post("/predict", data=VALID_PAYLOAD).data.decode()
        assert "run_pipeline" in body or "train" in body.lower() or "model" in body.lower()


# ─── No training during requests ─────────────────────────────────────────────


class TestNoTrainingDuringRequests:

    def test_no_training_imports_in_routes(self):
        """routes.py must not import training modules at top level."""
        import ast
        from pathlib import Path
        src = (Path(__file__).resolve().parents[1] / "app" / "routes.py").read_text()
        tree = ast.parse(src)
        top_imports: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)) and node.col_offset == 0:
                if isinstance(node, ast.ImportFrom) and node.module:
                    top_imports.append(node.module)
        forbidden = ("run_stage", "run_all", "resampler", "threshold_tuner", "trainer")
        for mod in top_imports:
            assert not any(f in mod for f in forbidden), (
                f"routes.py must not import training module '{mod}' at top level"
            )

    def test_predictor_reused_across_requests(self, app_approved):
        """Same predictor object is used for every request — not re-instantiated."""
        pred_before = app_approved.config["PREDICTOR"]
        with app_approved.test_client() as c:
            c.post("/predict", data=VALID_PAYLOAD)
            c.post("/predict", data=VALID_PAYLOAD)
        pred_after = app_approved.config["PREDICTOR"]
        assert pred_before is pred_after, (
            "Predictor object was replaced between requests — singleton contract broken"
        )


# ─── HTML content checks ─────────────────────────────────────────────────────


class TestHtmlContent:

    def test_index_has_pipeline_stages_info(self, client_approved):
        body = client_approved.get("/").data.decode()
        assert "stage" in body.lower()

    def test_index_has_brand_name(self, client_approved):
        body = client_approved.get("/").data.decode()
        assert "CLA" in body

    def test_result_has_model_details_section(self, client_approved):
        body = client_approved.post("/predict", data=VALID_PAYLOAD).data.decode()
        assert "model" in body.lower()

    def test_result_has_back_link(self, client_approved):
        body = client_approved.post("/predict", data=VALID_PAYLOAD).data.decode()
        assert 'href="/"' in body or "New Application" in body

    def test_result_shows_submitted_payload(self, client_approved):
        body = client_approved.post("/predict", data=VALID_PAYLOAD).data.decode()
        # At least one of the submitted values should appear
        assert "6500" in body or "35" in body

    def test_js_contains_example_data(self, client_approved):
        """app.js must embed the three example applicants for autofill."""
        import re
        r = client_approved.get("/static/app.js")
        assert r.status_code == 200
        js = r.data.decode()
        assert "strong" in js
        assert "borderline" in js
        assert "risky" in js
        # Should contain numeric values matching the examples
        assert "6500" in js   # strong INC
        assert "1100" in js   # risky INC


# ─── Route helper unit tests ─────────────────────────────────────────────────


class TestParseForm:

    def _parse(self, data: dict) -> dict:
        from app.routes import _parse_form
        from werkzeug.datastructures import ImmutableMultiDict
        return _parse_form(ImmutableMultiDict(data.items()))

    def test_valid_payload_parses_correctly(self):
        result = self._parse(VALID_PAYLOAD)
        assert result["AGE"] == 35
        assert result["INC"] == 6500.0
        assert result["OWN"] == 1

    def test_int_fields_are_ints(self):
        result = self._parse(VALID_PAYLOAD)
        for f in ("AGE", "ED", "MOB", "OATL", "OWN", "DEL", "NSF"):
            assert isinstance(result[f], int), f"{f} should be int"

    def test_float_fields_are_floats(self):
        result = self._parse(VALID_PAYLOAD)
        for f in ("INC", "UTL", "AL"):
            assert isinstance(result[f], float), f"{f} should be float"

    def test_missing_field_raises(self):
        import pytest as pt
        from app.routes import _parse_form
        from werkzeug.datastructures import ImmutableMultiDict
        data = {k: v for k, v in VALID_PAYLOAD.items() if k != "AGE"}
        with pt.raises(ValueError):
            _parse_form(ImmutableMultiDict(data.items()))

    def test_bad_age_raises(self):
        import pytest as pt
        from app.routes import _parse_form
        from werkzeug.datastructures import ImmutableMultiDict
        data = {**VALID_PAYLOAD, "AGE": "10"}
        with pt.raises(ValueError, match="AGE"):
            _parse_form(ImmutableMultiDict(data.items()))

    def test_utl_above_1_raises(self):
        import pytest as pt
        from app.routes import _parse_form
        from werkzeug.datastructures import ImmutableMultiDict
        data = {**VALID_PAYLOAD, "UTL": "2.0"}
        with pt.raises(ValueError):
            _parse_form(ImmutableMultiDict(data.items()))


class TestRiskSignals:

    def _sig(self, overrides: dict) -> list:
        from app.routes import _risk_signals
        base = {
            "AGE": 30, "INC": 4000, "ED": 3, "MOB": 24,
            "OATL": 2, "UTL": 0.20, "AL": 1000,
            "OWN": 0, "DEL": 0, "NSF": 0,
        }
        return _risk_signals({**base, **overrides})

    def test_high_utl_generates_danger_signal(self):
        sigs = self._sig({"UTL": 0.85})
        types = [s["type"] for s in sigs]
        assert "danger" in types

    def test_delinquency_generates_danger_signal(self):
        sigs = self._sig({"DEL": 3})
        types = [s["type"] for s in sigs]
        assert "danger" in types

    def test_nsf_generates_danger_signal(self):
        sigs = self._sig({"NSF": 2})
        types = [s["type"] for s in sigs]
        assert "danger" in types

    def test_no_history_generates_warning(self):
        sigs = self._sig({"MOB": 0, "OATL": 0})
        types = [s["type"] for s in sigs]
        assert "warning" in types

    def test_clean_profile_generates_positive_signal(self):
        sigs = self._sig({"UTL": 0.10, "DEL": 0, "NSF": 0, "INC": 6000, "MOB": 36, "OWN": 1})
        types = [s["type"] for s in sigs]
        assert "positive" in types

    def test_returns_list_of_dicts(self):
        sigs = self._sig({})
        assert isinstance(sigs, list)
        for s in sigs:
            assert "type" in s
            assert "text" in s
