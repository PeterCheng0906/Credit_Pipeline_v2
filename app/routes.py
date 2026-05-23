"""Flask route definitions for the CLA Credit Decision Pipeline demo.

Routes
------
GET  /              Landing page with applicant input form.
POST /predict       Full three-stage prediction; renders result.html.
GET  /health        JSON health-check endpoint.
GET  /model-info    JSON model metadata (stage name, saved_at, metrics).
"""
from __future__ import annotations

import datetime
from typing import Any

from flask import (
    Blueprint,
    Flask,
    current_app,
    jsonify,
    render_template,
    request,
)

routes = Blueprint("routes", __name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_VALID_FIELDS: frozenset[str] = frozenset(
    {"AGE", "INC", "ED", "MOB", "OATL", "UTL", "AL", "OWN", "DEL", "NSF"}
)
_FORBIDDEN_FIELDS: frozenset[str] = frozenset(
    {"EARN", "BAL", "BK", "DEL12", "LIMIT", "ACCEPT", "PROFIT"}
)
_INT_FIELDS: frozenset[str] = frozenset({"AGE", "ED", "MOB", "OATL", "OWN", "DEL", "NSF"})
_FLOAT_FIELDS: frozenset[str] = frozenset({"INC", "UTL", "AL"})

# Three preset applicants for the quick-fill buttons.
EXAMPLE_APPLICANTS: dict[str, dict[str, Any]] = {
    "strong": {
        "label": "Strong Applicant",
        "desc": "35 yr · high income · clean history · homeowner",
        "data": {
            "AGE": 35, "INC": 6500, "ED": 4, "MOB": 60,
            "OATL": 3, "UTL": 0.12, "AL": 2000,
            "OWN": 1, "DEL": 0, "NSF": 0,
        },
    },
    "borderline": {
        "label": "Borderline",
        "desc": "28 yr · moderate income · some utilization · 1 delinquency",
        "data": {
            "AGE": 28, "INC": 3200, "ED": 2, "MOB": 18,
            "OATL": 1, "UTL": 0.55, "AL": 600,
            "OWN": 0, "DEL": 1, "NSF": 0,
        },
    },
    "risky": {
        "label": "Risky Applicant",
        "desc": "21 yr · low income · high utilization · delinquency & NSF",
        "data": {
            "AGE": 21, "INC": 1100, "ED": 1, "MOB": 0,
            "OATL": 0, "UTL": 0.92, "AL": 0,
            "OWN": 0, "DEL": 5, "NSF": 3,
        },
    },
}

# ── Helpers ───────────────────────────────────────────────────────────────────


def _parse_form(form: Any) -> dict[str, Any]:
    """Parse and type-coerce the HTML form submission.

    Raises:
        ValueError: If any required field is missing, non-numeric, or out of
                    acceptable bounds.
    """
    errors: list[str] = []
    parsed: dict[str, Any] = {}

    for field in _VALID_FIELDS:
        raw = (form.get(field) or "").strip()
        if not raw:
            errors.append(f"<strong>{field}</strong> is required")
            continue
        try:
            if field in _INT_FIELDS:
                parsed[field] = int(float(raw))
            else:
                parsed[field] = float(raw)
        except ValueError:
            errors.append(f"<strong>{field}</strong>: expected a number, got '{raw}'")

    if errors:
        raise ValueError("Please fix the following: " + "; ".join(errors))

    # Business-logic bounds
    if not 18 <= parsed.get("AGE", 18) <= 100:
        raise ValueError("AGE must be between 18 and 100.")
    if parsed.get("INC", 0) < 0:
        raise ValueError("INC (income) must be non-negative.")
    if not 0.0 <= parsed.get("UTL", 0.0) <= 1.0:
        raise ValueError("UTL (utilization ratio) must be between 0.0 and 1.0.")
    if parsed.get("OWN") not in (0, 1):
        raise ValueError("OWN (home ownership) must be 0 or 1.")

    return parsed


def _risk_signals(payload: dict[str, Any]) -> list[dict[str, str]]:
    """Generate a rule-based input signal summary from the raw applicant values.

    This is **not** a model explanation — it summarises observable input
    characteristics that correlate with credit risk.  Labelled accordingly
    in the UI.
    """
    signals: list[dict[str, str]] = []

    utl = float(payload.get("UTL", 0))
    del_ = float(payload.get("DEL", 0))
    nsf = float(payload.get("NSF", 0))
    mob = float(payload.get("MOB", 0))
    oatl = float(payload.get("OATL", 0))
    inc = float(payload.get("INC", 0))
    own = int(payload.get("OWN", 0))

    # Negative signals
    if utl > 0.70:
        signals.append({
            "type": "danger",
            "text": f"Very high credit utilization ({utl:.0%}) — strong risk indicator",
        })
    elif utl > 0.40:
        signals.append({
            "type": "warning",
            "text": f"Elevated credit utilization ({utl:.0%})",
        })

    if del_ > 0:
        signals.append({
            "type": "danger",
            "text": f"Delinquency history: {int(del_)} event(s) on record",
        })

    if nsf > 0:
        signals.append({
            "type": "danger",
            "text": f"Non-sufficient-funds events: {int(nsf)} occurrence(s)",
        })

    if mob == 0 and oatl == 0:
        signals.append({
            "type": "warning",
            "text": "No credit history detected (MOB=0, OATL=0)",
        })

    if inc < 1500:
        signals.append({
            "type": "warning",
            "text": f"Income (${inc:,.0f}) below typical approval threshold",
        })

    # Positive signals
    if utl <= 0.30 and del_ == 0 and nsf == 0:
        signals.append({
            "type": "positive",
            "text": "Low utilization with clean delinquency and NSF record",
        })

    if inc >= 5000:
        signals.append({
            "type": "positive",
            "text": f"Strong income profile (${inc:,.0f})",
        })

    if mob >= 24:
        signals.append({
            "type": "positive",
            "text": f"Established credit history ({int(mob)} months on books)",
        })

    if own == 1:
        signals.append({
            "type": "positive",
            "text": "Home ownership — positive stability indicator",
        })

    return signals


# ── Routes ────────────────────────────────────────────────────────────────────


@routes.route("/")
def index():  # pylint: disable=missing-function-docstring
    return render_template("index.html", examples=EXAMPLE_APPLICANTS)


@routes.route("/health")
def health():  # pylint: disable=missing-function-docstring
    return jsonify({
        "status": "ok",
        "models_loaded": current_app.config.get("MODELS_LOADED", False),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "pipeline": "cla-credit-pipeline",
    })


@routes.route("/model-info")
def model_info():  # pylint: disable=missing-function-docstring
    predictor = current_app.config.get("PREDICTOR")
    if predictor is None:
        return jsonify({"error": "Models not loaded — run training pipeline first."}), 503
    return jsonify({
        "stage1": predictor.stage1_meta,
        "stage2": predictor.stage2_meta,
        "stage3": predictor.stage3_meta,
    })


@routes.route("/predict", methods=["POST"])
def predict():  # pylint: disable=missing-function-docstring
    predictor = current_app.config.get("PREDICTOR")

    # ── Guard: models not loaded ──────────────────────────────────────────────
    if predictor is None:
        return render_template(
            "result.html",
            error=(
                "Model artifacts not found.  "
                "Train the pipeline first by running:<br>"
                "<code>python run_pipeline.py --stage all</code>"
            ),
            examples=EXAMPLE_APPLICANTS,
        )

    # ── Parse form ────────────────────────────────────────────────────────────
    try:
        payload = _parse_form(request.form)
    except ValueError as exc:
        return render_template(
            "result.html",
            error=str(exc),
            examples=EXAMPLE_APPLICANTS,
        )

    # ── Reject forbidden future keys ──────────────────────────────────────────
    forbidden = _FORBIDDEN_FIELDS & set(payload.keys())
    if forbidden:
        return render_template(
            "result.html",
            error=f"Forbidden fields in request: {', '.join(sorted(forbidden))}",
            examples=EXAMPLE_APPLICANTS,
        )

    # ── Run full prediction ───────────────────────────────────────────────────
    try:
        result = predictor.full_credit_decision(payload)
    except ValueError as exc:
        return render_template(
            "result.html",
            error=str(exc),
            examples=EXAMPLE_APPLICANTS,
        )
    except Exception:  # pylint: disable=broad-exception-caught
        return render_template(
            "result.html",
            error="Prediction failed unexpectedly.  Please check your inputs and try again.",
            examples=EXAMPLE_APPLICANTS,
        )

    signals = _risk_signals(payload)

    return render_template(
        "result.html",
        result=result,
        payload=payload,
        signals=signals,
        examples=EXAMPLE_APPLICANTS,
    )


# ── Registration ──────────────────────────────────────────────────────────────


def register_routes(flask_app: Flask) -> None:
    """Register all prediction routes with the Flask application.

    Args:
        flask_app: Flask application instance from ``create_app()``.
    """
    flask_app.register_blueprint(routes)
