"""Flask application factory for the CLA Credit Decision Pipeline demo.

Creates and configures the Flask application.  The ``CreditDecisionPredictor``
is loaded **once at startup** and stored in ``app.config["PREDICTOR"]`` so
every request reuses the same loaded model objects without re-reading disk.

Usage::

    flask --app app/flask_app.py run
    # or:
    make app
    # or directly:
    python app/flask_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Make project root importable when Flask is invoked from any directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flask import Flask  # pylint: disable=wrong-import-position

from src.utils.config_loader import load_config, resolve_path  # pylint: disable=wrong-import-position
from src.utils.logger import get_logger  # pylint: disable=wrong-import-position

logger = get_logger(__name__)


def create_app(
    models_dir: str | Path | None = None,
    predictor: Any | None = None,
) -> Flask:
    """Create and configure the Flask application instance.

    Args:
        models_dir: Explicit path to the models/ directory.  When *None*,
                    resolved from config.yaml.  Ignored when *predictor* is
                    supplied directly (used by tests).
        predictor:  Pre-built ``CreditDecisionPredictor`` instance for
                    dependency injection in tests.  When supplied, model
                    loading is skipped entirely.

    Returns:
        Configured Flask application.
    """
    flask_app = Flask(__name__, template_folder="templates", static_folder="static")

    config = load_config()
    flask_app.config["CLA_CONFIG"] = config

    # ── Model loading ──────────────────────────────────────────────────────────
    if predictor is not None:
        # Injected by tests — skip disk I/O entirely.
        flask_app.config["PREDICTOR"] = predictor
        flask_app.config["MODELS_LOADED"] = getattr(predictor, "_loaded", True)
    else:
        from app.predictor import CreditDecisionPredictor  # pylint: disable=wrong-import-position

        if models_dir is None:
            models_dir = resolve_path(config, "models_dir")

        _predictor = CreditDecisionPredictor(models_dir)
        try:
            _predictor.load_models()
            flask_app.config["PREDICTOR"] = _predictor
            flask_app.config["MODELS_LOADED"] = True
            logger.info("Models loaded from %s", models_dir)
        except FileNotFoundError as exc:
            logger.warning("Models not loaded — demo will show setup instructions: %s", exc)
            flask_app.config["PREDICTOR"] = None
            flask_app.config["MODELS_LOADED"] = False

    # ── Route registration ────────────────────────────────────────────────────
    from app.routes import register_routes  # pylint: disable=wrong-import-position
    register_routes(flask_app)

    return flask_app


# Module-level instance consumed by `flask --app app/flask_app.py run`
# and by `make app`.
app = create_app()

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5001)
