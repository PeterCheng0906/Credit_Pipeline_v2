"""Three-stage credit decision inference layer.

Loads saved model artifacts from models/stage*/best_model.pkl and
runs end-to-end inference from a single applicant feature dictionary.

Design contracts
----------------
- Models are loaded ONCE at ``CreditDecisionPredictor`` instantiation (lazy),
  not on every prediction call.
- Input validation uses the same rules as the training pipeline via
  ``src.data.validator.validate_inference_payload()``.
- Post-account variables (EARN, BAL, BK, DEL12) are rejected from Stage 1/2
  inference requests.
- Stage 3 EARN estimates use conservative scenario defaults for post-account
  variables that are unavailable at new-application time.
- No training occurs inside this module.  If model artifacts are missing,
  a clear ``FileNotFoundError`` is raised with actionable guidance.

EARN scenario caveat
--------------------
The Stage 3 model was trained on existing accounts where BAL, BK, and DEL12
are observed.  For new applicants these values do not yet exist.  We therefore
substitute scenario defaults:

    BAL   = 0   (no outstanding balance)
    BK    = 0   (no bankruptcy)
    DEL12 = 0   (no 12-month delinquency)
    LIMIT = predicted_limit  (or 5000 if Stage 2 not run)

The resulting EARN figure is a rough expected-value estimate — useful for
portfolio sizing but not a realized profitability guarantee.

Usage
-----
Quick start (module-level convenience, uses config paths):

    from app.predictor import full_credit_decision
    result = full_credit_decision({"AGE": 32, "INC": 4800, ...})

Or with an explicit models directory:

    from app.predictor import CreditDecisionPredictor
    predictor = CreditDecisionPredictor("/path/to/models")
    result = predictor.full_credit_decision({"AGE": 32, ...})
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Ensure project root importable when file is executed directly
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# ─── Constants ────────────────────────────────────────────────────────────────

#: Mapping from Stage 2 string labels to numeric LIMIT values.
_LIMIT_LABEL_TO_VALUE: dict[str, int] = {
    "L1000": 1000, "L5000": 5000, "L10000": 10000,
}

#: Default LIMIT value when Stage 2 prediction is not available.
_DEFAULT_LIMIT_VALUE: int = 5000

#: Conservative scenario defaults for missing post-account variables.
_SCENARIO_DEFAULTS: dict[str, float] = {"DEL12": 0.0, "BK": 0.0, "BAL": 0.0}

#: Disclaimer attached to every EARN estimate.
_EARN_NOTE: str = (
    "EARN estimate uses default scenario values for post-account variables "
    "(BAL=0, BK=0, DEL12=0, LIMIT=predicted_limit) and should be interpreted "
    "as a rough expected-value estimate, not realized profitability."
)

#: Default classification threshold when none is stored in metadata.
_DEFAULT_THRESHOLD: float = 0.5


# ─── CreditDecisionPredictor ──────────────────────────────────────────────────


class CreditDecisionPredictor:
    """Loads and serves the three-stage credit decision models.

    Models are loaded lazily on the first prediction call, or immediately
    if ``load_models()`` is called explicitly.

    Attributes:
        models_dir:   Root models/ directory (Path object).
        stage1_model: Fitted Stage 1 sklearn Pipeline (set after loading).
        stage2_model: Fitted Stage 2 sklearn Pipeline (set after loading).
        stage3_model: Fitted Stage 3 sklearn Pipeline (set after loading).
        stage1_meta:  Stage 1 metadata sidecar dict (set after loading).
        stage2_meta:  Stage 2 metadata sidecar dict (set after loading).
        stage3_meta:  Stage 3 metadata sidecar dict (set after loading).
    """

    def __init__(self, models_dir: str | Path) -> None:
        """Initialise with the models root directory.  Does NOT load artifacts yet.

        Args:
            models_dir: Path to the root models/ directory containing
                        stage1/, stage2/, stage3/ subdirectories.
        """
        self.models_dir   = Path(models_dir)
        self.stage1_model: Any = None
        self.stage2_model: Any = None
        self.stage3_model: Any = None
        self.stage1_meta:  dict[str, Any] = {}
        self.stage2_meta:  dict[str, Any] = {}
        self.stage3_meta:  dict[str, Any] = {}
        self._loaded: bool = False

    # ── Loading ───────────────────────────────────────────────────────────────

    def load_models(self) -> "CreditDecisionPredictor":
        """Load all three stage best-model artifacts from disk.

        Returns:
            self (for chaining).

        Raises:
            FileNotFoundError: If any best_model.pkl artifact is missing.
                               Run the training pipeline first.
        """
        from src.artifacts.model_io import load_metadata, load_model

        for stage in (1, 2, 3):
            pkl  = self.models_dir / f"stage{stage}" / "best_model.pkl"
            meta = self.models_dir / f"stage{stage}" / "best_model.json"

            if not pkl.exists():
                raise FileNotFoundError(
                    f"Stage {stage} best_model.pkl not found: {pkl}\n"
                    f"Run 'python run_pipeline.py --stage stage{stage}' first."
                )

            model    = load_model(pkl)
            metadata = load_metadata(meta) if meta.exists() else {}

            if stage == 1:
                self.stage1_model = model
                self.stage1_meta  = metadata
            elif stage == 2:
                self.stage2_model = model
                self.stage2_meta  = metadata
            else:
                self.stage3_model = model
                self.stage3_meta  = metadata

        self._loaded = True
        return self

    def _ensure_loaded(self) -> None:
        """Lazily trigger model loading on first prediction call."""
        if not self._loaded:
            self.load_models()

    # ── Core prediction methods ───────────────────────────────────────────────

    def predict_approval(
        self,
        applicant_dict: dict[str, Any],
    ) -> dict[str, Any]:
        """Predict credit approval for a single applicant.

        Validates the payload, builds the Stage 1 feature vector, and
        applies the loaded model with the threshold from metadata.

        Args:
            applicant_dict: Application-time feature dict with keys:
                            AGE, INC, ED, MOB, OATL, UTL, AL, OWN, DEL, NSF.
                            Post-account keys EARN/BAL/BK/DEL12 are rejected.

        Returns:
            Dict with keys:
                ``approval_probability`` (float)
                ``approval_decision``    (int: 0 or 1)
                ``threshold``            (float)
                ``threshold_source``     (str: "metadata" or "default")
                ``model_name``           (str or None)

        Raises:
            ValueError: If validation fails (forbidden keys or missing/invalid fields).
        """
        self._ensure_loaded()
        _validate(applicant_dict)

        X = _build_applicant_df(applicant_dict)
        proba = float(self.stage1_model.predict_proba(X)[0, 1])

        threshold, threshold_source = _get_threshold(self.stage1_meta)
        decision  = int(proba >= threshold)
        model_name = self.stage1_meta.get("model_name")

        return {
            "approval_probability": round(proba, 6),
            "approval_decision":    decision,
            "threshold":            round(threshold, 4),
            "threshold_source":     threshold_source,
            "model_name":           model_name,
        }

    def predict_limit(
        self,
        applicant_dict: dict[str, Any],
    ) -> dict[str, Any]:
        """Predict the credit limit tier for an applicant.

        Should only be called after Stage 1 approval is confirmed.
        The function itself does not enforce this — the caller controls
        the approval gate (see ``full_credit_decision``).

        Args:
            applicant_dict: Same application-time feature dict as Stage 1.

        Returns:
            Dict with keys:
                ``predicted_limit``   (str: "L1000" | "L5000" | "L10000")
                ``limit_value``       (int: 1000 | 5000 | 10000)
                ``limit_probabilities``  (dict: class → probability, or None)
                ``model_name``        (str or None)

        Raises:
            ValueError: If validation fails.
        """
        self._ensure_loaded()
        _validate(applicant_dict)

        X = _build_applicant_df(applicant_dict)
        predicted_label = str(self.stage2_model.predict(X)[0])
        limit_value     = _LIMIT_LABEL_TO_VALUE.get(predicted_label, _DEFAULT_LIMIT_VALUE)

        limit_probs = _get_class_probabilities(self.stage2_model, X)
        model_name  = self.stage2_meta.get("model_name")

        return {
            "predicted_limit":    predicted_label,
            "limit_value":        limit_value,
            "limit_probabilities": limit_probs,
            "model_name":         model_name,
        }

    def predict_earn(
        self,
        applicant_dict: dict[str, Any],
        predicted_limit: str | int | None = None,
    ) -> dict[str, Any]:
        """Estimate expected EARN using the Stage 3 model.

        Because Stage 3 was trained on accounts where BAL, BK, and DEL12
        are observed, and these values do not exist for new applicants,
        conservative scenario defaults are applied:

            BAL   = 0, BK = 0, DEL12 = 0,
            LIMIT = predicted_limit (numeric, or 5000 if not provided).

        Args:
            applicant_dict:  Application-time feature dict.
            predicted_limit: Stage 2 limit prediction.  May be:
                             - a string label ("L1000", "L5000", "L10000"),
                             - a numeric value (1000, 5000, 10000), or
                             - None (defaults to 5000).

        Returns:
            Dict with keys:
                ``estimated_earn``    (float)
                ``scenario_defaults`` (dict: the substituted values)
                ``model_name``        (str or None)
                ``note``              (str: mandatory scenario caveat)

        Raises:
            ValueError: If validation fails.
        """
        self._ensure_loaded()
        _validate(applicant_dict)

        limit_value = _resolve_limit_value(predicted_limit)
        scenario    = {**_SCENARIO_DEFAULTS, "LIMIT": limit_value}

        X          = _build_stage3_df(applicant_dict, scenario)
        earn_pred  = float(self.stage3_model.predict(X)[0])
        model_name = self.stage3_meta.get("model_name")

        return {
            "estimated_earn":    round(earn_pred, 4),
            "scenario_defaults": scenario,
            "model_name":        model_name,
            "note":              _EARN_NOTE,
        }

    def full_credit_decision(
        self,
        applicant_dict: dict[str, Any],
    ) -> dict[str, Any]:
        """Run the complete three-stage credit decision for a single applicant.

        Pipeline:
            1. Validate input.
            2. Predict approval (Stage 1).
            3. If rejected → return early with approval result only.
            4. If approved → predict limit (Stage 2).
            5. Estimate EARN using predicted limit and scenario defaults (Stage 3).

        Args:
            applicant_dict: Application-time feature dict (10 keys).

        Returns:
            Dict with keys:
                ``status``          ("approved" or "rejected")
                ``approval``        (approval result dict)
                ``limit``           (limit result dict or None)
                ``earn_estimate``   (earn result dict or None)
                ``notes``           (list of informational strings)
                ``warnings``        (list of warning strings)
                ``model_metadata``  (stage metadata summaries)

        Raises:
            ValueError: On invalid input.
        """
        self._ensure_loaded()
        warnings: list[str] = []
        notes:    list[str] = []

        # ── Step 1: validate ─────────────────────────────────────────────────
        _validate(applicant_dict)

        # ── Step 2: approval ─────────────────────────────────────────────────
        approval = self.predict_approval(applicant_dict)

        if approval["threshold_source"] == "default":
            warnings.append(
                f"Stage 1 threshold defaulted to {_DEFAULT_THRESHOLD}. "
                "Retrain with threshold tuning for a calibrated threshold."
            )

        # ── Step 3: reject path ───────────────────────────────────────────────
        if approval["approval_decision"] == 0:
            notes.append(
                f"Application rejected (approval probability "
                f"{approval['approval_probability']:.4f} < "
                f"threshold {approval['threshold']:.4f}). "
                "Limit and EARN predictions not produced."
            )
            return {
                "status":         "rejected",
                "approval":       approval,
                "limit":          None,
                "earn_estimate":  None,
                "notes":          notes,
                "warnings":       warnings,
                "model_metadata": _build_metadata_summary(
                    self.stage1_meta, self.stage2_meta, self.stage3_meta,
                ),
            }

        # ── Step 4: limit prediction ──────────────────────────────────────────
        notes.append(
            f"Application approved (probability "
            f"{approval['approval_probability']:.4f} >= "
            f"threshold {approval['threshold']:.4f})."
        )
        limit = self.predict_limit(applicant_dict)
        notes.append(
            f"Credit limit tier assigned: {limit['predicted_limit']} "
            f"(${limit['limit_value']:,})."
        )

        # ── Step 5: EARN estimate ─────────────────────────────────────────────
        earn = self.predict_earn(applicant_dict, predicted_limit=limit["limit_value"])
        notes.append(
            f"EARN scenario estimate: ${earn['estimated_earn']:.2f}. "
            "See earn_estimate.note for interpretation caveat."
        )

        return {
            "status":         "approved",
            "approval":       approval,
            "limit":          limit,
            "earn_estimate":  earn,
            "notes":          notes,
            "warnings":       warnings,
            "model_metadata": _build_metadata_summary(
                self.stage1_meta, self.stage2_meta, self.stage3_meta,
            ),
        }


# ─── Module-level convenience API ─────────────────────────────────────────────
#
# A module-level singleton lets callers skip manual instantiation.
# Models are loaded on the first call and reused for all subsequent calls
# within the same Python process.

_DEFAULT_PREDICTOR: CreditDecisionPredictor | None = None


def load_models(
    models_dir: str | Path | None = None,
) -> CreditDecisionPredictor:
    """Load all three stage models and return a ready-to-use predictor.

    Also sets the module-level singleton used by the convenience functions
    ``predict_approval``, ``predict_limit``, ``predict_earn``, and
    ``full_credit_decision``.

    Args:
        models_dir: Root models/ directory.  When None, resolves from
                    config.yaml via ``resolve_path(config, "models_dir")``.

    Returns:
        Loaded ``CreditDecisionPredictor`` instance.

    Raises:
        FileNotFoundError: If any best_model.pkl artifact is missing.
    """
    global _DEFAULT_PREDICTOR  # pylint: disable=global-statement
    if models_dir is None:
        from src.utils.config_loader import load_config, resolve_path
        models_dir = resolve_path(load_config(), "models_dir")
    predictor = CreditDecisionPredictor(models_dir)
    predictor.load_models()
    _DEFAULT_PREDICTOR = predictor
    return predictor


def _get_or_load_predictor() -> CreditDecisionPredictor:
    """Return the singleton predictor, lazily loading from config paths."""
    global _DEFAULT_PREDICTOR  # pylint: disable=global-statement
    if _DEFAULT_PREDICTOR is None or not _DEFAULT_PREDICTOR._loaded:
        _DEFAULT_PREDICTOR = load_models()
    return _DEFAULT_PREDICTOR


def predict_approval(applicant_dict: dict[str, Any]) -> dict[str, Any]:
    """Module-level convenience: predict approval for a single applicant.

    Delegates to the module singleton (loaded lazily from config paths).
    See ``CreditDecisionPredictor.predict_approval`` for full docs.
    """
    return _get_or_load_predictor().predict_approval(applicant_dict)


def predict_limit(applicant_dict: dict[str, Any]) -> dict[str, Any]:
    """Module-level convenience: predict credit limit tier.

    Delegates to the module singleton.
    See ``CreditDecisionPredictor.predict_limit`` for full docs.
    """
    return _get_or_load_predictor().predict_limit(applicant_dict)


def predict_earn(
    applicant_dict: dict[str, Any],
    predicted_limit: str | int | None = None,
) -> dict[str, Any]:
    """Module-level convenience: estimate EARN for a single applicant.

    Delegates to the module singleton.
    See ``CreditDecisionPredictor.predict_earn`` for full docs.
    """
    return _get_or_load_predictor().predict_earn(
        applicant_dict, predicted_limit=predicted_limit
    )


def full_credit_decision(applicant_dict: dict[str, Any]) -> dict[str, Any]:
    """Module-level convenience: run the full three-stage credit decision.

    Delegates to the module singleton.
    See ``CreditDecisionPredictor.full_credit_decision`` for full docs.
    """
    return _get_or_load_predictor().full_credit_decision(applicant_dict)


# ─── Private helpers ──────────────────────────────────────────────────────────


def _validate(payload: dict[str, Any]) -> None:
    """Run input validation; re-raises ValueError with a clear message."""
    from src.data.validator import validate_inference_payload
    validate_inference_payload(payload)


def _build_applicant_df(applicant_dict: dict[str, Any]):
    """Convert an applicant dict → 17-column engineered feature DataFrame.

    Applies base imputation and feature engineering identical to training.
    INC missingness is handled by the imputer (uses the single-row value
    as its own median; the validator ensures INC is present and non-negative).

    Returns:
        Single-row pandas DataFrame with the 17 Stage 1/2 feature columns.
    """
    import pandas as pd
    from src.features.base_features import apply_base_features
    from src.features.stage1_features import get_stage1_feature_columns

    df_raw  = pd.DataFrame([applicant_dict])
    df_feat = apply_base_features(df_raw)
    return df_feat[get_stage1_feature_columns()]


def _build_stage3_df(
    applicant_dict: dict[str, Any],
    scenario: dict[str, float],
):
    """Build a 21-column Stage 3 feature DataFrame using scenario post-account values.

    The scenario dict must contain LIMIT, DEL12, BK, BAL.

    Returns:
        Single-row pandas DataFrame with the 21 Stage 3 feature columns.
    """
    import pandas as pd
    from src.features.base_features import apply_base_features
    from src.features.stage3_features import get_stage3_feature_columns

    df_raw  = pd.DataFrame([applicant_dict])
    df_feat = apply_base_features(df_raw)

    # Inject scenario post-account values
    for col, val in scenario.items():
        df_feat[col] = val

    return df_feat[get_stage3_feature_columns()]


def _get_threshold(meta: dict[str, Any]) -> tuple[float, str]:
    """Extract the Stage 1 decision threshold from metadata.

    Returns:
        (threshold_value, source_description)
    """
    # Prefer the explicit optimal_threshold stored by run_stage1
    if "optimal_threshold" in meta and meta["optimal_threshold"] is not None:
        return float(meta["optimal_threshold"]), "metadata"

    # Fallback: test_metrics may contain the applied threshold
    test_metrics = meta.get("test_metrics", {})
    if "threshold" in test_metrics:
        return float(test_metrics["threshold"]), "metadata"

    return _DEFAULT_THRESHOLD, "default"


def _get_class_probabilities(
    model: Any,
    X,
) -> dict[str, float] | None:
    """Return a label → probability dict from a model's predict_proba output.

    Returns None if the model does not support predict_proba.
    """
    try:
        proba_arr = model.predict_proba(X)[0]
        # Get class labels from the pipeline (works for Pipeline wrapping
        # a VotingClassifier, RandomForestClassifier, etc.)
        classes = _get_model_classes(model)
        if classes is None:
            return None
        return {str(cls): round(float(p), 6) for cls, p in zip(classes, proba_arr)}
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def _get_model_classes(model: Any) -> list | None:
    """Extract class labels from a sklearn Pipeline or estimator."""
    # Direct attribute
    if hasattr(model, "classes_"):
        return list(model.classes_)
    # Last step of a Pipeline
    try:
        last_step = list(model.named_steps.values())[-1]
        if hasattr(last_step, "classes_"):
            return list(last_step.classes_)
    except Exception:  # pylint: disable=broad-exception-caught
        pass
    return None


def _resolve_limit_value(predicted_limit: str | int | None) -> int:
    """Convert a Stage 2 prediction (label or number) to a numeric LIMIT value."""
    if predicted_limit is None:
        return _DEFAULT_LIMIT_VALUE
    if isinstance(predicted_limit, str):
        return _LIMIT_LABEL_TO_VALUE.get(predicted_limit.strip(), _DEFAULT_LIMIT_VALUE)
    try:
        val = int(predicted_limit)
        if val in (1000, 5000, 10000):
            return val
        return _DEFAULT_LIMIT_VALUE
    except (TypeError, ValueError):
        return _DEFAULT_LIMIT_VALUE


def _build_metadata_summary(
    meta1: dict[str, Any],
    meta2: dict[str, Any],
    meta3: dict[str, Any],
) -> dict[str, Any]:
    """Build a compact metadata summary for the output dict."""
    def _pick(meta: dict[str, Any], *keys: str) -> dict[str, Any]:
        return {k: meta[k] for k in keys if k in meta}

    return {
        "stage1": _pick(meta1, "model_name", "stage", "target",
                        "optimal_threshold", "saved_at"),
        "stage2": _pick(meta2, "model_name", "stage", "target",
                        "limit_labels", "saved_at"),
        "stage3": _pick(meta3, "model_name", "stage", "target",
                        "best_val_rmse", "saved_at"),
    }
