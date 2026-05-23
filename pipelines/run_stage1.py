"""Stage 1 pipeline: Credit Approval Prediction.

Orchestrates the full Stage 1 workflow in deterministic, leakage-safe order:

    1.  Load and validate raw data            → src/data/loader.py
    2.  Build leakage-safe Stage 1 features   → src/features/stage1_features.py
    3.  Split into train / val / test          → src/data/splitter.py
    4.  Save splits to data/splits/            → src/data/splitter.py
    5.  Train all candidate models             → src/models/stage1/
    6.  Select best model by validation AUC
    7.  Tune classification threshold on VAL   → src/training/threshold_tuner.py
    8.  Lock threshold; evaluate on TEST       → src/evaluation/classification_metrics.py
    9.  Save every model artifact              → src/artifacts/model_io.py
    10. Save best model as best_model.pkl      → src/artifacts/model_io.py
    11. Save confusion matrix & ROC curve      → src/evaluation/confusion_matrix.py
                                               → src/evaluation/roc_curves.py
    12. Save stage1_report.json & metrics CSV  → src/evaluation/report_builder.py

Leakage guarantee:
    build_stage1_features() enforces that EARN, BAL, BK, DEL12, LIMIT never
    appear in the feature matrix X.  This is checked at runtime with a
    ValueError guard.

Usage:
    python pipelines/run_stage1.py
    # or after pip install -e .:
    cla-stage1
"""
from __future__ import annotations

import datetime
import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable when run as a script (not as installed package).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.artifacts.model_io import save_best_model, save_model
from src.data.loader import load_raw_data
from src.data.splitter import save_splits, train_val_test_split_df
from src.evaluation.classification_metrics import binary_classification_metrics
from src.evaluation.confusion_matrix import save_confusion_matrix_plot
from src.evaluation.report_builder import build_stage_report, save_metrics_table
from src.evaluation.roc_curves import save_binary_roc_curve
from src.features.stage1_features import build_stage1_features, get_stage1_feature_columns
from src.training.threshold_tuner import select_optimal_threshold
from src.utils.config_loader import load_config, resolve_path
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)


# ─── Public entry points ──────────────────────────────────────────────────────


def run_stage1_pipeline(
    data_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the full Stage 1 training and evaluation workflow.

    Args:
        data_path:  Override for the raw CSV path (used in tests / CI).
                    When None, resolves from config["paths"]["raw_data"].
        output_dir: Override for all output directories (models, reports, splits,
                    figures). When None, resolves each path from config.yaml.
                    Useful for tests that write to a tmp_path.

    Returns:
        Stage 1 evaluation report dict (also written to disk as JSON).
    """
    config = load_config()
    seed   = config["random_seed"]
    set_seed(seed)

    # ── Resolve output paths ──────────────────────────────────────────────────
    if output_dir is not None:
        out = Path(output_dir)
        splits_dir  = out / "splits"
        models_dir  = out / "models"
        reports_dir = out / "reports"
        figures_dir = out / "reports" / "figures"
        tables_dir  = out / "reports" / "tables"
    else:
        splits_dir  = resolve_path(config, "splits_dir")
        models_dir  = resolve_path(config, "models_dir")
        reports_dir = resolve_path(config, "reports_dir")
        figures_dir = resolve_path(config, "figures_dir")
        tables_dir  = reports_dir / "tables"

    logger.info("=" * 60)
    logger.info("Stage 1 — Credit Approval Prediction")
    logger.info("=" * 60)
    logger.info("Random seed: %d", seed)

    # ── Step 1: Load data ─────────────────────────────────────────────────────
    logger.info("[1/12] Loading raw data …")
    df = load_raw_data(path=data_path)
    logger.info("       Loaded %d rows × %d columns", *df.shape)

    # ── Step 2: Build Stage 1 features ───────────────────────────────────────
    logger.info("[2/12] Building Stage 1 features …")
    X, y = build_stage1_features(df)
    feature_cols = get_stage1_feature_columns()
    logger.info("       Feature matrix: %d rows × %d cols", *X.shape)
    logger.info("       Class distribution — %s",
                dict(y.value_counts().sort_index()))

    # ── Step 3+4: Split and save ──────────────────────────────────────────────
    logger.info("[3/12] Splitting train / val / test …")
    df_stage1 = X.copy()
    df_stage1["ACCEPT"] = y.values   # y has same index as X; .values avoids collision

    split_cfg = config["splits"]
    train_df, val_df, test_df = train_val_test_split_df(
        df_stage1,
        target_col="ACCEPT",
        train_size=split_cfg["train_ratio"],
        val_size=split_cfg["val_ratio"],
        test_size=split_cfg["test_ratio"],
        stratify=True,
        random_seed=seed,
    )
    save_splits(train_df, val_df, test_df, splits_dir, "stage1")
    logger.info("       train=%d  val=%d  test=%d",
                len(train_df), len(val_df), len(test_df))

    X_train = train_df[feature_cols]
    y_train = train_df["ACCEPT"]
    X_val   = val_df[feature_cols]
    y_val   = val_df["ACCEPT"]
    X_test  = test_df[feature_cols]
    y_test  = test_df["ACCEPT"]

    # ── Step 5: Build model candidates ───────────────────────────────────────
    logger.info("[4/12] Building model candidates …")
    model_candidates = _build_model_candidates(config, seed)
    logger.info("       Candidates: %s", list(model_candidates.keys()))

    # ── Step 6: Train every model; evaluate on val ────────────────────────────
    logger.info("[5/12] Training models …")
    val_results:    dict[str, dict[str, Any]] = {}
    trained_models: dict[str, Any]            = {}

    for name, pipeline in model_candidates.items():
        logger.info("       Training %-20s …", name)
        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline

        y_val_pred = pipeline.predict(X_val)
        val_metrics = _eval_binary(y_val, y_val_pred, pipeline, X_val)
        val_results[name] = val_metrics

        logger.info(
            "         val  acc=%.3f  prec=%.3f  rec=%.3f  f1=%.3f  auc=%s",
            val_metrics["accuracy"],
            val_metrics["precision"],
            val_metrics["recall"],
            val_metrics["f1"],
            f"{val_metrics['roc_auc']:.3f}" if val_metrics["roc_auc"] is not None else "n/a",
        )

        # Persist every model with its val metadata
        save_model(
            pipeline,
            models_dir / "stage1" / f"{name}.pkl",
            metadata={
                "model_name":      name,
                "stage":           1,
                "target":          "ACCEPT",
                "feature_columns": feature_cols,
                "val_metrics":     val_metrics,
            },
        )

    # ── Step 7: Select best model by val ROC AUC ──────────────────────────────
    logger.info("[6/12] Selecting best model …")
    best_name = max(val_results, key=lambda n: _primary_score(val_results[n]))
    best_model = trained_models[best_name]
    best_val_score = _primary_score(val_results[best_name])
    logger.info(
        "       Best: %-20s  (val score = %.4f)", best_name, best_val_score
    )

    # ── Step 8: Tune threshold on validation set ──────────────────────────────
    logger.info("[7/12] Tuning decision threshold on validation set …")
    y_val_proba_best = _get_proba(best_model, X_val)
    best_threshold: float

    if y_val_proba_best is not None:
        best_threshold = select_optimal_threshold(
            y_val.values,
            y_val_proba_best,
            metric="f1",
            save_path=figures_dir / "stage1_threshold_curve.png",
        )
    else:
        best_threshold = 0.5
        logger.warning("       predict_proba unavailable — using default threshold=0.50")

    logger.info("       Optimal threshold: %.2f", best_threshold)

    # ── Step 9: Evaluate best model on locked test set ────────────────────────
    logger.info("[8/12] Evaluating on test set with threshold=%.2f …", best_threshold)
    y_test_proba = _get_proba(best_model, X_test)

    if y_test_proba is not None:
        y_test_pred = (y_test_proba >= best_threshold).astype(int)
    else:
        y_test_pred = best_model.predict(X_test)
        y_test_proba = None

    test_metrics = _eval_binary(
        y_test, y_test_pred, best_model, X_test,
        proba_override=y_test_proba,
        threshold=best_threshold,
    )
    logger.info(
        "       test acc=%.3f  prec=%.3f  rec=%.3f  f1=%.3f  auc=%s  thr=%.2f",
        test_metrics["accuracy"],
        test_metrics["precision"],
        test_metrics["recall"],
        test_metrics["f1"],
        f"{test_metrics['roc_auc']:.3f}" if test_metrics["roc_auc"] is not None else "n/a",
        best_threshold,
    )

    # ── Step 10: Save best model ──────────────────────────────────────────────
    logger.info("[9/12] Saving best model artifact …")
    save_best_model(
        stage=1,
        model=best_model,
        models_dir=models_dir,
        metadata={
            "model_name":        best_name,
            "stage":             1,
            "target":            "ACCEPT",
            "feature_columns":   feature_cols,
            "optimal_threshold": best_threshold,
            "val_score":         best_val_score,
            "test_metrics":      test_metrics,
        },
    )

    # ── Step 11: Save figures ─────────────────────────────────────────────────
    logger.info("[10/12] Saving confusion matrix and ROC curve …")

    y_test_int = y_test.values.astype(int)
    save_confusion_matrix_plot(
        y_test_int,
        y_test_pred,
        labels=[0, 1],
        output_path=figures_dir / "stage1_confusion.png",
        title=f"Stage 1 Approval — {best_name} (threshold={best_threshold:.2f})",
    )

    if y_test_proba is not None:
        try:
            save_binary_roc_curve(
                y_test_int,
                y_test_proba,
                output_path=figures_dir / "stage1_roc.png",
                title=f"Stage 1 ROC — {best_name}",
            )
        except ValueError as exc:
            logger.warning("ROC curve skipped: %s", exc)

    # ── Step 12: Build report & CSV ───────────────────────────────────────────
    logger.info("[11/12] Writing evaluation report …")

    all_model_metrics: dict[str, dict[str, Any]] = {}
    csv_rows: list[dict[str, Any]] = []

    for name, vm in val_results.items():
        entry   = {f"val_{k}": v for k, v in vm.items()}
        csv_row = {"model": name, **entry}
        if name == best_name:
            entry.update({f"test_{k}": v for k, v in test_metrics.items()})
            csv_row.update({f"test_{k}": v for k, v in test_metrics.items()})
        all_model_metrics[name] = entry
        csv_rows.append(csv_row)

    run_metadata: dict[str, Any] = {
        "run_timestamp":   datetime.datetime.now().isoformat(),
        "data_shape":      {
            "train": len(X_train),
            "val":   len(X_val),
            "test":  len(X_test),
        },
        "feature_list":    feature_cols,
        "optimal_threshold": best_threshold,
        "best_val_score":  best_val_score,
    }

    report = build_stage_report(
        stage=1,
        model_metrics=all_model_metrics,
        best_model_name=best_name,
        metadata=run_metadata,
        reports_dir=reports_dir,
    )

    save_metrics_table(csv_rows, tables_dir / "stage1_metrics.csv")

    logger.info("[12/12] Stage 1 complete.")
    logger.info("        Best model : %s",  best_name)
    logger.info("        Threshold  : %.2f", best_threshold)
    logger.info("        Test F1    : %.4f", test_metrics["f1"])
    logger.info("        Test AUC   : %s",
                f"{test_metrics['roc_auc']:.4f}"
                if test_metrics["roc_auc"] is not None else "n/a")
    logger.info("        Report     : %s/stage1_report.json", reports_dir)

    return report


# ─── Private helpers ──────────────────────────────────────────────────────────


def _build_model_candidates(
    config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Instantiate all Stage 1 model pipelines from their factory modules."""
    from src.models.stage1.decision_tree import build_pipeline as build_dt
    from src.models.stage1.gradient_boosting import build_pipeline as build_gb
    from src.models.stage1.logistic import build_pipeline as build_lr
    from src.models.stage1.random_forest import build_pipeline as build_rf

    candidates: dict[str, Any] = {
        "logistic":           build_lr(random_seed=seed, config=config),
        "decision_tree":      build_dt(random_seed=seed, config=config),
        "random_forest":      build_rf(random_seed=seed, config=config),
        "gradient_boosting":  build_gb(random_seed=seed, config=config),
    }

    # XGBoost is optional — skipped gracefully when not installed.
    try:
        from src.models.stage1.xgboost_model import build_pipeline as build_xgb
        candidates["xgboost"] = build_xgb(random_seed=seed, config=config)
        logger.info("XGBoost available — added to candidate set.")
    except ImportError:
        logger.info("XGBoost not installed — skipping.")

    return candidates


def _get_proba(
    pipeline: Any,
    X: Any,
) -> np.ndarray | None:
    """Return predicted positive-class probabilities, or None on failure."""
    if not hasattr(pipeline, "predict_proba"):
        return None
    try:
        return pipeline.predict_proba(X)[:, 1]
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("predict_proba failed: %s", exc)
        return None


def _eval_binary(
    y_true: Any,
    y_pred: np.ndarray,
    pipeline: Any,
    X: Any,
    proba_override: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary metrics, handling missing probabilities gracefully."""
    if proba_override is not None:
        y_proba = proba_override
    else:
        y_proba = _get_proba(pipeline, X)

    try:
        return binary_classification_metrics(
            np.asarray(y_true), y_pred,
            y_proba=y_proba,
            threshold=threshold,
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Metric computation error: %s — returning zeros.", exc)
        return {
            "accuracy": 0.0, "precision": 0.0, "recall": 0.0,
            "f1": 0.0, "roc_auc": None, "threshold": threshold,
        }


def _primary_score(metrics: dict[str, Any]) -> float:
    """Return the primary selection score (AUC if available, else F1)."""
    auc = metrics.get("roc_auc")
    if auc is not None:
        return float(auc)
    return float(metrics.get("f1", 0.0))


# ─── CLI entry point ──────────────────────────────────────────────────────────


def main() -> None:
    """Execute the Stage 1 credit approval prediction pipeline (CLI entry)."""
    run_stage1_pipeline()


if __name__ == "__main__":
    main()
