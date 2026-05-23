"""Stage 3 pipeline: Earnings Prediction (primary) and PROFIT analysis (secondary).

Orchestrates the full Stage 3 workflow in deterministic, leakage-safe order:

    1.  Load and validate raw data                       → src/data/loader.py
    2.  Build Stage 3 features (accepted accounts)       → src/features/stage3_features.py
    3.  Split into train / val / test (no resampling)    → src/data/splitter.py
    4.  Save splits to disk                              → src/data/splitter.py
    5.  Train all Stage 3 regression candidates          → src/models/stage3/
    6.  Evaluate all models on validation set (RMSE)
    7.  Select best model by validation RMSE (lower = better)
    8.  Evaluate best model on locked test set
    9.  Save every model artifact                        → src/artifacts/model_io.py
    10. Save best model as best_model.pkl                → src/artifacts/model_io.py
    11. Save actual-vs-predicted, residuals, comparison  → src/evaluation/regression_metrics.py
    12. Build stage3_report.json and metrics CSV         → src/evaluation/report_builder.py
    13. PROFIT secondary experiment (retrospective only) → separate profit report

Critical design notes:
    - No resampling — regression targets (EARN) are continuous; SMOTE/oversampling
      is inappropriate.
    - EARN is the deployed prediction target.  PROFIT = EARN − BAL × BK is a
      retrospective business KPI only: BAL and BK are not available at
      application time.
    - Post-account features (LIMIT, DEL12, BAL, BK) ARE permitted in Stage 3
      because they describe account behaviour observed after account opening.

Usage:
    python pipelines/run_stage3.py
    cla-stage3
"""
from __future__ import annotations

import datetime
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.artifacts.model_io import save_best_model, save_model
from src.data.loader import load_raw_data
from src.data.splitter import save_splits, train_val_test_split_df
from src.evaluation.regression_metrics import (
    regression_metrics,
    save_actual_vs_predicted_plot,
    save_residuals_plot,
)
from src.evaluation.report_builder import build_stage_report, save_metrics_table
from src.features.stage3_features import (
    build_stage3_features,
    get_stage3_feature_columns,
)
from src.utils.config_loader import load_config, resolve_path
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)


# ─── Public entry point ───────────────────────────────────────────────────────


def run_stage3_pipeline(
    data_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the full Stage 3 training and evaluation workflow.

    Args:
        data_path:  Override for the raw CSV path (used in tests / CI).
        output_dir: Override for all output directories.  When None the paths
                    come from config.yaml.

    Returns:
        Stage 3 evaluation report dict (also written to disk as JSON).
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
    logger.info("Stage 3 — Earnings / Profitability Prediction")
    logger.info("=" * 60)
    logger.info("Random seed: %d", seed)

    # ── Step 1: Load raw data ─────────────────────────────────────────────────
    logger.info("[1/13] Loading raw data …")
    df = load_raw_data(path=data_path)
    logger.info("       %d rows × %d columns", *df.shape)

    # ── Step 2: Build Stage 3 features (EARN target) ──────────────────────────
    logger.info("[2/13] Building Stage 3 features (accepted accounts) …")
    X, y = build_stage3_features(df, target="EARN")
    logger.info("       Accepted population: %d rows × %d feature cols", *X.shape)
    logger.info("       EARN range: [%.2f, %.2f]  mean=%.2f",
                float(y.min()), float(y.max()), float(y.mean()))

    feature_cols = get_stage3_feature_columns()

    # ── Step 3+4: Split and save (no resampling for regression) ──────────────
    logger.info("[3/13] Splitting train / val / test (stratification skipped for regression) …")
    df_stage3 = X.copy()
    df_stage3["EARN"] = y.values

    split_cfg = config["splits"]
    train_df, val_df, test_df = train_val_test_split_df(
        df_stage3,
        target_col="EARN",
        train_size=split_cfg["train_ratio"],
        val_size=split_cfg["val_ratio"],
        test_size=split_cfg["test_ratio"],
        stratify=False,           # continuous target → no stratification
        random_seed=seed,
    )
    save_splits(train_df, val_df, test_df, splits_dir, "stage3")
    logger.info("       train=%d  val=%d  test=%d",
                len(train_df), len(val_df), len(test_df))

    X_train = train_df[feature_cols]
    y_train = train_df["EARN"]
    X_val   = val_df[feature_cols]
    y_val   = val_df["EARN"]
    X_test  = test_df[feature_cols]
    y_test  = test_df["EARN"]

    # ── Step 5: Build candidates ──────────────────────────────────────────────
    logger.info("[4/13] Building model candidates …")
    model_candidates = _build_model_candidates(config, seed)
    logger.info("       Candidates: %s", list(model_candidates.keys()))

    # ── Step 6: Train and evaluate on val ─────────────────────────────────────
    logger.info("[5/13] Training and evaluating models …")
    val_results:    dict[str, dict[str, Any]] = {}
    trained_models: dict[str, Any]            = {}

    for name, pipeline in model_candidates.items():
        logger.info("       Training %-25s …", name)
        try:
            pipeline.fit(X_train, y_train)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("       %-25s  FAILED to fit: %s — skipping.", name, exc)
            continue

        trained_models[name] = pipeline
        y_val_pred = pipeline.predict(X_val)

        val_m = regression_metrics(np.asarray(y_val), y_val_pred, model_name=name)
        val_results[name] = val_m

        logger.info(
            "         val  RMSE=%.4f  MAE=%.4f  R²=%.4f",
            val_m["rmse"], val_m["mae"], val_m["r2"],
        )

        # Persist individual model artifact
        save_model(
            pipeline,
            models_dir / "stage3" / f"{name}.pkl",
            metadata={
                "model_name":      name,
                "stage":           3,
                "target":          "EARN",
                "feature_columns": feature_cols,
                "val_metrics":     val_m,
            },
        )

    if not val_results:
        raise RuntimeError("All Stage 3 models failed to fit. Check training data.")

    # ── Step 7: Select best model by validation RMSE ──────────────────────────
    logger.info("[6/13] Selecting best model by validation RMSE (lower = better) …")
    best_name  = min(val_results, key=lambda n: val_results[n]["rmse"])
    best_model = trained_models[best_name]
    best_val_rmse = val_results[best_name]["rmse"]
    logger.info("       Best: %-25s  (val RMSE = %.4f)", best_name, best_val_rmse)

    # ── Step 8: Evaluate best model on locked test set ────────────────────────
    logger.info("[7/13] Evaluating best model on locked test set …")
    y_test_pred = best_model.predict(X_test)
    test_metrics = regression_metrics(np.asarray(y_test), y_test_pred, model_name=best_name)
    logger.info(
        "       test RMSE=%.4f  MAE=%.4f  R²=%.4f",
        test_metrics["rmse"], test_metrics["mae"], test_metrics["r2"],
    )

    # ── Step 9: Save best model artifact ──────────────────────────────────────
    logger.info("[8/13] Saving best model artifact …")
    save_best_model(
        stage=3,
        model=best_model,
        models_dir=models_dir,
        metadata={
            "model_name":      best_name,
            "stage":           3,
            "target":          "EARN",
            "feature_columns": feature_cols,
            "best_val_rmse":   best_val_rmse,
            "test_metrics":    test_metrics,
        },
    )

    # ── Step 10: Save diagnostic figures ──────────────────────────────────────
    logger.info("[9/13] Saving diagnostic figures …")

    save_actual_vs_predicted_plot(
        np.asarray(y_test), y_test_pred,
        output_path=figures_dir / "stage3_actual_vs_predicted.png",
        title=f"Stage 3 EARN — {best_name} (test set)",
    )

    save_residuals_plot(
        np.asarray(y_test), y_test_pred,
        output_path=figures_dir / "stage3_residuals.png",
        title=f"Stage 3 EARN Residuals — {best_name} (test set)",
    )

    _save_model_comparison_plot(val_results, figures_dir / "stage3_model_comparison.png")

    # ── Step 11: Build report and CSV ─────────────────────────────────────────
    logger.info("[10/13] Writing evaluation report …")

    all_model_metrics: dict[str, dict[str, Any]] = {}
    csv_rows: list[dict[str, Any]] = []

    for name, vm in val_results.items():
        entry   = {f"val_{k}": v for k, v in vm.items() if k != "model_name"}
        csv_row = {"model": name, **entry}
        if name == best_name:
            entry.update({f"test_{k}": v for k, v in test_metrics.items() if k != "model_name"})
            csv_row.update({f"test_{k}": v for k, v in test_metrics.items() if k != "model_name"})
        all_model_metrics[name] = entry
        csv_rows.append(csv_row)

    run_metadata: dict[str, Any] = {
        "run_timestamp":   datetime.datetime.now().isoformat(),
        "primary_target":  "EARN",
        "deployment_note": (
            "EARN model is the deployed predictor. "
            "PROFIT experiment is retrospective business analysis only."
        ),
        "data_shape": {
            "accepted_total": len(X),
            "train":          len(X_train),
            "val":            len(X_val),
            "test":           len(X_test),
        },
        "earn_stats": {
            "min":  float(y.min()),
            "max":  float(y.max()),
            "mean": float(y.mean()),
            "std":  float(y.std()),
        },
        "feature_list":    feature_cols,
        "best_val_rmse":   best_val_rmse,
    }

    report = build_stage_report(
        stage=3,
        model_metrics=all_model_metrics,
        best_model_name=best_name,
        metadata=run_metadata,
        reports_dir=reports_dir,
    )

    save_metrics_table(csv_rows, tables_dir / "stage3_metrics.csv")

    # ── Step 12: PROFIT secondary experiment ──────────────────────────────────
    logger.info("[11/13] Running secondary PROFIT experiment (retrospective only) …")
    profit_report = _run_profit_experiment(
        df=df,
        config=config,
        seed=seed,
        feature_cols=feature_cols,
        models_dir=models_dir,
        reports_dir=reports_dir,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
    )
    logger.info("       PROFIT best model: %s  (val RMSE = %.4f)",
                profit_report.get("best_model", "n/a"),
                profit_report.get("models", {})
                             .get(profit_report.get("best_model", ""), {})
                             .get("val_rmse", float("nan")))

    logger.info("[12/13] Deployment recommendation …")
    logger.info(
        "       Deploy Stage 3 model: '%s'  (EARN predictor, test RMSE=%.4f)",
        best_name, test_metrics["rmse"],
    )
    logger.info(
        "       PROFIT model NOT deployed — BAL and BK are post-account variables "
        "unavailable at application time."
    )

    logger.info("[13/13] Stage 3 complete.")
    logger.info("        Best model (EARN) : %s",   best_name)
    logger.info("        Test RMSE          : %.4f", test_metrics["rmse"])
    logger.info("        Test MAE           : %.4f", test_metrics["mae"])
    logger.info("        Test R²            : %.4f", test_metrics["r2"])
    logger.info("        Report             : %s/stage3_report.json", reports_dir)

    return report


# ─── Private helpers ──────────────────────────────────────────────────────────


def _build_model_candidates(
    config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Instantiate all Stage 3 regression model pipelines."""
    from src.models.stage3.gradient_boosting import build_pipeline as build_gb
    from src.models.stage3.linear import build_pipeline as build_linear
    from src.models.stage3.random_forest import build_pipeline as build_rf
    from src.models.stage3.ridge import build_pipeline as build_ridge

    candidates: dict[str, Any] = {
        "linear_regression": build_linear(random_seed=seed, config=config),
        "ridge":             build_ridge(random_seed=seed, config=config),
        "random_forest":     build_rf(random_seed=seed, config=config),
        "gradient_boosting": build_gb(random_seed=seed, config=config),
    }

    # ElasticNet is optional
    try:
        from src.models.stage3.elastic_net import build_pipeline as build_enet
        candidates["elastic_net"] = build_enet(random_seed=seed, config=config)
        logger.info("ElasticNet included in Stage 3 candidates.")
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.info("ElasticNet skipped: %s", exc)

    return candidates


def _run_profit_experiment(
    df: Any,
    config: dict[str, Any],
    seed: int,
    feature_cols: list[str],
    models_dir: Path,
    reports_dir: Path,
    tables_dir: Path,
    figures_dir: Path,
) -> dict[str, Any]:
    """Train models predicting PROFIT (retrospective KPI, not deployed).

    PROFIT = EARN − BAL × BK.  BAL and BK are post-account outcomes
    and therefore unavailable at new-application time.  This experiment
    exists for portfolio risk analysis only.

    Returns the PROFIT report dict (also written to stage3_profit_report.json).
    """
    try:
        X_p, y_p = build_stage3_features(df, target="PROFIT")
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("PROFIT feature build failed — skipping experiment: %s", exc)
        return {}

    logger.info("       PROFIT population: %d rows", len(X_p))
    logger.info("       PROFIT range: [%.2f, %.2f]  mean=%.2f",
                float(y_p.min()), float(y_p.max()), float(y_p.mean()))

    df_p = X_p.copy()
    df_p["PROFIT"] = y_p.values

    split_cfg = config["splits"]
    try:
        p_train_df, p_val_df, p_test_df = train_val_test_split_df(
            df_p,
            target_col="PROFIT",
            train_size=split_cfg["train_ratio"],
            val_size=split_cfg["val_ratio"],
            test_size=split_cfg["test_ratio"],
            stratify=False,
            random_seed=seed,
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("PROFIT split failed — skipping: %s", exc)
        return {}

    Xp_train = p_train_df[feature_cols]
    yp_train = p_train_df["PROFIT"]
    Xp_val   = p_val_df[feature_cols]
    yp_val   = p_val_df["PROFIT"]
    Xp_test  = p_test_df[feature_cols]
    yp_test  = p_test_df["PROFIT"]

    profit_candidates = _build_model_candidates(config, seed)
    profit_val:     dict[str, dict[str, Any]] = {}
    profit_trained: dict[str, Any]            = {}

    for name, pipeline in profit_candidates.items():
        try:
            pipeline.fit(Xp_train, yp_train)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("PROFIT %-25s  FAILED: %s", name, exc)
            continue

        profit_trained[name] = pipeline
        yp_pred = pipeline.predict(Xp_val)
        m = regression_metrics(np.asarray(yp_val), yp_pred, model_name=name)
        profit_val[name] = m
        logger.info("         PROFIT  %-25s  val RMSE=%.4f  R²=%.4f",
                    name, m["rmse"], m["r2"])

        save_model(
            pipeline,
            models_dir / "stage3" / f"profit_{name}.pkl",
            metadata={"model_name": name, "stage": 3, "target": "PROFIT",
                      "feature_columns": feature_cols, "val_metrics": m},
        )

    if not profit_val:
        logger.warning("All PROFIT models failed — no PROFIT report written.")
        return {}

    best_p_name = min(profit_val, key=lambda n: profit_val[n]["rmse"])
    best_p_rmse = profit_val[best_p_name]["rmse"]

    yp_test_pred = profit_trained[best_p_name].predict(Xp_test)
    profit_test  = regression_metrics(np.asarray(yp_test), yp_test_pred, model_name=best_p_name)

    # Actual-vs-predicted for PROFIT best model
    try:
        save_actual_vs_predicted_plot(
            np.asarray(yp_test), yp_test_pred,
            output_path=figures_dir / "stage3_profit_actual_vs_predicted.png",
            title=f"Stage 3 PROFIT — {best_p_name} (test set)",
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("PROFIT actual-vs-predicted plot skipped: %s", exc)

    profit_model_metrics: dict[str, dict[str, Any]] = {}
    csv_rows: list[dict[str, Any]] = []
    for name, vm in profit_val.items():
        entry   = {f"val_{k}": v for k, v in vm.items() if k != "model_name"}
        csv_row = {"model": name, **entry}
        if name == best_p_name:
            entry.update({f"test_{k}": v for k, v in profit_test.items() if k != "model_name"})
            csv_row.update({f"test_{k}": v for k, v in profit_test.items() if k != "model_name"})
        profit_model_metrics[name] = entry
        csv_rows.append(csv_row)

    profit_metadata: dict[str, Any] = {
        "run_timestamp":    datetime.datetime.now().isoformat(),
        "target":           "PROFIT",
        "deployment_note":  "RETROSPECTIVE ANALYSIS ONLY — not deployed.",
        "definition":       "PROFIT = EARN - BAL * BK",
        "data_shape": {
            "total":  len(X_p),
            "train":  len(Xp_train),
            "val":    len(Xp_val),
            "test":   len(Xp_test),
        },
        "profit_stats": {
            "min":  float(y_p.min()),
            "max":  float(y_p.max()),
            "mean": float(y_p.mean()),
            "std":  float(y_p.std()),
        },
        "best_val_rmse": best_p_rmse,
    }

    from src.evaluation.report_builder import save_json_report
    profit_report: dict[str, Any] = {
        "stage":      "3_profit",
        "target":     "PROFIT",
        "best_model": best_p_name,
        "models":     profit_model_metrics,
        "metadata":   profit_metadata,
    }
    save_json_report(profit_report, reports_dir / "stage3_profit_report.json")
    save_metrics_table(csv_rows, tables_dir / "stage3_profit_metrics.csv")

    return profit_report


def _save_model_comparison_plot(
    val_results: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    """Save a horizontal bar chart of validation RMSE per model (lower = better)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    names  = list(val_results.keys())
    scores = [val_results[n]["rmse"] for n in names]

    # Sort descending so the best (lowest RMSE) appears at top
    order  = sorted(range(len(names)), key=lambda i: scores[i], reverse=True)
    names  = [names[i] for i in order]
    scores = [scores[i] for i in order]

    # Highlight the best model (minimum RMSE) in a different colour
    min_score = min(scores)
    colours = ["#c0392b" if s == min_score else "#2980b9" for s in scores]

    fig, ax = plt.subplots(figsize=(9, max(3, len(names) * 0.65 + 1)))
    bars = ax.barh(names, scores, color=colours, edgecolor="white", height=0.55)
    ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
    ax.set_xlabel("Validation RMSE (lower is better)")
    ax.set_title("Stage 3 — Model Comparison (validation RMSE)")
    plt.tight_layout()
    fig.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# ─── CLI entry point ──────────────────────────────────────────────────────────


def main() -> None:
    """Execute the Stage 3 earnings prediction pipeline (CLI entry)."""
    run_stage3_pipeline()


if __name__ == "__main__":
    main()
