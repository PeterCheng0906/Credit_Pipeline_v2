"""Stage 2 pipeline: Credit Limit Tier Prediction.

Orchestrates the full Stage 2 workflow in deterministic, leakage-safe order:

    1.  Load and validate raw data                   → src/data/loader.py
    2.  Build Stage 2 features (approved only)       → src/features/stage2_features.py
    3.  Encode LIMIT target as string labels          → L1000 / L5000 / L10000
    4.  Split into train / val / test (stratified)   → src/data/splitter.py
    5.  Save original (unbalanced) splits to disk    → src/data/splitter.py
    6.  Oversample training data only                → src/training/resampler.py
    7.  Train all candidate models on balanced train → src/models/stage2/
    8.  Evaluate all models on unmodified val set
    9.  Select best model by validation macro-F1
    10. Evaluate best model on locked test set
    11. Save every model artifact                    → src/artifacts/model_io.py
    12. Save best model as best_model.pkl            → src/artifacts/model_io.py
    13. Save confusion matrix + model comparison     → src/evaluation/
    14. Save stage2_report.json and metrics CSV      → src/evaluation/report_builder.py

Critical leakage guarantees:
    - Forbidden columns [EARN, BAL, BK, DEL12, ACCEPT] never appear in X.
    - LIMIT column only appears as the target y, never as a feature.
    - Resampling is applied ONLY to training data, after the split.
    - Validation and test class distributions are never altered.

Usage:
    python pipelines/run_stage2.py
    cla-stage2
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
from src.evaluation.classification_metrics import multiclass_classification_metrics
from src.evaluation.confusion_matrix import save_confusion_matrix_plot
from src.evaluation.report_builder import build_stage_report, save_metrics_table
from src.features.stage2_features import (
    build_stage2_features,
    encode_limit_target,
    get_stage2_feature_columns,
)
from src.training.resampler import oversample_training_set
from src.utils.config_loader import load_config, resolve_path
from src.utils.logger import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)

# Ordered LIMIT class labels — used consistently for metrics and plots
LIMIT_LABELS: list[str] = ["L1000", "L5000", "L10000"]


# ─── Public entry point ───────────────────────────────────────────────────────


def run_stage2_pipeline(
    data_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    include_svm: bool = True,
) -> dict[str, Any]:
    """Execute the full Stage 2 training and evaluation workflow.

    Args:
        data_path:   Override for the raw CSV path (used in tests / CI).
        output_dir:  Override for all output directories.  When None the paths
                     come from config.yaml.
        include_svm: Whether to include the SVC model.  Set False to skip it
                     when runtime is a concern on large datasets.

    Returns:
        Stage 2 evaluation report dict (also written to disk as JSON).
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
    logger.info("Stage 2 — Credit Limit Tier Prediction")
    logger.info("=" * 60)
    logger.info("Random seed: %d", seed)

    # ── Step 1: Load raw data ─────────────────────────────────────────────────
    logger.info("[1/14] Loading raw data …")
    df = load_raw_data(path=data_path)
    logger.info("       %d rows × %d columns", *df.shape)

    # ── Step 2: Build Stage 2 features (approved only) ────────────────────────
    logger.info("[2/14] Building Stage 2 features (approved applicants only) …")
    X, y_raw = build_stage2_features(df)
    logger.info("       Approved population: %d rows × %d feature cols",
                *X.shape)

    # ── Step 3: Encode target as string labels ────────────────────────────────
    logger.info("[3/14] Encoding LIMIT target as string labels …")
    y = encode_limit_target(y_raw.astype(int))
    logger.info("       Class distribution: %s", dict(y.value_counts().sort_index()))

    feature_cols = get_stage2_feature_columns()

    # ── Step 4+5: Split and save ──────────────────────────────────────────────
    logger.info("[4/14] Splitting train / val / test (stratified on LIMIT) …")
    df_stage2 = X.copy()
    df_stage2["LIMIT"] = y.values

    split_cfg = config["splits"]
    train_df, val_df, test_df = train_val_test_split_df(
        df_stage2,
        target_col="LIMIT",
        train_size=split_cfg["train_ratio"],
        val_size=split_cfg["val_ratio"],
        test_size=split_cfg["test_ratio"],
        stratify=True,
        random_seed=seed,
    )
    save_splits(train_df, val_df, test_df, splits_dir, "stage2")
    logger.info("       train=%d  val=%d  test=%d",
                len(train_df), len(val_df), len(test_df))

    X_train = train_df[feature_cols]
    y_train = train_df["LIMIT"]
    X_val   = val_df[feature_cols]
    y_val   = val_df["LIMIT"]
    X_test  = test_df[feature_cols]
    y_test  = test_df["LIMIT"]

    # ── Step 6: Record pre-resampling distribution, then oversample ───────────
    logger.info("[5/14] Recording original train class distribution …")
    orig_train_dist = dict(y_train.value_counts().sort_index())
    logger.info("       Pre-resample train dist:  %s", orig_train_dist)

    logger.info("[6/14] Oversampling training data (val/test untouched) …")
    X_train_res, y_train_res = oversample_training_set(
        X_train, y_train,
        strategy=config.get("stages", {}).get("stage2", {})
                       .get("resampling", {}).get("strategy", "auto"),
        random_seed=seed,
    )
    post_train_dist = dict(
        zip(*np.unique(np.asarray(y_train_res), return_counts=True))
    )
    logger.info("       Post-resample train dist: %s  (%d total)",
                post_train_dist, len(y_train_res))
    logger.info("       Val  dist (unchanged):   %s", dict(y_val.value_counts().sort_index()))
    logger.info("       Test dist (unchanged):   %s", dict(y_test.value_counts().sort_index()))

    # ── Step 7+8: Build candidates, train, evaluate on val ────────────────────
    logger.info("[7/14] Building model candidates …")
    model_candidates = _build_model_candidates(config, seed, include_svm)
    logger.info("       Candidates: %s", list(model_candidates.keys()))

    logger.info("[8/14] Training and evaluating models …")
    val_results:    dict[str, dict[str, Any]] = {}
    trained_models: dict[str, Any]            = {}

    for name, pipeline in model_candidates.items():
        logger.info("       Training %-25s …", name)
        try:
            pipeline.fit(X_train_res, y_train_res)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("       %-25s  FAILED to fit: %s — skipping.", name, exc)
            continue

        trained_models[name] = pipeline
        y_val_pred = pipeline.predict(X_val)

        try:
            y_val_proba = pipeline.predict_proba(X_val)
        except Exception:  # pylint: disable=broad-exception-caught
            y_val_proba = None

        val_metrics = multiclass_classification_metrics(
            np.asarray(y_val), y_val_pred,
            y_proba=y_val_proba,
            class_labels=LIMIT_LABELS,
        )
        val_results[name] = val_metrics

        logger.info(
            "         val  acc=%.3f  macro_f1=%.3f  wt_f1=%.3f",
            val_metrics["accuracy"],
            val_metrics["macro_f1"],
            val_metrics["weighted_f1"],
        )

        # Persist individual model artifact
        save_model(
            pipeline,
            models_dir / "stage2" / f"{name}.pkl",
            metadata={
                "model_name":      name,
                "stage":           2,
                "target":          "LIMIT",
                "feature_columns": feature_cols,
                "val_metrics":     val_metrics,
                "limit_labels":    LIMIT_LABELS,
            },
        )

    if not val_results:
        raise RuntimeError("All Stage 2 models failed to fit. Check training data.")

    # ── Step 9: Select best model by validation macro-F1 ──────────────────────
    logger.info("[9/14] Selecting best model by validation macro-F1 …")
    best_name  = max(val_results, key=lambda n: val_results[n]["macro_f1"])
    best_model = trained_models[best_name]
    best_val_f1 = val_results[best_name]["macro_f1"]
    logger.info("       Best: %-25s  (val macro-F1 = %.4f)", best_name, best_val_f1)

    # ── Step 10: Evaluate best model on locked test set ───────────────────────
    logger.info("[10/14] Evaluating best model on locked test set …")
    y_test_pred = best_model.predict(X_test)
    try:
        y_test_proba = best_model.predict_proba(X_test)
    except Exception:  # pylint: disable=broad-exception-caught
        y_test_proba = None

    test_metrics = multiclass_classification_metrics(
        np.asarray(y_test), y_test_pred,
        y_proba=y_test_proba,
        class_labels=LIMIT_LABELS,
    )
    logger.info(
        "       test acc=%.3f  macro_f1=%.3f  wt_f1=%.3f",
        test_metrics["accuracy"],
        test_metrics["macro_f1"],
        test_metrics["weighted_f1"],
    )

    # ── Step 11: Save best model ──────────────────────────────────────────────
    logger.info("[11/14] Saving best model artifact …")
    save_best_model(
        stage=2,
        model=best_model,
        models_dir=models_dir,
        metadata={
            "model_name":      best_name,
            "stage":           2,
            "target":          "LIMIT",
            "feature_columns": feature_cols,
            "limit_labels":    LIMIT_LABELS,
            "best_val_macro_f1": best_val_f1,
            "test_metrics":    test_metrics,
        },
    )

    # ── Step 12: Save figures ─────────────────────────────────────────────────
    logger.info("[12/14] Saving figures …")

    save_confusion_matrix_plot(
        np.asarray(y_test), y_test_pred,
        labels=LIMIT_LABELS,
        output_path=figures_dir / "stage2_confusion.png",
        title=f"Stage 2 Limit Tier — {best_name}",
    )

    _save_model_comparison_plot(val_results, figures_dir / "stage2_model_comparison.png")

    try:
        _save_class_distribution_plot(
            orig_train_dist, post_train_dist,
            dict(y_val.value_counts().sort_index()),
            dict(y_test.value_counts().sort_index()),
            figures_dir / "stage2_class_distribution.png",
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("class distribution plot skipped: %s", exc)

    # ── Step 13: Build report and CSV ─────────────────────────────────────────
    logger.info("[13/14] Writing evaluation report …")

    all_model_metrics: dict[str, dict[str, Any]] = {}
    csv_rows: list[dict[str, Any]] = []

    for name, vm in val_results.items():
        entry   = {f"val_{k}": v for k, v in vm.items() if k != "per_class"}
        csv_row = {"model": name, **entry}
        if name == best_name:
            entry.update({f"test_{k}": v for k, v in test_metrics.items() if k != "per_class"})
            csv_row.update({f"test_{k}": v for k, v in test_metrics.items() if k != "per_class"})
        all_model_metrics[name] = entry
        csv_rows.append(csv_row)

    run_metadata: dict[str, Any] = {
        "run_timestamp": datetime.datetime.now().isoformat(),
        "data_shape": {
            "approved_total": len(X),
            "train":          len(X_train),
            "val":            len(X_val),
            "test":           len(X_test),
            "train_resampled": int(len(y_train_res)),
        },
        "feature_list":       feature_cols,
        "limit_labels":       LIMIT_LABELS,
        "orig_train_dist":    {str(k): int(v) for k, v in orig_train_dist.items()},
        "post_resample_dist": {str(k): int(v) for k, v in post_train_dist.items()},
        "best_val_macro_f1":  best_val_f1,
    }

    report = build_stage_report(
        stage=2,
        model_metrics=all_model_metrics,
        best_model_name=best_name,
        metadata=run_metadata,
        reports_dir=reports_dir,
    )

    save_metrics_table(csv_rows, tables_dir / "stage2_metrics.csv")

    logger.info("[14/14] Stage 2 complete.")
    logger.info("        Best model     : %s",  best_name)
    logger.info("        Test macro-F1  : %.4f", test_metrics["macro_f1"])
    logger.info("        Test wt-F1     : %.4f", test_metrics["weighted_f1"])
    logger.info("        Test accuracy  : %.4f", test_metrics["accuracy"])
    logger.info("        Report         : %s/stage2_report.json", reports_dir)

    return report


# ─── Private helpers ──────────────────────────────────────────────────────────


def _build_model_candidates(
    config: dict[str, Any],
    seed: int,
    include_svm: bool = True,
) -> dict[str, Any]:
    """Instantiate all Stage 2 model pipelines from their factory modules."""
    from src.models.stage2.ensemble import build_pipeline as build_ens
    from src.models.stage2.gradient_boosting import build_pipeline as build_gb
    from src.models.stage2.multinomial_lr import build_pipeline as build_lr
    from src.models.stage2.neural_net import build_pipeline as build_mlp
    from src.models.stage2.random_forest import build_pipeline as build_rf

    candidates: dict[str, Any] = {
        "multinomial_lr":    build_lr(random_seed=seed, config=config),
        "random_forest":     build_rf(random_seed=seed, config=config),
        "gradient_boosting": build_gb(random_seed=seed, config=config),
        "neural_net":        build_mlp(random_seed=seed, config=config),
        "ensemble":          build_ens(random_seed=seed, config=config),
    }

    if include_svm:
        try:
            from src.models.stage2.svm import build_pipeline as build_svm
            candidates["svm"] = build_svm(random_seed=seed, config=config)
            logger.info("SVM included in candidates.")
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("SVM factory failed — skipping: %s", exc)

    return candidates


def _save_model_comparison_plot(
    val_results: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    """Save a horizontal bar chart of validation macro-F1 per model."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    names  = list(val_results.keys())
    scores = [val_results[n]["macro_f1"] for n in names]

    # Sort ascending for cleaner bar chart
    order  = sorted(range(len(names)), key=lambda i: scores[i])
    names  = [names[i] for i in order]
    scores = [scores[i] for i in order]

    colours = ["#c0392b" if s == max(scores) else "#2980b9" for s in scores]

    fig, ax = plt.subplots(figsize=(9, max(3, len(names) * 0.65 + 1)))
    bars = ax.barh(names, scores, color=colours, edgecolor="white", height=0.55)
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    ax.set_xlabel("Validation macro-F1")
    ax.set_title("Stage 2 — Model Comparison (validation macro-F1)")
    ax.set_xlim([0, 1.05])
    plt.tight_layout()
    fig.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def _save_class_distribution_plot(
    orig_train: dict,
    resampled_train: dict,
    val_dist: dict,
    test_dist: dict,
    output_path: Path,
) -> None:
    """Save a grouped bar chart of class distributions across splits."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels_all = sorted(set(orig_train) | set(resampled_train) | set(val_dist) | set(test_dist),
                        key=str)
    x = np.arange(len(labels_all))
    w = 0.2

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 1.5*w, [orig_train.get(l, 0)      for l in labels_all], w, label="Train (orig)")
    ax.bar(x - 0.5*w, [resampled_train.get(l, 0) for l in labels_all], w,
           label="Train (resampled)")
    ax.bar(x + 0.5*w, [val_dist.get(l, 0)          for l in labels_all], w, label="Val")
    ax.bar(x + 1.5*w, [test_dist.get(l, 0)         for l in labels_all], w, label="Test")

    ax.set_xticks(x)
    ax.set_xticklabels([str(l) for l in labels_all])
    ax.set_ylabel("Count")
    ax.set_title("Stage 2 — LIMIT Class Distribution Across Splits")
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# ─── CLI entry point ──────────────────────────────────────────────────────────


def main() -> None:
    """Execute the Stage 2 credit limit tier prediction pipeline (CLI entry)."""
    run_stage2_pipeline()


if __name__ == "__main__":
    main()
