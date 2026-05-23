"""Tests for classification metrics, regression metrics, plots, and report builder."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.evaluation.classification_metrics import (
    binary_classification_metrics,
    multiclass_classification_metrics,
    per_class_report,
)
from src.evaluation.confusion_matrix import save_confusion_matrix_plot
from src.evaluation.regression_metrics import regression_metrics
from src.evaluation.report_builder import (
    load_json_report,
    save_json_report,
    save_metrics_table,
)
from src.evaluation.roc_curves import save_binary_roc_curve


# ─── Binary classification metrics ────────────────────────────────────────────


class TestBinaryClassificationMetrics:
    def test_perfect_predictions_accuracy_one(self) -> None:
        y = np.array([0, 1, 0, 1, 1])
        m = binary_classification_metrics(y, y)
        assert m["accuracy"] == pytest.approx(1.0)

    def test_perfect_predictions_f1_one(self) -> None:
        y = np.array([0, 1, 0, 1, 1])
        m = binary_classification_metrics(y, y)
        assert m["f1"] == pytest.approx(1.0)

    def test_perfect_predictions_precision_one(self) -> None:
        y = np.array([0, 1, 0, 1, 1])
        m = binary_classification_metrics(y, y)
        assert m["precision"] == pytest.approx(1.0)

    def test_perfect_predictions_recall_one(self) -> None:
        y = np.array([0, 1, 0, 1, 1])
        m = binary_classification_metrics(y, y)
        assert m["recall"] == pytest.approx(1.0)

    def test_imperfect_metrics_in_valid_range(self) -> None:
        y_true = np.array([0, 1, 0, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 1, 0, 0, 1, 1])
        m = binary_classification_metrics(y_true, y_pred)
        for key in ("accuracy", "precision", "recall", "f1"):
            assert 0.0 <= m[key] <= 1.0

    def test_roc_auc_computed_when_proba_provided(self) -> None:
        y_true = np.array([0, 1, 0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1, 0, 1])
        y_proba = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.95])
        m = binary_classification_metrics(y_true, y_pred, y_proba=y_proba)
        assert m["roc_auc"] is not None
        assert 0.5 <= m["roc_auc"] <= 1.0

    def test_roc_auc_is_none_when_proba_absent(self) -> None:
        y = np.array([0, 1, 0, 1])
        m = binary_classification_metrics(y, y)
        assert m["roc_auc"] is None

    def test_threshold_stored_in_output(self) -> None:
        y = np.array([0, 1, 0, 1])
        m = binary_classification_metrics(y, y, threshold=0.6)
        assert m["threshold"] == pytest.approx(0.6)

    def test_output_has_required_keys(self) -> None:
        y = np.array([0, 1, 0, 1])
        m = binary_classification_metrics(y, y)
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "threshold"):
            assert key in m, f"Missing key: {key}"


# ─── Multiclass classification metrics ────────────────────────────────────────


class TestMulticlassClassificationMetrics:
    @pytest.fixture()
    def perfect_3class(self):
        y = np.array(["L1000", "L5000", "L10000", "L1000", "L5000", "L10000"])
        return y, y

    def test_perfect_accuracy(self, perfect_3class) -> None:
        y, _ = perfect_3class
        m = multiclass_classification_metrics(y, y, class_labels=["L1000", "L5000", "L10000"])
        assert m["accuracy"] == pytest.approx(1.0)

    def test_perfect_macro_f1(self, perfect_3class) -> None:
        y, _ = perfect_3class
        m = multiclass_classification_metrics(y, y, class_labels=["L1000", "L5000", "L10000"])
        assert m["macro_f1"] == pytest.approx(1.0)

    def test_imperfect_metrics_in_valid_range(self) -> None:
        y_true = np.array(["A", "B", "C", "A", "B", "C", "A"])
        y_pred = np.array(["A", "A", "C", "B", "B", "A", "A"])
        m = multiclass_classification_metrics(y_true, y_pred, class_labels=["A", "B", "C"])
        for key in ("accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall"):
            assert 0.0 <= m[key] <= 1.0, f"Out of range: {key}={m[key]}"

    def test_per_class_keys_present(self) -> None:
        y_true = np.array(["A", "B", "C", "A", "B", "C"])
        y_pred = np.array(["A", "B", "C", "A", "B", "A"])
        m = multiclass_classification_metrics(y_true, y_pred, class_labels=["A", "B", "C"])
        assert "per_class" in m
        for cls in ("A", "B", "C"):
            assert cls in m["per_class"]
            for metric in ("precision", "recall", "f1"):
                assert metric in m["per_class"][cls]

    def test_no_crash_when_proba_none(self) -> None:
        y = np.array(["A", "B", "C", "A"])
        multiclass_classification_metrics(y, y, class_labels=["A", "B", "C"])

    def test_class_labels_inferred_when_not_provided(self) -> None:
        y = np.array(["X", "Y", "Z", "X", "Y", "Z"])
        m = multiclass_classification_metrics(y, y)
        assert "per_class" in m
        assert set(m["per_class"].keys()) == {"X", "Y", "Z"}

    def test_output_has_required_keys(self) -> None:
        y = np.array(["A", "B", "C", "A"])
        m = multiclass_classification_metrics(y, y, class_labels=["A", "B", "C"])
        for key in ("accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall", "per_class"):
            assert key in m


# ─── per_class_report ─────────────────────────────────────────────────────────


class TestPerClassReport:
    def test_returns_dict_with_correct_classes(self) -> None:
        y = np.array(["A", "B", "C", "A", "B"])
        result = per_class_report(y, y, class_labels=["A", "B", "C"])
        assert set(result.keys()) == {"A", "B", "C"}

    def test_perfect_predictions_f1_one_per_class(self) -> None:
        y = np.array(["A", "B", "C", "A"])
        result = per_class_report(y, y, class_labels=["A", "B", "C"])
        for cls, metrics in result.items():
            assert metrics["f1"] == pytest.approx(1.0), f"Imperfect F1 for {cls}"


# ─── Regression metrics ───────────────────────────────────────────────────────


class TestRegressionMetrics:
    def test_perfect_predictions_mae_zero(self) -> None:
        y = np.array([1.0, 2.0, 3.0, 4.0])
        m = regression_metrics(y, y)
        assert m["mae"] == pytest.approx(0.0)

    def test_perfect_predictions_rmse_zero(self) -> None:
        y = np.array([1.0, 2.0, 3.0, 4.0])
        m = regression_metrics(y, y)
        assert m["rmse"] == pytest.approx(0.0)

    def test_perfect_predictions_r2_one(self) -> None:
        y = np.array([1.0, 2.0, 3.0, 4.0])
        m = regression_metrics(y, y)
        assert m["r2"] == pytest.approx(1.0)

    def test_perfect_predictions_mean_residual_zero(self) -> None:
        y = np.array([1.0, 2.0, 3.0])
        m = regression_metrics(y, y)
        assert m["mean_residual"] == pytest.approx(0.0)

    def test_imperfect_predictions_positive_mae(self) -> None:
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.5, 2.5, 2.5, 3.5])
        m = regression_metrics(y_true, y_pred)
        assert m["mae"] > 0.0
        assert m["rmse"] > 0.0

    def test_model_name_stored(self) -> None:
        y = np.array([1.0, 2.0])
        m = regression_metrics(y, y, model_name="test_ridge")
        assert m["model_name"] == "test_ridge"

    def test_output_has_required_keys(self) -> None:
        y = np.array([1.0, 2.0, 3.0])
        m = regression_metrics(y, y)
        for key in ("mae", "rmse", "r2", "mean_residual", "model_name"):
            assert key in m

    def test_all_values_are_numeric(self) -> None:
        y_true = np.array([10.0, 20.0, 30.0])
        y_pred = np.array([11.0, 19.0, 31.0])
        m = regression_metrics(y_true, y_pred)
        for key in ("mae", "rmse", "r2", "mean_residual"):
            assert isinstance(m[key], float)


# ─── Confusion matrix plot ────────────────────────────────────────────────────


class TestConfusionMatrixPlot:
    def test_creates_png_file(self, tmp_path: Path) -> None:
        y_true = np.array([0, 1, 0, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 0, 0, 1])
        out = tmp_path / "cm.png"
        save_confusion_matrix_plot(y_true, y_pred, labels=[0, 1], output_path=out)
        assert out.exists()

    def test_creates_non_empty_file(self, tmp_path: Path) -> None:
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        out = tmp_path / "cm.png"
        save_confusion_matrix_plot(y_true, y_pred, labels=[0, 1], output_path=out)
        assert out.stat().st_size > 0

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        out = tmp_path / "a" / "b" / "cm.png"
        save_confusion_matrix_plot(y_true, y_pred, labels=[0, 1], output_path=out)
        assert out.exists()

    def test_three_class_confusion_matrix(self, tmp_path: Path) -> None:
        y_true = np.array(["A", "B", "C", "A", "B", "C"])
        y_pred = np.array(["A", "A", "C", "B", "B", "C"])
        out = tmp_path / "cm3.png"
        save_confusion_matrix_plot(
            y_true, y_pred, labels=["A", "B", "C"], output_path=out, title="3-class"
        )
        assert out.exists() and out.stat().st_size > 0


# ─── ROC curve plot ───────────────────────────────────────────────────────────


class TestRocCurvePlot:
    def test_creates_png_file(self, tmp_path: Path) -> None:
        y_true = np.array([0, 1, 0, 1, 0, 1])
        y_proba = np.array([0.1, 0.9, 0.2, 0.8, 0.15, 0.85])
        out = tmp_path / "roc.png"
        save_binary_roc_curve(y_true, y_proba, output_path=out)
        assert out.exists()

    def test_creates_non_empty_file(self, tmp_path: Path) -> None:
        y_true = np.array([0, 1, 0, 1, 0, 1])
        y_proba = np.array([0.1, 0.9, 0.2, 0.8, 0.15, 0.85])
        out = tmp_path / "roc.png"
        save_binary_roc_curve(y_true, y_proba, output_path=out)
        assert out.stat().st_size > 0

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        y_true = np.array([0, 1, 0, 1])
        y_proba = np.array([0.2, 0.8, 0.3, 0.7])
        out = tmp_path / "x" / "y" / "roc.png"
        save_binary_roc_curve(y_true, y_proba, output_path=out)
        assert out.exists()

    def test_custom_title_does_not_crash(self, tmp_path: Path) -> None:
        y_true = np.array([0, 1, 0, 1])
        y_proba = np.array([0.2, 0.8, 0.3, 0.7])
        out = tmp_path / "roc_titled.png"
        save_binary_roc_curve(y_true, y_proba, output_path=out, title="Stage 1 ROC")
        assert out.exists()


# ─── Report builder ───────────────────────────────────────────────────────────


class TestJsonReport:
    def test_roundtrip_preserves_content(self, tmp_path: Path) -> None:
        report = {"stage": 1, "best_model": "rf", "accuracy": 0.92}
        path = tmp_path / "report.json"
        save_json_report(report, path)
        loaded = load_json_report(path)
        assert loaded["stage"] == 1
        assert loaded["best_model"] == "rf"
        assert loaded["accuracy"] == pytest.approx(0.92)

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        path = tmp_path / "a" / "b" / "report.json"
        save_json_report({"k": "v"}, path)
        assert path.exists()

    def test_is_pretty_printed(self, tmp_path: Path) -> None:
        path = tmp_path / "report.json"
        save_json_report({"a": 1, "b": 2}, path)
        raw = path.read_text()
        assert "\n" in raw  # indented JSON, not single line

    def test_load_missing_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_json_report(tmp_path / "missing.json")

    def test_nested_dict_preserved(self, tmp_path: Path) -> None:
        report = {"models": {"lr": {"f1": 0.85}, "rf": {"f1": 0.91}}}
        path = tmp_path / "report.json"
        save_json_report(report, path)
        loaded = load_json_report(path)
        assert loaded["models"]["rf"]["f1"] == pytest.approx(0.91)


class TestMetricsTable:
    def test_creates_csv_file(self, tmp_path: Path) -> None:
        metrics = [
            {"model": "lr", "accuracy": 0.80, "f1": 0.79},
            {"model": "rf", "accuracy": 0.85, "f1": 0.84},
        ]
        path = tmp_path / "metrics.csv"
        save_metrics_table(metrics, path)
        assert path.exists()

    def test_csv_has_correct_columns(self, tmp_path: Path) -> None:
        import csv as csv_mod
        metrics = [
            {"model": "lr", "accuracy": 0.80},
            {"model": "rf", "accuracy": 0.85},
        ]
        path = tmp_path / "metrics.csv"
        save_metrics_table(metrics, path)
        with open(path, newline="") as fh:
            reader = csv_mod.DictReader(fh)
            header = reader.fieldnames
        assert "model" in header
        assert "accuracy" in header

    def test_csv_has_correct_row_count(self, tmp_path: Path) -> None:
        import csv as csv_mod
        metrics = [{"m": "a"}, {"m": "b"}, {"m": "c"}]
        path = tmp_path / "m.csv"
        save_metrics_table(metrics, path)
        with open(path, newline="") as fh:
            rows = list(csv_mod.DictReader(fh))
        assert len(rows) == 3

    def test_empty_metrics_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="empty"):
            save_metrics_table([], tmp_path / "empty.csv")

    def test_missing_keys_written_as_empty(self, tmp_path: Path) -> None:
        import csv as csv_mod
        metrics = [
            {"model": "lr", "accuracy": 0.80},
            {"model": "rf"},                        # missing "accuracy"
        ]
        path = tmp_path / "sparse.csv"
        save_metrics_table(metrics, path)
        with open(path, newline="") as fh:
            rows = list(csv_mod.DictReader(fh))
        assert rows[1]["accuracy"] == ""  # missing value written as empty
