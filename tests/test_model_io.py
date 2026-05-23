"""Tests for src.artifacts.model_io — save/load model and metadata."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.artifacts.model_io import (
    load_metadata,
    load_model,
    save_best_model,
    save_metadata,
    save_model,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def tiny_model() -> LogisticRegression:
    """A small fitted LogisticRegression for I/O tests."""
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [1, 4], [3, 2]])
    y = np.array([0, 1, 0, 1, 0, 1])
    return LogisticRegression(random_state=42).fit(X, y)


@pytest.fixture()
def X_tiny() -> np.ndarray:
    return np.array([[1, 2], [3, 4], [5, 6], [7, 8], [1, 4], [3, 2]])


# ─── save_model / load_model ─────────────────────────────────────────────────


class TestSaveLoadModel:
    def test_save_creates_pkl_file(
        self, tiny_model: LogisticRegression, tmp_path: Path
    ) -> None:
        path = tmp_path / "model.pkl"
        save_model(tiny_model, path)
        assert path.exists()

    def test_save_creates_json_sidecar(
        self, tiny_model: LogisticRegression, tmp_path: Path
    ) -> None:
        path = tmp_path / "model.pkl"
        save_model(tiny_model, path, metadata={"model_name": "lr_test"})
        assert (tmp_path / "model.json").exists()

    def test_load_restores_predictions(
        self,
        tiny_model: LogisticRegression,
        X_tiny: np.ndarray,
        tmp_path: Path,
    ) -> None:
        path = tmp_path / "model.pkl"
        preds_before = tiny_model.predict(X_tiny)
        save_model(tiny_model, path)
        loaded = load_model(path)
        preds_after = loaded.predict(X_tiny)
        np.testing.assert_array_equal(preds_before, preds_after)

    def test_load_restores_probabilities(
        self,
        tiny_model: LogisticRegression,
        X_tiny: np.ndarray,
        tmp_path: Path,
    ) -> None:
        path = tmp_path / "model.pkl"
        prob_before = tiny_model.predict_proba(X_tiny)
        save_model(tiny_model, path)
        loaded = load_model(path)
        np.testing.assert_allclose(loaded.predict_proba(X_tiny), prob_before)

    def test_save_creates_parent_dirs_automatically(
        self, tiny_model: LogisticRegression, tmp_path: Path
    ) -> None:
        deep_path = tmp_path / "a" / "b" / "c" / "model.pkl"
        save_model(tiny_model, deep_path)
        assert deep_path.exists()

    def test_load_missing_file_raises_file_not_found(
        self, tmp_path: Path
    ) -> None:
        missing = tmp_path / "nonexistent.pkl"
        with pytest.raises(FileNotFoundError, match="not found"):
            load_model(missing)

    def test_metadata_saved_at_populated_automatically(
        self, tiny_model: LogisticRegression, tmp_path: Path
    ) -> None:
        import json
        path = tmp_path / "model.pkl"
        save_model(tiny_model, path, metadata={"model_name": "lr"})
        meta = json.loads((tmp_path / "model.json").read_text())
        assert "saved_at" in meta

    def test_metadata_sklearn_version_populated(
        self, tiny_model: LogisticRegression, tmp_path: Path
    ) -> None:
        import json
        path = tmp_path / "model.pkl"
        save_model(tiny_model, path, metadata={})
        meta = json.loads((tmp_path / "model.json").read_text())
        assert "sklearn_version" in meta

    def test_user_metadata_preserved(
        self, tiny_model: LogisticRegression, tmp_path: Path
    ) -> None:
        path = tmp_path / "model.pkl"
        user_meta = {
            "model_name": "logistic_regression",
            "stage": 1,
            "target": "ACCEPT",
            "feature_columns": ["AGE", "INC"],
            "metrics": {"roc_auc": 0.88},
        }
        save_model(tiny_model, path, metadata=user_meta)
        loaded_meta = load_metadata(tmp_path / "model.json")
        assert loaded_meta["model_name"] == "logistic_regression"
        assert loaded_meta["stage"] == 1
        assert loaded_meta["metrics"]["roc_auc"] == pytest.approx(0.88)


# ─── save_metadata / load_metadata ────────────────────────────────────────────


class TestSaveLoadMetadata:
    def test_roundtrip_preserves_content(self, tmp_path: Path) -> None:
        meta = {"key": "value", "number": 42, "nested": {"a": 1}}
        path = tmp_path / "meta.json"
        save_metadata(meta, path)
        loaded = load_metadata(path)
        assert loaded == meta

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        deep_path = tmp_path / "x" / "y" / "meta.json"
        save_metadata({"k": "v"}, deep_path)
        assert deep_path.exists()

    def test_load_missing_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_metadata(tmp_path / "missing.json")

    def test_json_is_human_readable(self, tmp_path: Path) -> None:
        meta = {"model": "rf", "auc": 0.92}
        path = tmp_path / "meta.json"
        save_metadata(meta, path)
        raw = path.read_text()
        assert "\n" in raw  # pretty-printed, not single-line


# ─── save_best_model ─────────────────────────────────────────────────────────


class TestSaveBestModel:
    def test_saves_to_stage_subdirectory(
        self, tiny_model: LogisticRegression, tmp_path: Path
    ) -> None:
        save_best_model(stage=1, model=tiny_model, models_dir=tmp_path)
        assert (tmp_path / "stage1" / "best_model.pkl").exists()

    def test_best_model_is_loadable(
        self,
        tiny_model: LogisticRegression,
        X_tiny: np.ndarray,
        tmp_path: Path,
    ) -> None:
        preds_before = tiny_model.predict(X_tiny)
        save_best_model(stage=1, model=tiny_model, models_dir=tmp_path)
        loaded = load_model(tmp_path / "stage1" / "best_model.pkl")
        np.testing.assert_array_equal(loaded.predict(X_tiny), preds_before)
