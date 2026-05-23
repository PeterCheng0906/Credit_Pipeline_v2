"""Model serialisation and loading utilities.

All model artifacts are saved as scikit-learn Pipeline objects
(preprocessor + estimator) using joblib. A JSON metadata sidecar
is written alongside every .pkl file for provenance tracking.

Artifact naming convention:
    models/stage{N}/{model_name}.pkl
    models/stage{N}/{model_name}.json       ← metadata sidecar
    models/stage{N}/best_model.pkl          ← copy of the winning model
    models/stage{N}/best_model.json

Metadata sidecar format:
    {
        "model_name":      str,
        "stage":           int or str,
        "target":          str,
        "feature_columns": [str, ...],
        "metrics":         {metric_name: float, ...},
        "saved_at":        ISO-8601 timestamp (auto-populated),
        "sklearn_version": str (auto-populated),
    }

Usage:
    from src.artifacts.model_io import save_model, load_model

    save_model(pipeline, "models/stage1/random_forest.pkl",
               metadata={"model_name": "random_forest", "stage": 1})
    pipeline = load_model("models/stage1/random_forest.pkl")
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

import joblib


def save_model(
    model: Any,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save a fitted model to disk using joblib.

    Parent directories are created automatically.
    A JSON metadata sidecar is written at <path>.json (same stem, .json suffix).

    Args:
        model:    Fitted sklearn Pipeline or estimator.
        path:     Destination .pkl file path.
        metadata: Optional provenance dict. Augmented with ``saved_at`` and
                  ``sklearn_version`` before writing.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)

    meta: dict[str, Any] = dict(metadata) if metadata else {}
    meta.setdefault("saved_at", datetime.datetime.now().isoformat())
    try:
        import sklearn
        meta.setdefault("sklearn_version", sklearn.__version__)
    except ImportError:
        pass

    meta_path = path.with_suffix(".json")
    _write_json(meta, meta_path)


def load_model(path: str | Path) -> Any:
    """Load a fitted model from a joblib .pkl file.

    Args:
        path: Path to the .pkl artifact.

    Returns:
        The fitted pipeline, ready for .predict() or .predict_proba().

    Raises:
        FileNotFoundError: If no artifact exists at path.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {path}\n"
            "Run the pipeline first to generate model artifacts."
        )
    return joblib.load(path)


def save_metadata(metadata: dict[str, Any], path: str | Path) -> None:
    """Write a metadata dict to a JSON file.

    Parent directories are created automatically.

    Args:
        metadata: Provenance or evaluation metadata dictionary.
        path:     Destination .json file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(metadata, path)


def load_metadata(path: str | Path) -> dict[str, Any]:
    """Load a metadata dict from a JSON file.

    Args:
        path: Path to the .json sidecar.

    Returns:
        Metadata dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {path}"
        )
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_best_model(
    stage: int,
    model: Any,
    models_dir: str | Path,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save the winning model as best_model.pkl for the given stage.

    Args:
        stage:      Pipeline stage number (1, 2, or 3).
        model:      Best fitted model pipeline.
        models_dir: Root models/ directory.
        metadata:   Provenance metadata dict.
    """
    models_dir = Path(models_dir)
    best_path = models_dir / f"stage{stage}" / "best_model.pkl"
    save_model(model, best_path, metadata)


# ─── Internal helpers ─────────────────────────────────────────────────────────


def _write_json(data: dict[str, Any], path: Path) -> None:
    """Write dict to a pretty-printed JSON file."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
