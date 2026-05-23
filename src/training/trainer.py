"""Unified training and cross-validation framework.

The Trainer class wraps any scikit-learn estimator with a consistent
interface for CV training, final fitting, evaluation, and serialization.

Design contract:
    - All random seeds are received as constructor arguments (sourced from config).
    - No seeds are hardcoded in this module or any model file.
    - fit_with_cv() uses the validation split for model selection.
    - fit_final() trains on the full training set.
    - evaluate() computes metrics on any provided (X, y) pair.

Usage:
    from src.training.trainer import Trainer
    from sklearn.ensemble import RandomForestClassifier

    trainer = Trainer(
        estimator=RandomForestClassifier(n_estimators=200, random_state=42),
        cv_folds=5,
        random_seed=42,
        scoring="roc_auc",
    )
    cv_scores = trainer.fit_with_cv(X_train, y_train)
    trainer.fit_final(X_train, y_train)
    metrics = trainer.evaluate(X_test, y_test)
    trainer.save("models/stage1/random_forest.pkl")
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class Trainer:
    """Wraps a scikit-learn estimator with CV training and evaluation.

    Attributes:
        estimator: The sklearn Pipeline or estimator to train.
        cv_folds: Number of cross-validation folds.
        random_seed: Integer seed for reproducibility.
        scoring: sklearn scoring metric string.
        cv_results_: CV score dict populated after fit_with_cv().
        is_fitted_: True after fit_final() is called.
    """

    def __init__(
        self,
        estimator: Any,
        cv_folds: int = 5,
        random_seed: int = 42,
        scoring: str = "roc_auc",
    ) -> None:
        """Initialise the Trainer.

        Args:
            estimator: Unfitted sklearn Pipeline or estimator.
            cv_folds: Number of stratified CV folds. Default: 5.
            random_seed: Seed for CV splits.
            scoring: sklearn scoring string for CV evaluation.
        """
        self.estimator = estimator
        self.cv_folds = cv_folds
        self.random_seed = random_seed
        self.scoring = scoring
        self.cv_results_: dict[str, Any] = {}
        self.is_fitted_: bool = False

    def fit_with_cv(
        self,
        X_train: np.ndarray | pd.DataFrame,
        y_train: np.ndarray | pd.Series,
    ) -> dict[str, Any]:
        """Fit with cross-validation and return CV scores.

        Stores results in self.cv_results_ for later reporting.

        Args:
            X_train: Training feature matrix.
            y_train: Training labels.

        Returns:
            Dictionary with "mean_cv_score" and "std_cv_score".
        """
        raise NotImplementedError("Implemented in Step 7.")

    def fit_final(
        self,
        X_train: np.ndarray | pd.DataFrame,
        y_train: np.ndarray | pd.Series,
    ) -> None:
        """Fit the estimator on the full training set (no holdout).

        Called after model selection is complete. Sets self.is_fitted_ = True.

        Args:
            X_train: Full training feature matrix.
            y_train: Full training labels.
        """
        raise NotImplementedError("Implemented in Step 7.")

    def evaluate(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series,
    ) -> dict[str, Any]:
        """Generate predictions and compute metrics on a dataset split.

        Args:
            X: Feature matrix (train, val, or test).
            y: True labels.

        Returns:
            Dictionary of metric_name → metric_value.

        Raises:
            RuntimeError: If called before fit_final().
        """
        raise NotImplementedError("Implemented in Step 7.")

    def save(self, path: str) -> None:
        """Serialise the fitted estimator to disk via model_io.save_model().

        Args:
            path: Destination .pkl file path.

        Raises:
            RuntimeError: If called before fit_final().
        """
        raise NotImplementedError("Implemented in Step 7.")
