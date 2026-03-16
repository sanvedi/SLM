"""Maintenance prediction model: training, evaluation, and inference."""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .preprocessing import FEATURE_COLUMNS, StandardScaler


class MaintenancePredictionModel:
    """Ensemble-based model that predicts when equipment maintenance is required.

    Uses a Gradient Boosting classifier by default but supports multiple
    algorithms for comparison.
    """

    ALGORITHMS = {
        "gradient_boosting": lambda: GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=5,
            subsample=0.8,
            random_state=42,
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        ),
        "logistic_regression": lambda: LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
    }

    def __init__(self, algorithm: str = "gradient_boosting"):
        if algorithm not in self.ALGORITHMS:
            raise ValueError(
                f"Unknown algorithm '{algorithm}'. Choose from: {list(self.ALGORITHMS)}"
            )
        self.algorithm = algorithm
        self.model = self.ALGORITHMS[algorithm]()
        self.scaler: StandardScaler | None = None
        self.is_trained = False

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        scaler: StandardScaler,
    ) -> "MaintenancePredictionModel":
        """Train the model on preprocessed data."""
        self.model.fit(X_train, y_train)
        self.scaler = scaler
        self.is_trained = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict maintenance requirement (0 or 1)."""
        self._check_trained()
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability of maintenance being required."""
        self._check_trained()
        return self.model.predict_proba(X)[:, 1]

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """Evaluate the model and return a dictionary of metrics."""
        self._check_trained()
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)

        return {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred), 4),
            "recall": round(recall_score(y_test, y_pred), 4),
            "f1_score": round(f1_score(y_test, y_pred), 4),
            "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "classification_report": classification_report(y_test, y_pred),
        }

    def predict_from_raw(self, data: dict | pd.DataFrame) -> dict:
        """Predict from raw (unscaled) sensor readings.

        Args:
            data: A dict or single-row DataFrame with keys matching FEATURE_COLUMNS.

        Returns:
            Dict with prediction (0/1) and maintenance probability.
        """
        self._check_trained()
        if isinstance(data, dict):
            data = pd.DataFrame([data])

        X = data[FEATURE_COLUMNS].values
        X_scaled = self.scaler.transform(X)

        prediction = int(self.model.predict(X_scaled)[0])
        probability = float(self.model.predict_proba(X_scaled)[0, 1])

        return {
            "maintenance_required": prediction,
            "probability": round(probability, 4),
            "risk_level": _risk_level(probability),
        }

    def feature_importance(self) -> dict[str, float]:
        """Return feature importances (for tree-based models)."""
        self._check_trained()
        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
            return {
                name: round(float(imp), 4)
                for name, imp in sorted(
                    zip(FEATURE_COLUMNS, importances),
                    key=lambda x: x[1],
                    reverse=True,
                )
            }
        return {}

    def save(self, directory: str = "models") -> str:
        """Save trained model and scaler to disk."""
        self._check_trained()
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        model_path = path / "maintenance_model.joblib"
        scaler_path = path / "scaler.joblib"
        meta_path = path / "model_metadata.json"

        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)

        metadata = {
            "algorithm": self.algorithm,
            "feature_columns": FEATURE_COLUMNS,
            "version": "1.0.0",
        }
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        return str(path)

    @classmethod
    def load(cls, directory: str = "models") -> "MaintenancePredictionModel":
        """Load a trained model from disk."""
        path = Path(directory)
        meta_path = path / "model_metadata.json"

        with open(meta_path) as f:
            metadata = json.load(f)

        instance = cls(algorithm=metadata["algorithm"])
        instance.model = joblib.load(path / "maintenance_model.joblib")
        instance.scaler = joblib.load(path / "scaler.joblib")
        instance.is_trained = True
        return instance

    def _check_trained(self):
        if not self.is_trained:
            raise RuntimeError("Model has not been trained yet. Call train() first.")


def _risk_level(probability: float) -> str:
    if probability >= 0.8:
        return "CRITICAL"
    if probability >= 0.6:
        return "HIGH"
    if probability >= 0.4:
        return "MEDIUM"
    return "LOW"
