"""
Base Model - Abstract interface for all trading models.
All model classes must inherit from BaseModel.
"""

from abc import ABC, abstractmethod
from pathlib import Path
import pickle
import json
import numpy as np
import pandas as pd
from loguru import logger
from typing import Any, Dict, Optional, Tuple, Union


class BaseModel(ABC):
    """Abstract base class for all trading models.

    Defines the standard interface that every model (classical, ML, DL, RL)
    must implement: fit, predict, save, load.

    Attributes:
        name (str): Human-readable name of the model.
        params (dict): Model hyperparameters.
        is_fitted (bool): Whether the model has been trained.
        feature_names (list): Names of input features.
        training_history (dict): Metrics recorded during training.
    """

    def __init__(self, name: str, params: Optional[Dict] = None):
        self.name = name
        self.params = params or {}
        self.is_fitted = False
        self.feature_names: list = []
        self.training_history: Dict = {}
        self.model: Any = None
        logger.info(f"Initialised {self.name} with params: {self.params}")

    @abstractmethod
    def fit(self, X: Union[pd.DataFrame, np.ndarray],
            y: Optional[Union[pd.Series, np.ndarray]] = None,
            **kwargs) -> "BaseModel":
        """Train the model on historical data.

        Args:
            X: Feature matrix (n_samples × n_features).
            y: Target variable. May be None for unsupervised / time-series models.
            **kwargs: Additional keyword arguments (validation set, etc.).

        Returns:
            self: Fitted model instance (for chaining).
        """

    @abstractmethod
    def predict(self, X: Union[pd.DataFrame, np.ndarray],
                **kwargs) -> np.ndarray:
        """Generate predictions for new data.

        Args:
            X: Feature matrix with the same columns used during training.
            **kwargs: Additional keyword arguments (horizon, etc.).

        Returns:
            np.ndarray: Predictions (returns, directions, or volatility).
        """

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Return class probabilities (override in classification models).

        Args:
            X: Feature matrix.

        Returns:
            np.ndarray: Probability matrix of shape (n_samples, n_classes).
        """
        raise NotImplementedError(f"{self.name} does not support predict_proba.")

    def save(self, filepath: Union[str, Path]) -> None:
        """Persist the fitted model to disk.

        Args:
            filepath: Destination path (directory or file path).

        Raises:
            RuntimeError: If the model has not been fitted yet.
        """
        if not self.is_fitted:
            raise RuntimeError(f"Cannot save unfitted model: {self.name}")

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "name": self.name,
            "params": self.params,
            "feature_names": self.feature_names,
            "training_history": self.training_history,
            "model": self.model,
        }
        with open(filepath, "wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"Model saved → {filepath}")

    def load(self, filepath: Union[str, Path]) -> "BaseModel":
        """Load a previously saved model from disk.

        Args:
            filepath: Path to the pickled model file.

        Returns:
            self: Loaded model instance.
        """
        filepath = Path(filepath)
        with open(filepath, "rb") as fh:
            payload = pickle.load(fh)

        self.name = payload["name"]
        self.params = payload["params"]
        self.feature_names = payload["feature_names"]
        self.training_history = payload["training_history"]
        self.model = payload["model"]
        self.is_fitted = True
        logger.info(f"Model loaded ← {filepath}")
        return self

    def get_feature_importance(self) -> Optional[pd.Series]:
        """Return feature importances (override in tree-based models).

        Returns:
            pd.Series or None: Feature importance scores indexed by feature name.
        """
        return None

    def validate(self, X: Union[pd.DataFrame, np.ndarray],
                 y: Union[pd.Series, np.ndarray]) -> Dict[str, float]:
        """Compute validation metrics (MAE, RMSE, directional accuracy).

        Args:
            X: Feature matrix.
            y: Ground-truth target.

        Returns:
            dict: Metric name → value.
        """
        if not self.is_fitted:
            raise RuntimeError(f"Model must be fitted before validation: {self.name}")

        preds = self.predict(X)
        y_arr = np.asarray(y).ravel()
        preds_arr = np.asarray(preds).ravel()

        mae = np.mean(np.abs(y_arr - preds_arr))
        rmse = np.sqrt(np.mean((y_arr - preds_arr) ** 2))
        direction_acc = np.mean(np.sign(y_arr) == np.sign(preds_arr))

        metrics = {
            "mae": float(mae),
            "rmse": float(rmse),
            "directional_accuracy": float(direction_acc),
        }
        return metrics

    def _check_fitted(self):
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} is not fitted. Call fit() first.")

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "unfitted"
        return f"{self.__class__.__name__}(name={self.name!r}, status={status})"
