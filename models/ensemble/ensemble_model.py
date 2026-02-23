"""
Ensemble Model – combines all classical, ML, DL and RL signals.
Supports stacking (meta-learner), weighted voting, and adaptive weighting.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union
from loguru import logger

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from models.base_model import BaseModel


class EnsembleModel(BaseModel):
    """Meta-ensemble combining predictions from multiple base models.

    Strategies:
    - 'stacking': Trains a Ridge meta-learner on out-of-fold base predictions.
    - 'voting': Simple weighted average of base predictions.
    - 'adaptive': Re-weights models based on recent accuracy (last N days).

    Args:
        models (dict): {name: fitted BaseModel instance}.
        method (str): 'stacking' | 'voting' | 'adaptive'.
        weights (dict): {name: float weight} for 'voting' method.
        adaptive_window (int): Lookback for adaptive weight calculation.
    """

    def __init__(self,
                 models: Dict[str, BaseModel],
                 method: str = "stacking",
                 weights: Optional[Dict[str, float]] = None,
                 adaptive_window: int = 30):
        super().__init__("Ensemble")
        self.models = models
        self.method = method
        self.weights = weights or {}
        self.adaptive_window = adaptive_window
        self._meta_model: Optional[Ridge] = None
        self._scaler = StandardScaler()
        self._model_names = list(models.keys())

    def _get_base_predictions(self,
                               X: Union[pd.DataFrame, np.ndarray],
                               min_len: int = 1) -> np.ndarray:
        """Collect predictions from all fitted base models.

        Returns:
            np.ndarray of shape (n_samples, n_models).
        """
        preds = []
        for name, model in self.models.items():
            try:
                p = model.predict(X)
                p = np.asarray(p).ravel()
                preds.append(p)
            except Exception as e:
                logger.warning(f"Model {name} prediction failed: {e}. Using zeros.")
                n = X.shape[0] if hasattr(X, "shape") else len(X)
                preds.append(np.zeros(n))

        # Align lengths – take the minimum
        min_len = min(len(p) for p in preds)
        preds = [p[-min_len:] for p in preds]
        return np.column_stack(preds)  # (n_samples, n_models)

    def fit(self, X: Union[pd.DataFrame, np.ndarray],
            y: Union[pd.Series, np.ndarray],
            **kwargs) -> "EnsembleModel":
        """Train the meta-learner on base model out-of-fold predictions.

        For stacking: uses K-fold CV to generate unbiased base predictions
        then fits a Ridge meta-learner.
        For voting/adaptive: no additional training required.

        Args:
            X: Feature matrix.
            y: Target returns.

        Returns:
            self
        """
        y_arr = np.asarray(y).ravel()

        if self.method in ("voting", "adaptive"):
            self.is_fitted = True
            logger.info(f"Ensemble ({self.method}) ready — no meta-fitting needed.")
            return self

        # Stacking: collect cross-validated base preds
        from sklearn.model_selection import KFold
        n = len(y_arr)
        n_models = len(self.models)
        meta_X = np.zeros((n, n_models))

        kf = KFold(n_splits=5, shuffle=False)
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)

        for fold, (train_idx, val_idx) in enumerate(kf.split(X_arr)):
            for j, (name, model) in enumerate(self.models.items()):
                try:
                    X_tr = X_arr[train_idx]
                    y_tr = y_arr[train_idx]
                    X_vl = X_arr[val_idx]

                    # Clone and refit on fold (for oof predictions)
                    import copy
                    fold_model = copy.deepcopy(model)
                    fold_model.fit(
                        pd.DataFrame(X_tr, columns=model.feature_names) if model.feature_names else X_tr,
                        y_tr
                    )
                    p = fold_model.predict(
                        pd.DataFrame(X_vl, columns=model.feature_names) if model.feature_names else X_vl
                    )
                    p = np.asarray(p).ravel()
                    min_len = min(len(p), len(val_idx))
                    meta_X[val_idx[-min_len:], j] = p[-min_len:]
                except Exception as e:
                    logger.warning(f"Fold {fold} model {name} failed: {e}")

        meta_X_scaled = self._scaler.fit_transform(meta_X)
        self._meta_model = Ridge(alpha=1.0)
        self._meta_model.fit(meta_X_scaled, y_arr)

        self.is_fitted = True
        logger.info(f"Ensemble stacking fitted — meta Ridge on {meta_X.shape}")
        return self

    def predict(self, X: Union[pd.DataFrame, np.ndarray],
                **kwargs) -> np.ndarray:
        """Generate ensemble prediction.

        Args:
            X: Feature matrix.

        Returns:
            np.ndarray of ensemble-weighted predictions.
        """
        self._check_fitted()
        base_preds = self._get_base_predictions(X)  # (n, n_models)

        if self.method == "stacking" and self._meta_model is not None:
            scaled = self._scaler.transform(base_preds)
            return self._meta_model.predict(scaled)

        elif self.method == "voting":
            if self.weights:
                w = np.array([self.weights.get(n, 1.0) for n in self._model_names])
            else:
                w = np.ones(len(self._model_names))
            w = w / w.sum()
            return base_preds @ w

        elif self.method == "adaptive":
            return self._adaptive_predict(base_preds)

        # Fallback: simple mean
        return base_preds.mean(axis=1)

    def _adaptive_predict(self, base_preds: np.ndarray) -> np.ndarray:
        """Weight models by inverse recent prediction error."""
        # If not enough history, equal-weight
        if not hasattr(self, "_error_history") or len(self._error_history) < 2:
            return base_preds.mean(axis=1)

        errors = np.array(self._error_history[-self.adaptive_window:])  # (T, n_models)
        mean_errors = errors.mean(axis=0)
        mean_errors = np.clip(mean_errors, 1e-8, None)
        inv_errors = 1.0 / mean_errors
        weights = inv_errors / inv_errors.sum()
        return base_preds @ weights

    def update_error_history(self, actual: float, base_preds_row: np.ndarray):
        """Update rolling error history for adaptive weighting."""
        if not hasattr(self, "_error_history"):
            self._error_history = []
        errors = np.abs(base_preds_row - actual)
        self._error_history.append(errors)
        if len(self._error_history) > self.adaptive_window * 2:
            self._error_history.pop(0)

    def get_model_weights(self) -> Dict[str, float]:
        """Return current model weights (for inspection)."""
        if self.method == "stacking" and self._meta_model is not None:
            coefs = self._meta_model.coef_
            total = np.abs(coefs).sum()
            return {n: float(abs(c) / total) for n, c in zip(self._model_names, coefs)}

        if self.weights:
            total = sum(self.weights.values())
            return {n: v / total for n, v in self.weights.items()}

        n = len(self._model_names)
        return {name: 1.0 / n for name in self._model_names}
