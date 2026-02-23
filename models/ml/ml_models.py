"""
Machine Learning Models: Random Forest, XGBoost, LightGBM, SVM.
All models inherit BaseModel and include feature importance methods.
"""

import numpy as np
import pandas as pd
from typing import Union, Optional, Dict
from loguru import logger

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from models.base_model import BaseModel


# ─────────────────────────────────────────────────────────────────────────────
# Random Forest
# ─────────────────────────────────────────────────────────────────────────────

class RandomForestModel(BaseModel):
    """Random Forest for return regression or direction classification.

    Args:
        task (str): 'regression' | 'classification'.
        n_estimators (int): Number of trees.
        max_depth (int): Maximum tree depth.
        min_samples_split (int): Minimum samples to split a node.
        min_samples_leaf (int): Minimum samples per leaf.
        max_features (str|float): Number of features per split.
        n_jobs (int): Parallelism (-1 = all cores).
        random_state (int): Reproducibility seed.
    """

    def __init__(self,
                 task: str = "regression",
                 n_estimators: int = 500,
                 max_depth: int = 10,
                 min_samples_split: int = 10,
                 min_samples_leaf: int = 5,
                 max_features: str = "sqrt",
                 n_jobs: int = -1,
                 random_state: int = 42):
        super().__init__("RandomForest")
        self.task = task
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _build_pipeline(self):
        if self.task == "classification":
            estimator = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                n_jobs=self.n_jobs,
                random_state=self.random_state,
            )
        else:
            estimator = RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                n_jobs=self.n_jobs,
                random_state=self.random_state,
            )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator),
        ])

    def fit(self, X: Union[pd.DataFrame, np.ndarray],
            y: Union[pd.Series, np.ndarray],
            **kwargs) -> "RandomForestModel":
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X_arr = X.values
        else:
            X_arr = np.asarray(X)
        y_arr = np.asarray(y).ravel()

        self.model = self._build_pipeline()
        self.model.fit(X_arr, y_arr)
        self.is_fitted = True
        logger.info(f"RandomForest ({self.task}) fitted on {X_arr.shape}")
        return self

    def predict(self, X: Union[pd.DataFrame, np.ndarray], **kwargs) -> np.ndarray:
        self._check_fitted()
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        return self.model.predict(X_arr)

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        if self.task != "classification":
            raise NotImplementedError("predict_proba only for classification task.")
        self._check_fitted()
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        return self.model.predict_proba(X_arr)

    def get_feature_importance(self) -> Optional[pd.Series]:
        self._check_fitted()
        importances = self.model.named_steps["model"].feature_importances_
        if self.feature_names:
            return pd.Series(importances, index=self.feature_names).sort_values(ascending=False)
        return pd.Series(importances).sort_values(ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# XGBoost
# ─────────────────────────────────────────────────────────────────────────────

class XGBoostModel(BaseModel):
    """XGBoost gradient boosting model.

    Args:
        task (str): 'regression' | 'classification'.
        n_estimators (int): Boosting rounds.
        max_depth (int): Tree depth.
        learning_rate (float): Step size shrinkage.
        subsample (float): Row subsampling.
        colsample_bytree (float): Feature subsampling.
        reg_alpha (float): L1 regularisation.
        reg_lambda (float): L2 regularisation.
        early_stopping_rounds (int): Stop if no improvement.
    """

    def __init__(self,
                 task: str = "regression",
                 n_estimators: int = 500,
                 max_depth: int = 6,
                 learning_rate: float = 0.05,
                 subsample: float = 0.8,
                 colsample_bytree: float = 0.8,
                 reg_alpha: float = 0.1,
                 reg_lambda: float = 1.0,
                 min_child_weight: int = 5,
                 early_stopping_rounds: int = 30,
                 random_state: int = 42):
        super().__init__("XGBoost")
        self.task = task
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.min_child_weight = min_child_weight
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

    def fit(self, X: Union[pd.DataFrame, np.ndarray],
            y: Union[pd.Series, np.ndarray],
            X_val=None, y_val=None, **kwargs) -> "XGBoostModel":
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X_arr = X.values
        else:
            X_arr = np.asarray(X)
        y_arr = np.asarray(y).ravel()

        objective = "reg:squarederror" if self.task == "regression" else "binary:logistic"

        self.model = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            min_child_weight=self.min_child_weight,
            objective=objective,
            random_state=self.random_state,
            verbosity=0,
            early_stopping_rounds=self.early_stopping_rounds if X_val is not None else None,
        ) if self.task == "regression" else xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
            verbosity=0,
        )

        eval_set = [(X_val, y_val)] if X_val is not None else None
        self.model.fit(X_arr, y_arr, eval_set=eval_set, verbose=False)
        self.is_fitted = True
        logger.info(f"XGBoost ({self.task}) fitted on {X_arr.shape}")
        return self

    def predict(self, X: Union[pd.DataFrame, np.ndarray], **kwargs) -> np.ndarray:
        self._check_fitted()
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        return self.model.predict(X_arr)

    def get_feature_importance(self) -> Optional[pd.Series]:
        self._check_fitted()
        importances = self.model.feature_importances_
        if self.feature_names:
            return pd.Series(importances, index=self.feature_names).sort_values(ascending=False)
        return pd.Series(importances).sort_values(ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# LightGBM
# ─────────────────────────────────────────────────────────────────────────────

class LightGBMModel(BaseModel):
    """LightGBM gradient boosting model – fast and memory efficient.

    Args:
        task (str): 'regression' | 'classification'.
        n_estimators (int): Boosting rounds.
        max_depth (int): Tree depth.
        learning_rate (float): Step size.
        num_leaves (int): Maximum tree leaves.
        subsample (float): Row subsampling.
        colsample_bytree (float): Feature subsampling.
    """

    def __init__(self,
                 task: str = "regression",
                 n_estimators: int = 500,
                 max_depth: int = 7,
                 learning_rate: float = 0.05,
                 num_leaves: int = 31,
                 subsample: float = 0.8,
                 colsample_bytree: float = 0.8,
                 reg_alpha: float = 0.1,
                 reg_lambda: float = 1.0,
                 min_child_samples: int = 20,
                 early_stopping_rounds: int = 30,
                 random_state: int = 42):
        super().__init__("LightGBM")
        self.task = task
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.min_child_samples = min_child_samples
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

    def fit(self, X: Union[pd.DataFrame, np.ndarray],
            y: Union[pd.Series, np.ndarray],
            X_val=None, y_val=None, **kwargs) -> "LightGBMModel":
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X_arr = X.values
        else:
            X_arr = np.asarray(X)
        y_arr = np.asarray(y).ravel()

        objective = "regression" if self.task == "regression" else "binary"

        callbacks = [lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                     lgb.log_evaluation(-1)]

        self.model = lgb.LGBMRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            min_child_samples=self.min_child_samples,
            random_state=self.random_state,
            verbose=-1,
        ) if self.task == "regression" else lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            random_state=self.random_state,
            verbose=-1,
        )

        eval_set = [(X_val, y_val)] if X_val is not None else None
        fit_kwargs = {"callbacks": callbacks} if eval_set else {}
        self.model.fit(X_arr, y_arr, eval_set=eval_set, **fit_kwargs)
        self.is_fitted = True
        logger.info(f"LightGBM ({self.task}) fitted on {X_arr.shape}")
        return self

    def predict(self, X, **kwargs):
        self._check_fitted()
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        return self.model.predict(X_arr)

    def get_feature_importance(self):
        self._check_fitted()
        importances = self.model.feature_importances_
        if self.feature_names:
            return pd.Series(importances, index=self.feature_names).sort_values(ascending=False)
        return pd.Series(importances).sort_values(ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# Support Vector Machine
# ─────────────────────────────────────────────────────────────────────────────

class SVMModel(BaseModel):
    """Support Vector Machine for return regression or direction classification.

    Args:
        task (str): 'regression' | 'classification'.
        kernel (str): 'rbf' | 'linear' | 'poly'.
        C (float): Regularisation parameter.
        epsilon (float): Tube width for SVR.
        gamma (str|float): Kernel coefficient.
    """

    def __init__(self,
                 task: str = "regression",
                 kernel: str = "rbf",
                 C: float = 1.0,
                 epsilon: float = 0.1,
                 gamma: str = "scale",
                 max_iter: int = 5000):
        super().__init__("SVM")
        self.task = task
        self.kernel = kernel
        self.C = C
        self.epsilon = epsilon
        self.gamma = gamma
        self.max_iter = max_iter

    def _build_pipeline(self):
        estimator = (
            SVR(kernel=self.kernel, C=self.C, epsilon=self.epsilon,
                gamma=self.gamma, max_iter=self.max_iter)
            if self.task == "regression"
            else SVC(kernel=self.kernel, C=self.C, gamma=self.gamma,
                     probability=True, max_iter=self.max_iter)
        )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])

    def fit(self, X, y, **kwargs) -> "SVMModel":
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X_arr = X.values
        else:
            X_arr = np.asarray(X)
        y_arr = np.asarray(y).ravel()

        self.model = self._build_pipeline()
        self.model.fit(X_arr, y_arr)
        self.is_fitted = True
        logger.info(f"SVM ({self.task}, kernel={self.kernel}) fitted on {X_arr.shape}")
        return self

    def predict(self, X, **kwargs):
        self._check_fitted()
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        return self.model.predict(X_arr)

    def predict_proba(self, X):
        if self.task != "classification":
            raise NotImplementedError()
        self._check_fitted()
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        return self.model.predict_proba(X_arr)
