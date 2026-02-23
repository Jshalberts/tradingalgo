"""
Kalman Filter Model for pairs trading and dynamic hedge ratio estimation.
Continuously updates the hedge ratio between two cointegrated assets.
"""

import numpy as np
import pandas as pd
from typing import Union, Optional, Tuple
from loguru import logger

from filterpy.kalman import KalmanFilter

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from models.base_model import BaseModel


class KalmanModel(BaseModel):
    """Kalman Filter for dynamic linear state estimation.

    Primary use: real-time estimation of the hedge ratio β in a
    cointegrated pair (spread = A - β·B - α), which changes over time.

    State vector: [α (intercept), β (hedge ratio)]
    Observation: price_A
    Control input: price_B

    Args:
        observation_cov (float): Observation noise covariance (R).
        transition_cov (float): State transition noise covariance (Q).
        delta (float): Variance multiplier for random-walk prior on β.
    """

    def __init__(self,
                 observation_cov: float = 0.001,
                 transition_cov: float = 0.0001,
                 delta: float = 1e-4):
        super().__init__("KalmanFilter")
        self.observation_cov = observation_cov
        self.transition_cov = transition_cov
        self.delta = delta

        # State storage
        self._state_means: list = []
        self._state_covs: list = []
        self._spreads: list = []

    def _build_filter(self) -> KalmanFilter:
        """Build a 2-state Kalman Filter for hedge ratio estimation."""
        kf = KalmanFilter(dim_x=2, dim_z=1)

        # State transition: random walk (identity)
        kf.F = np.eye(2)

        # Observation model: z = [price_B, 1] @ state
        # Populated dynamically during update
        kf.H = np.array([[0.0, 1.0]])

        # Process noise (state covariance)
        kf.Q = self.transition_cov * np.eye(2)

        # Observation noise
        kf.R = np.array([[self.observation_cov]])

        # Initial state and covariance
        kf.x = np.array([[0.0], [1.0]])    # [α, β]
        kf.P = self.delta * np.eye(2)

        return kf

    def fit(self, X: Union[pd.DataFrame, np.ndarray],
            y=None, **kwargs) -> "KalmanModel":
        """Initialise filter and replay historical pair data.

        Args:
            X: DataFrame with exactly 2 columns [asset_A, asset_B],
               or (N, 2) numpy array.
            y: Unused.

        Returns:
            self
        """
        if isinstance(X, pd.DataFrame):
            data = X.values
            self._col_names = list(X.columns)
        else:
            data = np.asarray(X)
            self._col_names = ["A", "B"]

        assert data.shape[1] == 2, "Kalman filter expects exactly 2 price series."

        price_A = data[:, 0].astype(float)
        price_B = data[:, 1].astype(float)

        kf = self._build_filter()
        self._state_means = []
        self._state_covs = []
        self._spreads = []

        for a, b in zip(price_A, price_B):
            # Observation matrix: z = H @ x = [b, 1] @ [α, β]ᵀ = α·1 + β·b
            kf.H = np.array([[b, 1.0]])
            kf.predict()
            kf.update(np.array([[a]]))

            self._state_means.append(kf.x.copy().ravel())
            self._state_covs.append(kf.P.copy())

            # Spread = A - predicted_A
            predicted_a = kf.H @ kf.x
            self._spreads.append(float(a) - float(predicted_a.ravel()[0]))

        self._state_means = np.array(self._state_means)
        self._state_covs = np.array(self._state_covs)
        self._spreads = np.array(self._spreads)

        self.model = kf  # Store filter in fitted state
        self.is_fitted = True
        logger.info(f"Kalman filter fitted on {len(price_A)} observations. "
                    f"Final hedge ratio β={self._state_means[-1, 0]:.4f}")
        return self

    def predict(self, X=None, **kwargs) -> np.ndarray:
        """Return the current (most recent) state estimate [α, β].

        Returns:
            np.ndarray of shape (2,): [intercept α, hedge ratio β].
        """
        self._check_fitted()
        return self._state_means[-1].copy()

    def update(self, observation: Union[Tuple[float, float], np.ndarray]) -> np.ndarray:
        """Incorporate a new (price_A, price_B) observation and update state.

        Args:
            observation: Tuple (price_A, price_B) or 2-element array.

        Returns:
            np.ndarray: Updated [α, β] hedge ratio estimate.
        """
        self._check_fitted()
        a, b = float(observation[0]), float(observation[1])

        kf = self.model
        kf.H = np.array([[b, 1.0]])
        kf.predict()
        kf.update(np.array([[a]]))

        state = kf.x.ravel().copy()
        self._state_means = np.vstack([self._state_means, state])

        predicted_a = kf.H @ kf.x
        spread = float(a) - float(predicted_a.ravel()[0])
        self._spreads = np.append(self._spreads, spread)

        return state

    @property
    def hedge_ratios(self) -> np.ndarray:
        """Historical hedge ratio (β) estimates."""
        self._check_fitted()
        return self._state_means[:, 0]

    @property
    def intercepts(self) -> np.ndarray:
        """Historical intercept (α) estimates."""
        self._check_fitted()
        return self._state_means[:, 1]

    @property
    def spreads(self) -> np.ndarray:
        """Historical spread values (residuals)."""
        self._check_fitted()
        return self._spreads.copy()

    def zscore(self, window: int = 20) -> np.ndarray:
        """Compute rolling z-score of the spread (trading signal).

        Args:
            window: Rolling window for mean/std calculation.

        Returns:
            np.ndarray: Z-score series (same length as spreads).
        """
        self._check_fitted()
        spread_series = pd.Series(self._spreads)
        mu = spread_series.rolling(window).mean()
        sigma = spread_series.rolling(window).std()
        zscore = (spread_series - mu) / (sigma + 1e-10)
        return zscore.values
