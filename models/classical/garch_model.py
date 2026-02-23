"""
GARCH Model for conditional volatility forecasting.
Uses the arch library to fit GARCH, EGARCH and GJR-GARCH variants.
Volatility forecasts feed directly into position sizing.
"""

import numpy as np
import pandas as pd
from typing import Union, Optional, Dict
from loguru import logger

from arch import arch_model
from arch.univariate import GARCH, EGARCH, FIGARCH

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from models.base_model import BaseModel


class GARCHModel(BaseModel):
    """GARCH-family model for volatility forecasting.

    Supports GARCH(p,q), EGARCH(p,q) and GJR-GARCH(p,q).

    Args:
        p (int): GARCH lag order.
        q (int): ARCH lag order.
        vol_model (str): 'GARCH' | 'EGARCH' | 'GJR-GARCH'.
        dist (str): Error distribution: 'normal' | 't' | 'skewt'.
        mean_model (str): 'Constant' | 'Zero' | 'AR'.
        rescale (bool): Rescale returns to percentage scale.
    """

    VOL_MODELS = {"GARCH", "EGARCH", "GJR-GARCH"}
    DISTRIBUTIONS = {"normal", "t", "skewt", "ged"}

    def __init__(self,
                 p: int = 1,
                 q: int = 1,
                 vol_model: str = "GARCH",
                 dist: str = "t",
                 mean_model: str = "Constant",
                 rescale: bool = True):
        super().__init__("GARCH")
        assert vol_model in self.VOL_MODELS, f"vol_model must be one of {self.VOL_MODELS}"
        assert dist in self.DISTRIBUTIONS, f"dist must be one of {self.DISTRIBUTIONS}"
        self.p = p
        self.q = q
        self.vol_model = vol_model
        self.dist = dist
        self.mean_model = mean_model
        self.rescale = rescale
        self._result = None
        self._scale = 100.0  # Rescale factor

    def _prepare_returns(self, series: np.ndarray) -> np.ndarray:
        """Convert price series to percentage log returns."""
        returns = np.diff(np.log(series)) * (self._scale if self.rescale else 1.0)
        returns = pd.Series(returns).fillna(0).replace([np.inf, -np.inf], 0).values
        return returns

    def fit(self, X: Union[pd.Series, pd.DataFrame, np.ndarray],
            y=None, **kwargs) -> "GARCHModel":
        """Fit GARCH model to a price or return series.

        Args:
            X: Price series (auto-converts to returns) or return series.
            y: Unused.

        Returns:
            self
        """
        if isinstance(X, pd.DataFrame):
            series = X.iloc[:, 0].values
        elif isinstance(X, pd.Series):
            series = X.values
        else:
            series = np.asarray(X).ravel()

        series = series.astype(float)

        # Check if already returns (small values) vs prices
        if np.mean(np.abs(series)) > 5:
            returns = self._prepare_returns(series)
        else:
            returns = series * (self._scale if self.rescale else 1.0)

        am = arch_model(
            returns,
            mean=self.mean_model,
            vol=self.vol_model,
            p=self.p,
            q=self.q,
            dist=self.dist,
        )

        self._result = am.fit(
            disp="off",
            show_warning=False,
            options={"maxiter": 500},
        )
        self.model = self._result
        self.is_fitted = True

        self.training_history["aic"] = self._result.aic
        self.training_history["bic"] = self._result.bic
        self.training_history["loglikelihood"] = self._result.loglikelihood

        logger.info(
            f"{self.vol_model}({self.p},{self.q})[{self.dist}] fitted — "
            f"AIC={self._result.aic:.2f}, LogL={self._result.loglikelihood:.2f}"
        )
        return self

    def predict(self, X: Union[int, np.ndarray] = 1,
                horizon: int = 1,
                **kwargs) -> np.ndarray:
        """Forecast conditional volatility for future periods.

        Args:
            X: Number of steps to forecast (int) or ignored.
            horizon (int): Forecast horizon (days).

        Returns:
            np.ndarray: Annualised volatility forecast of shape (horizon,).
        """
        self._check_fitted()
        h = X if (isinstance(X, int) and X > 1) else horizon
        forecasts = self._result.forecast(horizon=h)
        # Convert variance to annualised volatility
        var_forecast = forecasts.variance.values[-1]
        scale = self._scale if self.rescale else 1.0
        ann_vol = np.sqrt(var_forecast / (scale ** 2) * 252)
        return ann_vol

    def forecast_variance(self, horizon: int = 1) -> np.ndarray:
        """Return raw conditional variance forecast (not annualised).

        Args:
            horizon: Number of periods to forecast.

        Returns:
            np.ndarray of shape (horizon,).
        """
        self._check_fitted()
        forecasts = self._result.forecast(horizon=horizon)
        return forecasts.variance.values[-1]

    def conditional_volatility(self) -> np.ndarray:
        """Return in-sample conditional volatility series."""
        self._check_fitted()
        scale = self._scale if self.rescale else 1.0
        return (self._result.conditional_volatility / scale) * np.sqrt(252)

    def value_at_risk(self, confidence: float = 0.95,
                      horizon: int = 1) -> float:
        """Estimate Value-at-Risk using GARCH volatility.

        Args:
            confidence: VaR confidence level (0.95 = 95%).
            horizon: Forecast horizon in days.

        Returns:
            float: Percentage VaR (negative = loss).
        """
        vol = self.predict(horizon)[0]
        from scipy import stats
        z = stats.norm.ppf(1 - confidence)
        var = z * vol * np.sqrt(horizon)
        return float(var)

    def expected_shortfall(self, confidence: float = 0.99,
                           horizon: int = 1) -> float:
        """Estimate Expected Shortfall (CVaR) beyond VaR.

        Args:
            confidence: CVaR confidence level.
            horizon: Forecast horizon in days.

        Returns:
            float: Expected Shortfall (positive = expected loss magnitude).
        """
        vol = self.predict(horizon)[0]
        from scipy import stats
        q = stats.norm.ppf(1 - confidence)
        es = vol * stats.norm.pdf(q) / (1 - confidence) * np.sqrt(horizon)
        return float(es)
