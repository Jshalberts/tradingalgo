"""
ARIMA Model for short-term price forecasting.
Uses statsmodels ARIMA with optional auto-order selection via pmdarima.
"""

import warnings
import numpy as np
import pandas as pd
from typing import Optional, Union, Tuple
from loguru import logger

try:
    import pmdarima as pm
    PMDARIMA_AVAILABLE = True
except ImportError:
    PMDARIMA_AVAILABLE = False

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from models.base_model import BaseModel


class ARIMAModel(BaseModel):
    """ARIMA model for univariate time-series forecasting.

    Supports:
    - Manual order specification (p, d, q)
    - Automatic order selection via pmdarima (auto_arima)
    - Multi-step ahead forecasting with confidence intervals

    Args:
        order (tuple): (p, d, q) order. Ignored if auto_order=True.
        auto_order (bool): Use auto_arima to select order.
        max_p (int): Maximum AR order for auto selection.
        max_d (int): Maximum differencing for auto selection.
        max_q (int): Maximum MA order for auto selection.
        information_criterion (str): 'aic' or 'bic' for order selection.
    """

    def __init__(self,
                 order: Tuple[int, int, int] = (2, 1, 2),
                 auto_order: bool = False,
                 max_p: int = 5,
                 max_d: int = 2,
                 max_q: int = 5,
                 information_criterion: str = "aic"):
        super().__init__("ARIMA")
        self.order = order
        self.auto_order = auto_order
        self.max_p = max_p
        self.max_d = max_d
        self.max_q = max_q
        self.information_criterion = information_criterion
        self._result = None
        self._series_name: str = "price"

    def _check_stationarity(self, series: np.ndarray) -> bool:
        """Run ADF test. Returns True if series is stationary (p < 0.05)."""
        result = adfuller(series, autolag="AIC")
        is_stationary = result[1] < 0.05
        logger.debug(f"ADF p-value: {result[1]:.4f} → {'stationary' if is_stationary else 'non-stationary'}")
        return is_stationary

    def fit(self, X: Union[pd.Series, pd.DataFrame, np.ndarray],
            y=None, **kwargs) -> "ARIMAModel":
        """Fit ARIMA to a univariate price or return series.

        Args:
            X: 1-D time series of prices or log-returns.
            y: Unused (kept for interface compatibility).

        Returns:
            self
        """
        if isinstance(X, pd.DataFrame):
            series = X.iloc[:, 0].values
            self._series_name = X.columns[0]
        elif isinstance(X, pd.Series):
            series = X.values
            self._series_name = X.name or "price"
        else:
            series = np.asarray(X).ravel()

        series = series.astype(float)

        # Handle NaN
        series = pd.Series(series).fillna(method="ffill").fillna(method="bfill").values

        if self.auto_order and PMDARIMA_AVAILABLE:
            logger.info("Auto-selecting ARIMA order with pmdarima …")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                auto_model = pm.auto_arima(
                    series,
                    start_p=1, start_q=1,
                    max_p=self.max_p, max_d=self.max_d, max_q=self.max_q,
                    information_criterion=self.information_criterion,
                    seasonal=False,
                    stepwise=True,
                    error_action="ignore",
                    suppress_warnings=True,
                )
            self.order = auto_model.order
            logger.info(f"Selected ARIMA order: {self.order}")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ARIMA(series, order=self.order)
            self._result = model.fit()

        self.model = self._result
        self.is_fitted = True
        self.training_history["aic"] = self._result.aic
        self.training_history["bic"] = self._result.bic
        logger.info(f"ARIMA{self.order} fitted — AIC={self._result.aic:.2f}")
        return self

    def predict(self, X: Union[int, np.ndarray, pd.DataFrame] = 1,
                return_conf_int: bool = False,
                alpha: float = 0.05,
                **kwargs) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Forecast future values.

        Args:
            X: Number of steps to forecast (int) OR feature matrix (ignored for ARIMA).
            return_conf_int (bool): Whether to return 95% confidence interval.
            alpha (float): Significance level for confidence interval.

        Returns:
            np.ndarray of shape (n_steps,) with forecast values.
            Optionally also returns (lower, upper) confidence bands.
        """
        self._check_fitted()
        steps = X if isinstance(X, int) else 1

        forecast = self._result.forecast(steps=steps)
        forecast_arr = np.asarray(forecast)

        if return_conf_int:
            pred_obj = self._result.get_forecast(steps=steps)
            ci = pred_obj.conf_int(alpha=alpha)
            lower = ci.iloc[:, 0].values
            upper = ci.iloc[:, 1].values
            return forecast_arr, (lower, upper)

        return forecast_arr

    def update(self, new_observation: float) -> "ARIMAModel":
        """Append a new observation and refit (online update).

        Args:
            new_observation: Latest price or return value.

        Returns:
            self
        """
        self._check_fitted()
        self._result = self._result.append([new_observation], refit=False)
        return self

    def get_residuals(self) -> np.ndarray:
        """Return in-sample residuals."""
        self._check_fitted()
        import numpy as _np; return _np.asarray(self._result.resid)
