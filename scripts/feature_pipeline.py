"""
Feature Pipeline – technical indicators, macro features, Kalman spreads,
GARCH volatility. Outputs clean, model-ready feature matrices.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from loguru import logger


class FeaturePipeline:
    """End-to-end feature engineering for JSE equities and ZAR forex.

    Computes:
    - Price-based: log returns, momentum, lag features
    - Technical indicators: MA, RSI, MACD, Bollinger, ATR, OBV
    - Volatility: rolling σ, GARCH volatility
    - Cointegration: Kalman spreads, z-scores
    - Macro: USD/ZAR rate, commodity prices (gold, platinum, brent)
    - Market: JSE ALSI returns, VIX

    Args:
        include_macro (bool): Whether to include macro feature columns.
        lag_periods (list): Lag periods for return features.
        ma_periods (list): Moving average windows.
    """

    def __init__(self,
                 include_macro: bool = True,
                 lag_periods: Optional[List[int]] = None,
                 ma_periods: Optional[List[int]] = None):
        self.include_macro = include_macro
        self.lag_periods = lag_periods or [1, 2, 3, 5, 10, 20]
        self.ma_periods = ma_periods or [5, 10, 20, 50]

    def compute_all(self,
                    ohlcv: pd.DataFrame,
                    macro: Optional[pd.DataFrame] = None,
                    garch_vol: Optional[pd.Series] = None,
                    kalman_spread: Optional[pd.Series] = None) -> pd.DataFrame:
        """Compute the full feature matrix for a single symbol.

        Args:
            ohlcv: OHLCV DataFrame with columns [Open, High, Low, Close, Volume].
            macro: DataFrame of macro/cross-asset series aligned to same index.
            garch_vol: Pre-computed GARCH volatility series.
            kalman_spread: Pre-computed Kalman spread z-score series.

        Returns:
            pd.DataFrame: Feature matrix (no NaN rows dropped at the end).
        """
        df = ohlcv.copy()
        feats = pd.DataFrame(index=df.index)

        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        volume = df.get("Volume", pd.Series(1, index=df.index))

        # ── Log Returns ──────────────────────────────────────────────────
        feats["log_return"] = np.log(close / close.shift(1))
        feats["log_return_2d"] = np.log(close / close.shift(2))
        feats["log_return_5d"] = np.log(close / close.shift(5))

        # ── Lagged Returns ───────────────────────────────────────────────
        for lag in self.lag_periods:
            feats[f"ret_lag_{lag}"] = feats["log_return"].shift(lag)

        # ── Moving Averages & Ratios ─────────────────────────────────────
        for p in self.ma_periods:
            ma = close.rolling(p).mean()
            feats[f"ma_{p}"] = ma
            feats[f"price_to_ma_{p}"] = close / (ma + 1e-8) - 1
            feats[f"ma_slope_{p}"] = ma.pct_change(5)

        # ── RSI ──────────────────────────────────────────────────────────
        for period in [7, 14, 21]:
            feats[f"rsi_{period}"] = self._rsi(close, period)

        # ── MACD ─────────────────────────────────────────────────────────
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        feats["macd"] = macd
        feats["macd_signal"] = signal
        feats["macd_hist"] = macd - signal
        feats["macd_hist_norm"] = feats["macd_hist"] / (close + 1e-8)

        # ── Bollinger Bands ───────────────────────────────────────────────
        for period in [10, 20]:
            bb_mid = close.rolling(period).mean()
            bb_std = close.rolling(period).std()
            feats[f"bb_upper_{period}"] = bb_mid + 2 * bb_std
            feats[f"bb_lower_{period}"] = bb_mid - 2 * bb_std
            feats[f"bb_pct_{period}"] = (close - bb_mid) / (2 * bb_std + 1e-8)
            feats[f"bb_width_{period}"] = 4 * bb_std / (bb_mid + 1e-8)

        # ── ATR (Average True Range) ──────────────────────────────────────
        feats["atr_14"] = self._atr(high, low, close, 14)
        feats["atr_pct"] = feats["atr_14"] / (close + 1e-8)

        # ── Rolling Volatility ────────────────────────────────────────────
        for w in [5, 10, 20, 60]:
            feats[f"vol_{w}d"] = feats["log_return"].rolling(w).std() * np.sqrt(252)

        # ── Volume Features ───────────────────────────────────────────────
        vol_ma = volume.rolling(20).mean()
        feats["volume_ratio"] = volume / (vol_ma + 1e-8)
        feats["volume_log"] = np.log1p(volume)
        feats["obv"] = self._obv(close, volume)
        feats["obv_ma"] = feats["obv"].rolling(10).mean()
        feats["obv_signal"] = feats["obv"] - feats["obv_ma"]

        # ── Stochastic Oscillator ─────────────────────────────────────────
        feats["stoch_k"] = self._stochastic_k(high, low, close, 14)
        feats["stoch_d"] = feats["stoch_k"].rolling(3).mean()

        # ── Williams %R ───────────────────────────────────────────────────
        feats["williams_r"] = self._williams_r(high, low, close, 14)

        # ── Price Patterns (Candlestick) ──────────────────────────────────
        body = df["Close"] - df["Open"]
        feats["candle_body"] = body / (close + 1e-8)
        feats["candle_wick_up"] = (high - df[["Close", "Open"]].max(axis=1)) / (close + 1e-8)
        feats["candle_wick_dn"] = (df[["Close", "Open"]].min(axis=1) - low) / (close + 1e-8)

        # ── Higher-order Moments ──────────────────────────────────────────
        feats["skew_20d"] = feats["log_return"].rolling(20).skew()
        feats["kurt_20d"] = feats["log_return"].rolling(20).kurt()

        # ── GARCH Volatility (pre-computed) ──────────────────────────────
        if garch_vol is not None:
            feats["garch_vol"] = garch_vol.reindex(feats.index).fillna(method="ffill")
        else:
            feats["garch_vol"] = feats["vol_20d"]

        # ── Kalman Spread Z-score ─────────────────────────────────────────
        if kalman_spread is not None:
            feats["kalman_zscore"] = kalman_spread.reindex(feats.index).fillna(0)

        # ── Macro Features ────────────────────────────────────────────────
        if self.include_macro and macro is not None:
            for col in macro.columns:
                macro_ret = np.log(macro[col] / macro[col].shift(1))
                feats[f"macro_{col}_ret"] = macro_ret.reindex(feats.index).fillna(0)
                feats[f"macro_{col}_lag1"] = feats[f"macro_{col}_ret"].shift(1)

        # ── Target (next-period return) – added for convenience ──────────
        feats["target_1d"] = feats["log_return"].shift(-1)
        feats["target_direction"] = np.sign(feats["target_1d"])

        logger.debug(f"Features computed: {feats.shape[1]} columns, {feats.shape[0]} rows.")
        return feats

    # ── Helper Methods ────────────────────────────────────────────────────────

    @staticmethod
    def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs = gain / (loss + 1e-8)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def _atr(high: pd.Series, low: pd.Series, close: pd.Series,
             period: int = 14) -> pd.Series:
        hl = high - low
        hc = (high - close.shift(1)).abs()
        lc = (low - close.shift(1)).abs()
        tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        return tr.rolling(period).mean()

    @staticmethod
    def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
        direction = np.sign(close.diff()).fillna(0)
        return (direction * volume).cumsum()

    @staticmethod
    def _stochastic_k(high: pd.Series, low: pd.Series, close: pd.Series,
                      period: int = 14) -> pd.Series:
        lowest_low = low.rolling(period).min()
        highest_high = high.rolling(period).max()
        return 100 * (close - lowest_low) / (highest_high - lowest_low + 1e-8)

    @staticmethod
    def _williams_r(high: pd.Series, low: pd.Series, close: pd.Series,
                    period: int = 14) -> pd.Series:
        highest_high = high.rolling(period).max()
        lowest_low = low.rolling(period).min()
        return -100 * (highest_high - close) / (highest_high - lowest_low + 1e-8)

    def get_feature_columns(self, include_target: bool = False) -> List[str]:
        """Return list of feature column names (excluding target)."""
        exclude = {"target_1d", "target_direction"}
        # Simulate a small dataframe to get column names
        dummy = self.compute_all(pd.DataFrame({
            "Open": [1, 1.01] * 50,
            "High": [1.02] * 100,
            "Low": [0.99] * 100,
            "Close": [1.01] * 100,
            "Volume": [1000] * 100,
        }, index=pd.date_range("2020-01-01", periods=100)))
        cols = [c for c in dummy.columns if c not in (exclude if not include_target else {})]
        return cols
