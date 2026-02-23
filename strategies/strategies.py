"""
Trading Strategies: Mean-Reversion, Trend-Following, Volatility-Adjusted, RL-Policy.
All strategies inherit BaseStrategy and output standardised signal dictionaries.
"""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Dict, Optional, List
from loguru import logger


class BaseStrategy(ABC):
    """Abstract base class for all trading strategies.

    All strategies must implement:
    - generate_signals(): produce {symbol: signal_strength} dict.
    - apply_risk_management(): filter and scale signals through risk limits.
    - get_description(): return human-readable strategy description.
    """

    def __init__(self, name: str):
        self.name = name
        self.signal_history: List[Dict] = []

    @abstractmethod
    def generate_signals(self, *args, **kwargs) -> Dict[str, float]:
        """Generate trading signals.

        Returns:
            dict: {symbol: signal_strength} where signal ∈ [-1, +1].
                  Positive = long, Negative = short, 0 = flat.
        """

    def apply_risk_management(self, signals: Dict[str, float],
                               max_position_pct: float = 0.20,
                               min_signal_threshold: float = 0.05) -> Dict[str, float]:
        """Scale and filter signals through risk management rules.

        Args:
            signals: Raw signal dict from generate_signals().
            max_position_pct: Maximum allowed position as fraction of NAV.
            min_signal_threshold: Signals below this are set to 0 (noise filter).

        Returns:
            dict: Filtered and capped signals.
        """
        filtered = {}
        for sym, sig in signals.items():
            # Clamp to [-1, +1]
            sig = float(np.clip(sig, -1.0, 1.0))
            # Noise filter
            if abs(sig) < min_signal_threshold:
                sig = 0.0
            filtered[sym] = sig

        self.signal_history.append(filtered)
        return filtered

    @abstractmethod
    def get_description(self) -> str:
        """Return a human-readable description of the strategy."""


# ─────────────────────────────────────────────────────────────────────────────
# Mean-Reversion (Kalman Pairs)
# ─────────────────────────────────────────────────────────────────────────────

class MeanReversionStrategy(BaseStrategy):
    """Pairs trading strategy using Kalman filter dynamic hedge ratios.

    Generates signals based on z-score of the Kalman spread.
    - z-score < -entry_threshold → BUY the spread (long A, short B)
    - z-score > +entry_threshold → SELL the spread (short A, long B)
    - |z-score| < exit_threshold → EXIT position

    Args:
        kalman_model: Fitted KalmanModel instance.
        pairs (list): List of (symbol_A, symbol_B) tuples.
        entry_threshold (float): Z-score to enter trade.
        exit_threshold (float): Z-score to exit trade.
        zscore_window (int): Rolling window for z-score calculation.
    """

    def __init__(self,
                 kalman_model,
                 pairs: List,
                 entry_threshold: float = 2.0,
                 exit_threshold: float = 0.5,
                 zscore_window: int = 20):
        super().__init__("MeanReversion")
        self.kalman_model = kalman_model
        self.pairs = pairs
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.zscore_window = zscore_window
        self._open_positions: Dict[str, str] = {}  # pair_key → direction

    def generate_signals(self,
                          prices: pd.DataFrame,
                          **kwargs) -> Dict[str, float]:
        """Generate mean-reversion signals from Kalman spread z-scores.

        Args:
            prices: DataFrame with close prices for all symbols.

        Returns:
            dict: {symbol: signal} positive = long, negative = short.
        """
        signals = {}
        zscores = self.kalman_model.zscore(window=self.zscore_window)
        current_z = zscores[-1] if len(zscores) > 0 else 0.0

        for pair_A, pair_B in self.pairs:
            pair_key = f"{pair_A}_{pair_B}"

            if abs(current_z) < self.exit_threshold:
                # Exit signal
                if pair_key in self._open_positions:
                    signals[pair_A] = 0.0
                    signals[pair_B] = 0.0
                    del self._open_positions[pair_key]
                continue

            signal_strength = (abs(current_z) - self.entry_threshold) / self.entry_threshold
            signal_strength = float(np.clip(signal_strength, 0, 1))

            if current_z < -self.entry_threshold:
                # Spread is too low → buy A, sell B
                signals[pair_A] = signal_strength
                signals[pair_B] = -signal_strength
                self._open_positions[pair_key] = "long_spread"
            elif current_z > self.entry_threshold:
                # Spread is too high → sell A, buy B
                signals[pair_A] = -signal_strength
                signals[pair_B] = signal_strength
                self._open_positions[pair_key] = "short_spread"

        logger.debug(f"MeanReversion z-score={current_z:.3f} | signals={signals}")
        return signals

    def get_description(self) -> str:
        return (f"Kalman Pairs Mean-Reversion | entry z={self.entry_threshold} | "
                f"exit z={self.exit_threshold} | pairs={self.pairs}")


# ─────────────────────────────────────────────────────────────────────────────
# Trend-Following (ML/DL Signals)
# ─────────────────────────────────────────────────────────────────────────────

class TrendFollowingStrategy(BaseStrategy):
    """Trend-following strategy driven by ML / DL model predictions.

    Uses the ensemble model output (predicted next-period return) to
    generate directional positions. Applies GARCH volatility scaling.

    Args:
        model: Fitted model with predict() method (EnsembleModel or any model).
        symbols (list): Symbols to trade.
        long_threshold (float): Predicted return above this → BUY.
        short_threshold (float): Predicted return below this → SELL/SHORT.
        vol_scale (bool): Scale signals by inverse volatility.
    """

    def __init__(self,
                 model,
                 symbols: List[str],
                 long_threshold: float = 0.002,
                 short_threshold: float = -0.002,
                 vol_scale: bool = True):
        super().__init__("TrendFollowing")
        self.model = model
        self.symbols = symbols
        self.long_threshold = long_threshold
        self.short_threshold = short_threshold
        self.vol_scale = vol_scale

    def generate_signals(self,
                          features: pd.DataFrame,
                          garch_vols: Optional[Dict[str, float]] = None,
                          **kwargs) -> Dict[str, float]:
        """Generate trend signals from model predictions.

        Args:
            features: Feature matrix for the latest observation.
            garch_vols: {symbol: garch_vol} for volatility scaling.

        Returns:
            dict: {symbol: signal_strength}.
        """
        signals = {}
        garch_vols = garch_vols or {}

        # Predict expected return
        try:
            pred = self.model.predict(features)
            pred_return = float(pred[-1]) if len(pred) > 0 else 0.0
        except Exception as e:
            logger.error(f"Trend model prediction failed: {e}")
            return {sym: 0.0 for sym in self.symbols}

        # Map predicted return to signal
        for sym in self.symbols:
            raw_signal = 0.0
            if pred_return > self.long_threshold:
                raw_signal = min(pred_return / (self.long_threshold + 1e-8), 1.0)
            elif pred_return < self.short_threshold:
                raw_signal = max(pred_return / (abs(self.short_threshold) + 1e-8), -1.0)

            # Volatility scaling: reduce signal in high-vol regime
            if self.vol_scale and sym in garch_vols:
                vol = garch_vols[sym]
                target_vol = 0.15
                raw_signal = raw_signal * min(target_vol / (vol + 1e-8), 1.5)

            signals[sym] = float(np.clip(raw_signal, -1.0, 1.0))

        logger.debug(f"TrendFollowing pred_return={pred_return:.4f} | signals={signals}")
        return signals

    def get_description(self) -> str:
        return (f"Trend-Following [{self.model.name}] | "
                f"long>{self.long_threshold:.4f} | short<{self.short_threshold:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# Volatility-Adjusted Strategy
# ─────────────────────────────────────────────────────────────────────────────

class VolatilityAdjustedStrategy(BaseStrategy):
    """Wraps another strategy and scales signals by GARCH-volatility regime.

    During high-volatility periods, reduces exposure to limit risk.
    During low-volatility periods, allows larger positions.

    Args:
        base_strategy: An instance of any BaseStrategy subclass.
        vol_threshold_high (float): Annualised vol above which to reduce (0.30 = 30%).
        vol_threshold_low (float): Annualised vol below which to increase (0.10 = 10%).
        scale_high (float): Signal multiplier in high-vol (< 1).
        scale_low (float): Signal multiplier in low-vol (> 1, capped at 1.5).
    """

    def __init__(self,
                 base_strategy: BaseStrategy,
                 vol_threshold_high: float = 0.30,
                 vol_threshold_low: float = 0.10,
                 scale_high: float = 0.5,
                 scale_low: float = 1.25):
        super().__init__(f"VolAdj_{base_strategy.name}")
        self.base_strategy = base_strategy
        self.vol_threshold_high = vol_threshold_high
        self.vol_threshold_low = vol_threshold_low
        self.scale_high = scale_high
        self.scale_low = scale_low

    def generate_signals(self,
                          garch_vols: Dict[str, float],
                          **kwargs) -> Dict[str, float]:
        """Get base signals and scale by volatility regime.

        Args:
            garch_vols: {symbol: garch_annualised_vol}.
            **kwargs: Passed to base_strategy.generate_signals().

        Returns:
            dict: Volatility-scaled signals.
        """
        base_signals = self.base_strategy.generate_signals(**kwargs)
        scaled = {}

        for sym, sig in base_signals.items():
            vol = garch_vols.get(sym, 0.20)
            if vol > self.vol_threshold_high:
                scale = self.scale_high
            elif vol < self.vol_threshold_low:
                scale = self.scale_low
            else:
                # Linear interpolation between thresholds
                frac = ((vol - self.vol_threshold_low) /
                        (self.vol_threshold_high - self.vol_threshold_low))
                scale = self.scale_low - frac * (self.scale_low - self.scale_high)

            scaled[sym] = float(np.clip(sig * scale, -1.0, 1.0))

        return scaled

    def get_description(self) -> str:
        return (f"Volatility-Adjusted wrapper | base={self.base_strategy.name} | "
                f"high_vol_scale={self.scale_high} | low_vol_scale={self.scale_low}")


# ─────────────────────────────────────────────────────────────────────────────
# RL Policy Strategy
# ─────────────────────────────────────────────────────────────────────────────

class RLPolicyStrategy(BaseStrategy):
    """Strategy that delegates decisions to a trained RL agent.

    Wraps stable-baselines3 model predictions as trading signals.
    Converts discrete RL actions (HOLD/BUY/SELL) to signal strengths.

    Args:
        rl_model: Trained stable-baselines3 model (PPO/DQN/A2C).
        symbol (str): Symbol this RL strategy trades.
        deterministic (bool): Use deterministic policy.
    """

    ACTION_MAP = {0: 0.0, 1: 1.0, 2: -1.0}  # HOLD, BUY, SELL

    def __init__(self,
                 rl_model,
                 symbol: str,
                 deterministic: bool = True):
        super().__init__("RLPolicy")
        self.rl_model = rl_model
        self.symbol = symbol
        self.deterministic = deterministic

    def generate_signals(self,
                          observation: np.ndarray,
                          **kwargs) -> Dict[str, float]:
        """Get RL agent action and convert to signal.

        Args:
            observation: Current environment observation vector.

        Returns:
            dict: {symbol: signal_strength} from RL action.
        """
        try:
            action, _ = self.rl_model.predict(
                observation, deterministic=self.deterministic
            )
            signal = self.ACTION_MAP.get(int(action), 0.0)
        except Exception as e:
            logger.error(f"RL policy prediction failed: {e}")
            signal = 0.0

        return {self.symbol: signal}

    def get_description(self) -> str:
        return f"RL Policy Strategy | symbol={self.symbol}"


# ─────────────────────────────────────────────────────────────────────────────
# Composite Strategy (all strategies combined)
# ─────────────────────────────────────────────────────────────────────────────

class CompositeStrategy(BaseStrategy):
    """Combines signals from multiple strategies with configurable weights.

    Args:
        strategies (list): List of (BaseStrategy, weight) tuples.
    """

    def __init__(self, strategies: List):
        super().__init__("Composite")
        self.strategies = strategies  # [(strategy, weight)]

    def generate_signals(self, **kwargs) -> Dict[str, float]:
        """Aggregate signals from all sub-strategies using weighted average."""
        combined: Dict[str, List] = {}
        weights_total: Dict[str, float] = {}

        for strategy, weight in self.strategies:
            try:
                sigs = strategy.generate_signals(**kwargs)
                for sym, sig in sigs.items():
                    combined.setdefault(sym, []).append(sig * weight)
                    weights_total[sym] = weights_total.get(sym, 0) + weight
            except Exception as e:
                logger.warning(f"Strategy {strategy.name} failed: {e}")

        final = {}
        for sym in combined:
            total = sum(combined[sym])
            w = weights_total.get(sym, 1.0)
            final[sym] = float(np.clip(total / w, -1.0, 1.0))

        return final

    def get_description(self) -> str:
        desc = " + ".join([f"{s.name}×{w}" for s, w in self.strategies])
        return f"Composite [{desc}]"
