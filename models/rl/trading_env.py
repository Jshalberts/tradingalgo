"""
Reinforcement Learning Trading Environment.
OpenAI Gym-compatible environment for JSE equities / ZAR forex trading.
Supports margin trading and options hedging state tracking.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Tuple, Any
from loguru import logger

import gymnasium as gym
from gymnasium import spaces


class TradingEnv(gym.Env):
    """Custom Gym environment for JSE short-term equity / forex trading.

    State space:
        - Scaled feature vector (technical indicators, macro data)
        - Portfolio state: current position, unrealised PnL, margin utilisation

    Action space:
        - Discrete(3): 0=HOLD, 1=BUY (long), 2=SELL/SHORT

    Reward:
        - Configurable: raw PnL, Sharpe-based, or risk-adjusted.

    Args:
        features (pd.DataFrame): Feature matrix indexed by date.
        prices (pd.Series): Asset close prices aligned to features.
        initial_capital (float): Starting ZAR capital.
        commission_pct (float): Brokerage commission (0.0035 = 0.35%).
        slippage_bps (int): Slippage in basis points.
        max_leverage (float): Maximum leverage multiplier.
        reward_type (str): 'pnl' | 'sharpe' | 'risk_adjusted'.
        window_size (int): Number of steps in observation window.
        stop_loss_pct (float): Automatic stop-loss per position.
    """

    metadata = {"render_modes": ["human"]}

    HOLD = 0
    BUY = 1
    SELL = 2

    def __init__(self,
                 features: pd.DataFrame,
                 prices: pd.Series,
                 initial_capital: float = 1_000_000.0,
                 commission_pct: float = 0.0035,
                 slippage_bps: int = 5,
                 max_leverage: float = 3.0,
                 reward_type: str = "sharpe",
                 window_size: int = 1,
                 stop_loss_pct: float = 0.05):

        super().__init__()

        self.features = features.values.astype(np.float32)
        self.prices = prices.values.astype(np.float32)
        self.dates = features.index
        self.n_features = self.features.shape[1]

        self.initial_capital = initial_capital
        self.commission_pct = commission_pct
        self.slippage_bps = slippage_bps
        self.max_leverage = max_leverage
        self.reward_type = reward_type
        self.window_size = window_size
        self.stop_loss_pct = stop_loss_pct

        # Observation: features + [position, pnl_pct, margin_pct]
        n_obs = self.n_features + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_obs,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)  # HOLD, BUY, SELL

        # Episode state
        self._reset_state()

    def _reset_state(self):
        self.current_step = 0
        self.cash = self.initial_capital
        self.position = 0.0          # Number of shares / units
        self.position_value = 0.0
        self.entry_price = 0.0
        self.nav = self.initial_capital
        self.nav_history = [self.initial_capital]
        self.returns_history = []
        self.total_trades = 0
        self.total_commission = 0.0
        self.drawdown = 0.0
        self.peak_nav = self.initial_capital

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        self._reset_state()
        return self._get_obs(), {}

    def _get_obs(self) -> np.ndarray:
        """Build the observation vector."""
        step = min(self.current_step, len(self.features) - 1)
        feat = self.features[step].copy()

        # Normalise feature by row (clip to prevent extreme values)
        feat = np.clip(feat, -10, 10)

        position_flag = float(self.position > 0) - float(self.position < 0)
        pnl_pct = (self.nav - self.initial_capital) / self.initial_capital
        margin_pct = abs(self.position_value) / (self.nav * self.max_leverage + 1e-8)
        margin_pct = min(margin_pct, 1.0)

        return np.concatenate([feat, [position_flag, pnl_pct, margin_pct]]).astype(np.float32)

    def _apply_slippage(self, price: float, side: str) -> float:
        """Apply slippage: buy at slightly higher, sell at slightly lower."""
        slip = price * (self.slippage_bps / 10000)
        return price + slip if side == "buy" else price - slip

    def _compute_reward(self, prev_nav: float) -> float:
        """Compute step reward based on reward_type."""
        ret = (self.nav - prev_nav) / (prev_nav + 1e-8)

        if self.reward_type == "pnl":
            return float(ret)

        elif self.reward_type == "sharpe":
            self.returns_history.append(ret)
            if len(self.returns_history) < 2:
                return float(ret)
            r = np.array(self.returns_history[-30:])
            sharpe = r.mean() / (r.std() + 1e-8) * np.sqrt(252)
            return float(sharpe * 0.01)  # Scale down

        elif self.reward_type == "risk_adjusted":
            # Penalise drawdown
            dd_penalty = self.drawdown * 0.5
            return float(ret - dd_penalty)

        return float(ret)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one time step.

        Args:
            action: 0=HOLD, 1=BUY, 2=SELL.

        Returns:
            obs, reward, terminated, truncated, info
        """
        assert self.action_space.contains(action)

        prev_nav = self.nav
        price = float(self.prices[self.current_step])

        # ── Execute Action ────────────────────────────────────────────────
        if action == self.BUY and self.position <= 0:
            self._execute_buy(price)
        elif action == self.SELL and self.position >= 0:
            self._execute_sell(price)

        # ── Update position value ─────────────────────────────────────────
        if self.position != 0:
            self.position_value = self.position * price
        else:
            self.position_value = 0.0

        # ── Stop-loss check ───────────────────────────────────────────────
        if self.entry_price > 0 and self.position > 0:
            unrealised_loss = (price - self.entry_price) / self.entry_price
            if unrealised_loss < -self.stop_loss_pct:
                self._execute_sell(price, forced=True)

        # ── NAV ───────────────────────────────────────────────────────────
        self.nav = self.cash + self.position_value
        self.nav_history.append(self.nav)

        # Drawdown tracking
        if self.nav > self.peak_nav:
            self.peak_nav = self.nav
        self.drawdown = (self.peak_nav - self.nav) / (self.peak_nav + 1e-8)

        # Margin call: if NAV drops below 25% of position exposure
        if self.position_value > 0 and self.nav < self.position_value * 0.25:
            self._execute_sell(price, forced=True)
            logger.warning(f"Margin call triggered at step {self.current_step}")

        reward = self._compute_reward(prev_nav)

        # ── Advance step ──────────────────────────────────────────────────
        self.current_step += 1
        terminated = (
            self.current_step >= len(self.prices) - 1
            or self.nav <= self.initial_capital * 0.50  # 50% loss → episode end
            or self.drawdown >= 0.20                    # 20% drawdown hard stop
        )
        truncated = False

        info = {
            "nav": self.nav,
            "cash": self.cash,
            "position": self.position,
            "position_value": self.position_value,
            "drawdown": self.drawdown,
            "total_trades": self.total_trades,
            "total_commission": self.total_commission,
            "sharpe": self._rolling_sharpe(),
        }
        return self._get_obs(), reward, terminated, truncated, info

    def _execute_buy(self, price: float, forced: bool = False):
        """Open or add to long position using available margin."""
        buy_price = self._apply_slippage(price, "buy")
        # Size: use max_leverage of available cash
        max_spend = self.cash * self.max_leverage
        units = max_spend / (buy_price * (1 + self.commission_pct))
        units = max(0, units)
        cost = units * buy_price
        commission = cost * self.commission_pct

        self.cash -= (cost / self.max_leverage)  # Only initial margin required
        self.position += units
        self.entry_price = buy_price
        self.total_trades += 1
        self.total_commission += commission

    def _execute_sell(self, price: float, forced: bool = False):
        """Close long position or open short."""
        if self.position > 0:
            sell_price = self._apply_slippage(price, "sell")
            realised_pnl = (sell_price - self.entry_price) * self.position
            margin_returned = self.position * self.entry_price / self.max_leverage
            commission = self.position * sell_price * self.commission_pct
            self.cash = self.cash + margin_returned + realised_pnl - commission
            self.total_commission += commission
            self.position = 0.0
            self.entry_price = 0.0
            self.position_value = 0.0
        elif not forced:
            if self.cash <= 0:
                return  # No cash to open short
            short_price = self._apply_slippage(price, "sell")
            margin_used = max(self.cash * 0.5, 0)  # Use only 50% of cash as margin
            if margin_used <= 0:
                return
            units = margin_used / (short_price + 1e-8)
            commission = margin_used * self.commission_pct
            self.cash -= margin_used + commission
            self.cash = max(self.cash, 0)  # Floor at zero
            self.position = -units
            self.entry_price = short_price
            self.total_commission += commission
            self.total_trades += 1
    def _rolling_sharpe(self, window: int = 30) -> float:
        """Compute rolling Sharpe from NAV history."""
        if len(self.nav_history) < 3:
            return 0.0
        navs = np.array(self.nav_history[-window:])
        rets = np.diff(navs) / navs[:-1]
        if rets.std() < 1e-10:
            return 0.0
        return float(rets.mean() / rets.std() * np.sqrt(252))

    def render(self):
        print(f"Step: {self.current_step} | NAV: {self.nav:,.0f} ZAR | "
              f"Pos: {self.position:.2f} | Drawdown: {self.drawdown:.2%} | "
              f"Sharpe: {self._rolling_sharpe():.2f}")

    def get_performance(self) -> Dict:
        """Compute episode performance metrics."""
        navs = np.array(self.nav_history)
        rets = np.diff(navs) / navs[:-1] if len(navs) > 1 else np.array([0.0])

        total_return = (navs[-1] - navs[0]) / navs[0]
        ann_return = (1 + total_return) ** (252 / max(len(rets), 1)) - 1
        ann_vol = rets.std() * np.sqrt(252)
        sharpe = ann_return / (ann_vol + 1e-8)
        max_dd = self._max_drawdown(navs)

        return {
            "total_return": total_return,
            "annualised_return": ann_return,
            "annualised_volatility": ann_vol,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_dd,
            "total_trades": self.total_trades,
            "total_commission_zar": self.total_commission,
            "final_nav": float(navs[-1]),
        }

    @staticmethod
    def _max_drawdown(navs: np.ndarray) -> float:
        peak = navs[0]
        max_dd = 0.0
        for n in navs:
            peak = max(peak, n)
            dd = (peak - n) / peak
            max_dd = max(max_dd, dd)
        return max_dd
