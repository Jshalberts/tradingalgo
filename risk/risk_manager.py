"""
Risk Manager – position sizing via margin + volatility targeting,
Kelly criterion, stop-loss/take-profit, drawdown controls,
and integration with the Options Hedge Manager.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass, field
from loguru import logger

from risk.options_hedging import OptionsHedgeManager


@dataclass
class Position:
    """Represents a live trading position."""
    symbol: str
    side: str                    # 'long' | 'short'
    quantity: float              # Units / shares
    entry_price: float
    current_price: float
    entry_date: str
    size_zar: float              # ZAR value at entry
    stop_loss: float = 0.0
    take_profit: float = 0.0
    margin_used: float = 0.0
    hedge_id: str = ""           # Options hedge reference
    unrealised_pnl: float = 0.0

    def update_price(self, new_price: float):
        self.current_price = new_price
        if self.side == "long":
            self.unrealised_pnl = (new_price - self.entry_price) * self.quantity
        else:
            self.unrealised_pnl = (self.entry_price - new_price) * self.quantity


class RiskManager:
    """Comprehensive risk management for the JSE trading algorithm.

    Handles:
    - Volatility-targeting position sizing (σ-targeting)
    - Fractional Kelly position sizing
    - Margin-based leverage control
    - Stop-loss and take-profit order management
    - Portfolio drawdown circuit breakers
    - Integration with OptionsHedgeManager for protective puts/collars
    - VaR / CVaR reporting
    - Sharpe and Sortino ratio monitoring

    Args:
        initial_capital (float): Starting portfolio NAV in ZAR.
        max_leverage (float): Maximum allowed leverage (e.g. 3.0).
        initial_margin_pct (float): Initial margin as fraction of position (0.33 = 33%).
        maintenance_margin_pct (float): Maintenance margin (0.25 = 25%).
        target_volatility (float): Annual portfolio volatility target (0.15 = 15%).
        max_position_pct (float): Max position as fraction of portfolio (0.20 = 20%).
        stop_loss_pct (float): Stop-loss threshold per position (0.05 = 5%).
        take_profit_pct (float): Take-profit threshold per position (0.08 = 8%).
        max_drawdown_pct (float): Portfolio-level drawdown circuit breaker (0.10 = 10%).
        max_daily_loss_pct (float): Daily loss limit (0.03 = 3%).
        enable_options_hedge (bool): Automatically apply protective puts.
        hedge_type (str): 'protective_put' | 'collar'.
    """

    def __init__(self,
                 initial_capital: float = 1_000_000.0,
                 max_leverage: float = 3.0,
                 initial_margin_pct: float = 0.33,
                 maintenance_margin_pct: float = 0.25,
                 target_volatility: float = 0.15,
                 max_position_pct: float = 0.20,
                 max_sector_pct: float = 0.40,
                 stop_loss_pct: float = 0.05,
                 take_profit_pct: float = 0.08,
                 max_drawdown_pct: float = 0.10,
                 max_daily_loss_pct: float = 0.03,
                 kelly_fraction: float = 0.25,
                 enable_options_hedge: bool = True,
                 hedge_type: str = "protective_put"):

        self.initial_capital = initial_capital
        self.nav = initial_capital
        self.cash = initial_capital
        self.max_leverage = max_leverage
        self.initial_margin_pct = initial_margin_pct
        self.maintenance_margin_pct = maintenance_margin_pct
        self.target_volatility = target_volatility
        self.max_position_pct = max_position_pct
        self.max_sector_pct = max_sector_pct
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.max_drawdown_pct = max_drawdown_pct
        self.max_daily_loss_pct = max_daily_loss_pct
        self.kelly_fraction = kelly_fraction
        self.enable_options_hedge = enable_options_hedge
        self.hedge_type = hedge_type

        # State
        self.positions: Dict[str, Position] = {}
        self.peak_nav = initial_capital
        self.daily_start_nav = initial_capital
        self.nav_history: List[float] = [initial_capital]
        self.pnl_history: List[float] = []
        self.is_trading_halted = False

        # Options hedge manager
        if enable_options_hedge:
            self.hedge_manager = OptionsHedgeManager()
        else:
            self.hedge_manager = None

    # ─────────────────────────────────────────────────────────────────────────
    # Position Sizing
    # ─────────────────────────────────────────────────────────────────────────

    def size_position_volatility_target(self,
                                        symbol: str,
                                        signal_strength: float,
                                        garch_vol: float,
                                        price: float) -> Dict:
        """Compute position size using volatility targeting.

        Target annual portfolio volatility = target_vol.
        Position size = (target_vol / asset_vol) × (nav × max_position_pct).

        Args:
            symbol: Asset ticker.
            signal_strength: Normalised signal [-1, +1].
            garch_vol: GARCH annualised volatility estimate.
            price: Current asset price.

        Returns:
            dict with 'units', 'size_zar', 'margin_required', 'side'.
        """
        if garch_vol <= 0:
            garch_vol = self.target_volatility

        # Cap volatility at 200% to avoid unrealistically tiny positions
        garch_vol = min(garch_vol, 2.0)

        vol_scalar = self.target_volatility / garch_vol
        max_size = self.nav * self.max_position_pct
        raw_size = min(max_size * vol_scalar * abs(signal_strength), max_size)

        # Apply leverage
        max_notional = self.cash * self.max_leverage
        size_zar = min(raw_size, max_notional)
        size_zar = max(size_zar, 0.0)

        units = size_zar / price if price > 0 else 0.0
        margin_required = size_zar * self.initial_margin_pct
        side = "long" if signal_strength > 0 else "short"

        return {
            "symbol": symbol,
            "side": side,
            "units": units,
            "size_zar": size_zar,
            "margin_required": margin_required,
            "garch_vol": garch_vol,
            "vol_scalar": vol_scalar,
        }

    def size_position_kelly(self,
                            symbol: str,
                            win_prob: float,
                            win_return: float,
                            loss_return: float,
                            price: float) -> Dict:
        """Compute position size using fractional Kelly criterion.

        Kelly fraction = (win_prob × win_return − loss_prob × abs(loss_return))
                         / win_return

        Args:
            symbol: Asset ticker.
            win_prob: Probability of winning trade (0–1).
            win_return: Expected win return (positive fraction, e.g. 0.05 = 5%).
            loss_return: Expected loss return (negative fraction, e.g. -0.03).
            price: Current asset price.

        Returns:
            dict with position sizing.
        """
        loss_prob = 1 - win_prob
        if win_return <= 0:
            return {"symbol": symbol, "side": "none", "units": 0, "size_zar": 0,
                    "margin_required": 0}

        kelly_raw = (win_prob * win_return - loss_prob * abs(loss_return)) / win_return
        kelly_f = max(0, kelly_raw) * self.kelly_fraction
        kelly_f = min(kelly_f, self.max_position_pct)

        size_zar = self.nav * kelly_f
        units = size_zar / price if price > 0 else 0.0
        margin_required = size_zar * self.initial_margin_pct
        side = "long" if kelly_f > 0 else "short"

        return {
            "symbol": symbol,
            "side": side,
            "units": units,
            "size_zar": size_zar,
            "margin_required": margin_required,
            "kelly_fraction": kelly_f,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Position Management
    # ─────────────────────────────────────────────────────────────────────────

    def open_position(self,
                      symbol: str,
                      side: str,
                      units: float,
                      price: float,
                      garch_vol: float = 0.25,
                      date_str: str = "",
                      sector: str = "") -> Optional[Position]:
        """Open a new position with stop-loss/take-profit and optional hedge.

        Args:
            symbol: Asset ticker.
            side: 'long' | 'short'.
            units: Number of shares/units.
            price: Entry price.
            garch_vol: GARCH volatility for option pricing.
            date_str: Entry date string.
            sector: Sector for concentration limits.

        Returns:
            Position object if opened, None if rejected.
        """
        if self.is_trading_halted:
            logger.warning("Trading halted — position rejected.")
            return None

        size_zar = units * price
        margin_required = size_zar * self.initial_margin_pct

        # Pre-trade checks
        if not self._pre_trade_checks(symbol, size_zar, margin_required, sector):
            return None

        # Set stop-loss and take-profit levels
        if side == "long":
            stop_loss = price * (1 - self.stop_loss_pct)
            take_profit = price * (1 + self.take_profit_pct)
        else:
            stop_loss = price * (1 + self.stop_loss_pct)
            take_profit = price * (1 - self.take_profit_pct)

        pos = Position(
            symbol=symbol,
            side=side,
            quantity=units,
            entry_price=price,
            current_price=price,
            entry_date=date_str,
            size_zar=size_zar,
            stop_loss=stop_loss,
            take_profit=take_profit,
            margin_used=margin_required,
        )
        self.positions[symbol] = pos
        self.cash -= margin_required

        logger.info(f"Opened {side} {symbol}: qty={units:.2f}, price={price:.4f}, "
                    f"size=ZAR {size_zar:,.0f}, margin=ZAR {margin_required:,.0f}, "
                    f"SL={stop_loss:.4f}, TP={take_profit:.4f}")

        # Apply protective options hedge
        if self.enable_options_hedge and self.hedge_manager and side == "long":
            self._apply_hedge(symbol, price, size_zar, garch_vol, pos)

        return pos

    def _apply_hedge(self, symbol: str, price: float, size_zar: float,
                     garch_vol: float, pos: Position):
        """Apply protective put or collar to the new long position."""
        try:
            if self.hedge_type == "protective_put":
                contract = self.hedge_manager.buy_protective_put(
                    symbol=symbol,
                    spot_price=price,
                    position_size_zar=size_zar,
                    garch_vol=garch_vol,
                    portfolio_value=self.nav,
                    position_id=f"{symbol}_{pos.entry_date}",
                )
                if contract:
                    self.cash -= contract.premium_paid
                    pos.hedge_id = f"{symbol}_{pos.entry_date}"
            elif self.hedge_type == "collar":
                put_c, call_c = self.hedge_manager.buy_collar(
                    symbol=symbol,
                    spot_price=price,
                    position_size_zar=size_zar,
                    garch_vol=garch_vol,
                    portfolio_value=self.nav,
                    position_id=f"{symbol}_{pos.entry_date}",
                )
                if put_c:
                    net_premium = (put_c.premium_paid +
                                   (call_c.premium_paid if call_c else 0))
                    self.cash -= net_premium
        except Exception as e:
            logger.error(f"Options hedge failed for {symbol}: {e}")

    def close_position(self,
                       symbol: str,
                       price: float,
                       date_str: str = "",
                       current_vol: float = 0.25,
                       days_held: int = 1) -> Dict:
        """Close an existing position and its hedge.

        Args:
            symbol: Ticker to close.
            price: Exit price.
            date_str: Exit date string.
            current_vol: Current volatility for options mark-to-market.
            days_held: How many days the position was held.

        Returns:
            dict: Realised PnL breakdown.
        """
        if symbol not in self.positions:
            logger.warning(f"No open position for {symbol}")
            return {}

        pos = self.positions.pop(symbol)
        pos.update_price(price)
        equity_pnl = pos.unrealised_pnl

        # Close options hedge
        options_pnl = 0.0
        if self.hedge_manager and pos.hedge_id:
            options_pnl = self.hedge_manager.close_hedge(
                symbol=symbol, spot_price=price,
                current_vol=current_vol, days_elapsed=days_held
            )

        # Return margin
        self.cash += pos.margin_used

        total_pnl = equity_pnl + options_pnl
        self.nav = self.cash + sum(
            p.quantity * p.current_price for p in self.positions.values()
        )
        self.pnl_history.append(total_pnl)
        self.nav_history.append(self.nav)

        logger.info(f"Closed {pos.side} {symbol}: equity_pnl=ZAR {equity_pnl:,.0f} | "
                    f"options_pnl=ZAR {options_pnl:,.0f} | total=ZAR {total_pnl:,.0f}")
        return {
            "symbol": symbol,
            "equity_pnl": equity_pnl,
            "options_pnl": options_pnl,
            "total_pnl": total_pnl,
            "days_held": days_held,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Daily Risk Checks
    # ─────────────────────────────────────────────────────────────────────────

    def update_positions(self, prices: Dict[str, float],
                         vols: Dict[str, float]) -> List[str]:
        """Update mark-to-market for all positions and check stop/take-profit.

        Args:
            prices: {symbol: current_price}.
            vols: {symbol: current_vol} for options update.

        Returns:
            List of symbols that hit stop-loss or take-profit.
        """
        triggers = []

        for symbol, pos in list(self.positions.items()):
            price = prices.get(symbol, pos.current_price)
            pos.update_price(price)

            # Stop-loss check
            if pos.side == "long" and price <= pos.stop_loss:
                logger.warning(f"STOP-LOSS triggered: {symbol} @ {price:.4f}")
                triggers.append(symbol)
                continue

            if pos.side == "short" and price >= pos.stop_loss:
                logger.warning(f"STOP-LOSS triggered (short): {symbol} @ {price:.4f}")
                triggers.append(symbol)
                continue

            # Take-profit check
            if pos.side == "long" and price >= pos.take_profit:
                logger.info(f"TAKE-PROFIT triggered: {symbol} @ {price:.4f}")
                triggers.append(symbol)
                continue

            if pos.side == "short" and price <= pos.take_profit:
                logger.info(f"TAKE-PROFIT triggered (short): {symbol} @ {price:.4f}")
                triggers.append(symbol)
                continue

        # Update portfolio NAV
        if self.positions:
            position_value = sum(
                pos.quantity * pos.current_price for pos in self.positions.values()
            )
            self.nav = self.cash + position_value
        self.nav_history.append(self.nav)

        # Drawdown check
        self.peak_nav = max(self.peak_nav, self.nav)
        drawdown = (self.peak_nav - self.nav) / self.peak_nav

        if drawdown >= self.max_drawdown_pct:
            logger.critical(f"MAX DRAWDOWN BREACHED: {drawdown:.2%} — HALTING TRADING")
            self.is_trading_halted = True

        # Daily loss check
        daily_pnl_pct = (self.nav - self.daily_start_nav) / self.daily_start_nav
        if daily_pnl_pct <= -self.max_daily_loss_pct:
            logger.warning(f"Daily loss limit hit: {daily_pnl_pct:.2%} — closing positions")
            triggers.extend(list(self.positions.keys()))

        # Margin call check
        for symbol, pos in list(self.positions.items()):
            if symbol in triggers:
                continue
            equity = pos.quantity * pos.current_price
            if equity < pos.margin_used * self.maintenance_margin_pct / self.initial_margin_pct:
                logger.warning(f"MARGIN CALL: {symbol}")
                triggers.append(symbol)

        return list(set(triggers))

    def start_of_day(self):
        """Reset daily tracking metrics."""
        self.daily_start_nav = self.nav

    # ─────────────────────────────────────────────────────────────────────────
    # Pre-trade Checks
    # ─────────────────────────────────────────────────────────────────────────

    def _pre_trade_checks(self, symbol: str, size_zar: float,
                          margin_required: float, sector: str = "") -> bool:
        """Validate a proposed trade against all risk limits.

        Returns:
            bool: True if trade is allowed.
        """
        # Already in position
        if symbol in self.positions:
            logger.info(f"Already holding {symbol} — skip duplicate.")
            return False

        # Max open positions
        max_positions = 8
        if len(self.positions) >= max_positions:
            logger.warning(f"Max positions ({max_positions}) reached.")
            return False

        # Position size limit
        if size_zar > self.nav * self.max_position_pct:
            logger.warning(f"{symbol}: size exceeds max position pct.")
            return False

        # Cash / margin availability
        if margin_required > self.cash * 0.95:
            logger.warning(f"{symbol}: insufficient margin. Need {margin_required:,.0f} ZAR.")
            return False

        # Trading halt check
        if self.is_trading_halted:
            logger.warning("Trading is halted.")
            return False

        return True

    # ─────────────────────────────────────────────────────────────────────────
    # Risk Metrics
    # ─────────────────────────────────────────────────────────────────────────

    def compute_metrics(self) -> Dict:
        """Compute comprehensive portfolio risk metrics."""
        navs = np.array(self.nav_history)
        if len(navs) < 3:
            return {}

        rets = np.diff(navs) / navs[:-1]
        ann_ret = (navs[-1] / navs[0]) ** (252 / len(navs)) - 1
        ann_vol = rets.std() * np.sqrt(252)
        sharpe = ann_ret / (ann_vol + 1e-10)

        # Sortino (downside deviation)
        downside = rets[rets < 0]
        sortino_vol = downside.std() * np.sqrt(252) if len(downside) > 0 else ann_vol
        sortino = ann_ret / (sortino_vol + 1e-10)

        # Max drawdown
        peak = navs[0]
        max_dd = 0.0
        for n in navs:
            peak = max(peak, n)
            dd = (peak - n) / peak
            max_dd = max(max_dd, dd)

        # VaR (historical)
        var_95 = -np.percentile(rets, 5) if len(rets) >= 20 else np.nan
        var_99 = -np.percentile(rets, 1) if len(rets) >= 20 else np.nan

        # CVaR (Expected Shortfall)
        cvar_95 = -rets[rets < -var_95].mean() if var_95 and len(rets) >= 20 else np.nan

        # Win rate
        n_pnl = len(self.pnl_history)
        win_rate = sum(p > 0 for p in self.pnl_history) / n_pnl if n_pnl > 0 else np.nan

        return {
            "nav": float(navs[-1]),
            "total_return": float((navs[-1] - navs[0]) / navs[0]),
            "annualised_return": float(ann_ret),
            "annualised_volatility": float(ann_vol),
            "sharpe_ratio": float(sharpe),
            "sortino_ratio": float(sortino),
            "max_drawdown": float(max_dd),
            "current_drawdown": float((self.peak_nav - navs[-1]) / self.peak_nav),
            "var_95": float(var_95) if not np.isnan(var_95) else None,
            "var_99": float(var_99) if not np.isnan(var_99) else None,
            "cvar_95": float(cvar_95) if not np.isnan(cvar_95) else None,
            "win_rate": float(win_rate) if not np.isnan(win_rate) else None,
            "n_trades": len(self.pnl_history),
            "open_positions": len(self.positions),
            "cash_zar": float(self.cash),
            "leverage": float(
                sum(p.size_zar for p in self.positions.values()) / (self.nav + 1e-8)
            ),
            "trading_halted": self.is_trading_halted,
        }

    def get_position_summary(self) -> pd.DataFrame:
        """Return a DataFrame of all open positions with risk metrics."""
        records = []
        for sym, pos in self.positions.items():
            pnl_pct = pos.unrealised_pnl / (pos.size_zar + 1e-8)
            records.append({
                "symbol": sym,
                "side": pos.side,
                "quantity": pos.quantity,
                "entry_price": pos.entry_price,
                "current_price": pos.current_price,
                "size_zar": pos.size_zar,
                "margin_used": pos.margin_used,
                "unrealised_pnl": pos.unrealised_pnl,
                "pnl_pct": pnl_pct,
                "stop_loss": pos.stop_loss,
                "take_profit": pos.take_profit,
                "has_hedge": bool(pos.hedge_id),
            })
        return pd.DataFrame(records)
