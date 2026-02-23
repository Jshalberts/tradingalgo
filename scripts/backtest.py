"""
Backtest Engine – walk-forward simulation of the full trading pipeline.
Includes slippage, commissions, margin costs, options premiums, and
comprehensive performance reporting.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from loguru import logger

from risk.risk_manager import RiskManager
from risk.options_hedging import OptionsHedgeManager


class BacktestEngine:
    """Walk-forward backtest for the JSE short-term trading algorithm.

    Simulates day-by-day signal generation, order execution with realistic
    market impact, margin-based position sizing, and protective options hedging.

    Args:
        initial_capital (float): Starting NAV in ZAR.
        commission_pct (float): Brokerage commission (0.0035 = 0.35%).
        slippage_bps (int): Slippage in basis points per trade.
        max_leverage (float): Maximum leverage multiple.
        enable_options_hedge (bool): Apply protective puts.
        hedge_type (str): 'protective_put' | 'collar'.
        results_path (str): Directory to save backtest results.
    """

    def __init__(self,
                 initial_capital: float = 1_000_000.0,
                 commission_pct: float = 0.0035,
                 slippage_bps: int = 5,
                 max_leverage: float = 3.0,
                 enable_options_hedge: bool = True,
                 hedge_type: str = "protective_put",
                 results_path: str = "data/meta/"):
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct
        self.slippage_bps = slippage_bps
        self.max_leverage = max_leverage
        self.enable_options_hedge = enable_options_hedge
        self.hedge_type = hedge_type
        self.results_path = Path(results_path)
        self.results_path.mkdir(parents=True, exist_ok=True)

        self.risk_mgr: Optional[RiskManager] = None
        self.trade_log: List[Dict] = []
        self.daily_log: List[Dict] = []

    def run(self,
            prices: pd.DataFrame,
            signals: pd.DataFrame,
            garch_vols: Optional[pd.DataFrame] = None,
            benchmark: Optional[pd.Series] = None) -> pd.DataFrame:
        """Run the backtest simulation.

        Args:
            prices: Close price DataFrame (date × symbol).
            signals: Signal DataFrame (date × symbol), values ∈ [-1, +1].
            garch_vols: GARCH volatility forecasts (date × symbol).
            benchmark: Optional benchmark return series (e.g. JSE ALSI).

        Returns:
            pd.DataFrame: Daily portfolio statistics.
        """
        self.risk_mgr = RiskManager(
            initial_capital=self.initial_capital,
            max_leverage=self.max_leverage,
            enable_options_hedge=self.enable_options_hedge,
            hedge_type=self.hedge_type,
        )

        symbols = prices.columns.tolist()
        dates = prices.index.tolist()
        n_days = len(dates)

        logger.info(f"Starting backtest: {n_days} days, {len(symbols)} symbols, "
                    f"capital=ZAR {self.initial_capital:,.0f}")

        position_open_date: Dict[str, int] = {}  # symbol → day index when opened

        for i, date in enumerate(dates):
            date_str = str(date.date()) if hasattr(date, "date") else str(date)
            self.risk_mgr.start_of_day()

            # ── Get today's prices and signals ─────────────────────────────
            day_prices = prices.loc[date].to_dict()
            day_signals = signals.loc[date].to_dict() if date in signals.index else {}
            day_vols = (garch_vols.loc[date].to_dict()
                        if garch_vols is not None and date in garch_vols.index
                        else {sym: 0.20 for sym in symbols})

            # ── Check for stop-loss/take-profit triggers ────────────────────
            triggers = self.risk_mgr.update_positions(day_prices, day_vols)
            for sym in triggers:
                if sym in self.risk_mgr.positions:
                    days_held = i - position_open_date.get(sym, i)
                    result = self.risk_mgr.close_position(
                        sym, day_prices.get(sym, 0),
                        date_str=date_str,
                        current_vol=day_vols.get(sym, 0.20),
                        days_held=days_held
                    )
                    if result:
                        self._log_trade(date_str, sym, "CLOSE_TRIGGER", result)

            # ── Act on signals ─────────────────────────────────────────────
            for sym in symbols:
                signal = day_signals.get(sym, 0.0)
                price = day_prices.get(sym, 0.0)
                gvol = day_vols.get(sym, 0.20)

                if price <= 0:
                    continue

                if sym in self.risk_mgr.positions:
                    # Already in position
                    pos = self.risk_mgr.positions[sym]
                    # Close if signal flips or goes neutral
                    if (signal == 0 or
                        (pos.side == "long" and signal < -0.1) or
                        (pos.side == "short" and signal > 0.1)):
                        days_held = i - position_open_date.get(sym, i)
                        result = self.risk_mgr.close_position(
                            sym, self._apply_slippage(price, pos.side),
                            date_str=date_str,
                            current_vol=gvol,
                            days_held=days_held
                        )
                        if result:
                            self._log_trade(date_str, sym, "CLOSE_SIGNAL", result)
                else:
                    # Open new position if signal is strong enough
                    if abs(signal) >= 0.05 and not self.risk_mgr.is_trading_halted:
                        sizing = self.risk_mgr.size_position_volatility_target(
                            symbol=sym,
                            signal_strength=signal,
                            garch_vol=gvol,
                            price=price,
                        )
                        if sizing["size_zar"] > 0 and sizing["units"] > 0:
                            entry_price = self._apply_slippage(
                                price, sizing["side"]
                            )
                            # Deduct commission
                            commission = sizing["size_zar"] * self.commission_pct

                            pos = self.risk_mgr.open_position(
                                symbol=sym,
                                side=sizing["side"],
                                units=sizing["units"],
                                price=entry_price,
                                garch_vol=gvol,
                                date_str=date_str,
                            )
                            if pos:
                                position_open_date[sym] = i
                                self.risk_mgr.cash -= commission
                                self._log_trade(date_str, sym, "OPEN", {
                                    "symbol": sym,
                                    "side": sizing["side"],
                                    "units": sizing["units"],
                                    "price": entry_price,
                                    "size_zar": sizing["size_zar"],
                                    "commission": commission,
                                })

            # ── Record daily snapshot ──────────────────────────────────────
            metrics = self.risk_mgr.compute_metrics()
            metrics["date"] = date_str
            metrics["n_signals_active"] = sum(1 for s in day_signals.values() if abs(s) >= 0.05)
            if benchmark is not None and date in benchmark.index:
                metrics["benchmark_nav"] = (
                    self.initial_capital * (1 + benchmark.loc[:date].add(1).prod() - 1)
                )
            self.daily_log.append(metrics)

        # ── Force close all remaining positions ────────────────────────────
        final_date_str = str(dates[-1].date()) if hasattr(dates[-1], "date") else str(dates[-1])
        for sym in list(self.risk_mgr.positions.keys()):
            days_held = len(dates) - position_open_date.get(sym, len(dates) - 1)
            self.risk_mgr.close_position(
                sym, prices.iloc[-1].get(sym, 0),
                date_str=final_date_str,
                current_vol=0.20,
                days_held=days_held
            )

        daily_df = pd.DataFrame(self.daily_log).set_index("date")
        self._save_results(daily_df)
        logger.info(f"Backtest complete. Final NAV=ZAR {self.risk_mgr.nav:,.0f} | "
                    f"Return={metrics.get('total_return', 0):.2%} | "
                    f"Sharpe={metrics.get('sharpe_ratio', 0):.3f}")
        return daily_df

    def _apply_slippage(self, price: float, side: str) -> float:
        """Apply bid-ask slippage to execution price."""
        slip = price * (self.slippage_bps / 10_000)
        return price + slip if side == "long" else price - slip

    def _log_trade(self, date: str, symbol: str, action: str, details: Dict):
        """Append trade to trade log."""
        record = {"date": date, "symbol": symbol, "action": action, **details}
        self.trade_log.append(record)

    def _save_results(self, daily_df: pd.DataFrame):
        """Save daily log and trade log to CSVs."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        daily_path = self.results_path / f"backtest_daily_{ts}.csv"
        trade_path = self.results_path / f"backtest_trades_{ts}.csv"

        daily_df.to_csv(daily_path)
        if self.trade_log:
            pd.DataFrame(self.trade_log).to_csv(trade_path, index=False)
        logger.info(f"Results saved → {daily_path} | {trade_path}")

    def compute_performance_report(self) -> pd.DataFrame:
        """Generate a comprehensive performance report.

        Returns:
            pd.DataFrame: Performance metrics table.
        """
        if not self.daily_log:
            return pd.DataFrame()

        daily = pd.DataFrame(self.daily_log)
        navs = daily["nav"].values if "nav" in daily else []

        if len(navs) < 3:
            return pd.DataFrame()

        rets = np.diff(navs) / navs[:-1]
        total_ret = (navs[-1] - navs[0]) / navs[0]
        ann_ret = (1 + total_ret) ** (252 / len(rets)) - 1
        ann_vol = rets.std() * np.sqrt(252)
        sharpe = ann_ret / (ann_vol + 1e-10)

        downside = rets[rets < 0]
        sortino_vol = downside.std() * np.sqrt(252) if len(downside) > 0 else ann_vol
        sortino = ann_ret / (sortino_vol + 1e-10)

        max_dd = daily["max_drawdown"].max() if "max_drawdown" in daily else 0
        win_rate = daily.get("win_rate", pd.Series([np.nan])).dropna().mean()

        n_trades = len(self.trade_log)
        open_trades = [t for t in self.trade_log if t["action"] == "OPEN"]
        close_trades = [t for t in self.trade_log if "CLOSE" in t["action"]]

        # Options cost
        option_costs = sum(
            t.get("equity_pnl", 0) - t.get("total_pnl", 0)
            for t in close_trades if "options_pnl" in t
        )

        report_data = {
            "Metric": [
                "Initial Capital (ZAR)", "Final NAV (ZAR)", "Total Return (%)",
                "Annualised Return (%)", "Annualised Volatility (%)",
                "Sharpe Ratio", "Sortino Ratio", "Max Drawdown (%)",
                "Win Rate (%)", "Total Trades", "Options Hedge Cost (ZAR)",
            ],
            "Value": [
                f"{self.initial_capital:,.0f}",
                f"{navs[-1]:,.0f}",
                f"{total_ret * 100:.2f}%",
                f"{ann_ret * 100:.2f}%",
                f"{ann_vol * 100:.2f}%",
                f"{sharpe:.3f}",
                f"{sortino:.3f}",
                f"{max_dd * 100:.2f}%",
                f"{win_rate * 100:.1f}%" if not np.isnan(win_rate) else "N/A",
                str(len(open_trades)),
                f"{option_costs:,.0f}",
            ]
        }
        return pd.DataFrame(report_data)


def walk_forward_backtest(prices: pd.DataFrame,
                          signals_fn,
                          n_splits: int = 5,
                          train_pct: float = 0.70,
                          initial_capital: float = 1_000_000.0,
                          **backtest_kwargs) -> List[Dict]:
    """Run walk-forward cross-validation of the strategy.

    Args:
        prices: Close price DataFrame.
        signals_fn: Callable(train_prices, test_prices) → signal DataFrame.
        n_splits: Number of walk-forward folds.
        train_pct: Fraction of data used for training in each fold.
        initial_capital: Starting capital per fold.
        **backtest_kwargs: Passed to BacktestEngine.

    Returns:
        list: Per-fold performance metrics.
    """
    n = len(prices)
    fold_size = n // n_splits
    results = []

    for i in range(n_splits):
        test_start = int(n * train_pct) + i * (fold_size // n_splits)
        test_end = test_start + fold_size // n_splits

        if test_end > n:
            break

        train = prices.iloc[:test_start]
        test = prices.iloc[test_start:test_end]

        logger.info(f"Fold {i+1}/{n_splits}: train={len(train)}, test={len(test)}")

        try:
            test_signals = signals_fn(train, test)
            engine = BacktestEngine(initial_capital=initial_capital, **backtest_kwargs)
            daily_df = engine.run(test, test_signals)
            report = engine.compute_performance_report()
            fold_result = {"fold": i + 1, "n_test": len(test), "report": report}
            results.append(fold_result)
        except Exception as e:
            logger.error(f"Fold {i+1} failed: {e}")

    return results
