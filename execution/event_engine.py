"""
Event Engine – asynchronous orchestrator for live trading.
Handles: data polling → signal generation → risk checks → order execution.
"""

import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional
from loguru import logger

import numpy as np
import pandas as pd


class SimulatedBroker:
    """Simulated broker for paper trading."""

    def __init__(self, initial_capital: float = 1_000_000.0):
        self.capital = initial_capital
        self.positions: Dict[str, Dict] = {}
        self.orders = []

    def place_order(self, symbol: str, side: str, quantity: float,
                    price: float, order_type: str = "market") -> Dict:
        order = {
            "id": f"ORD_{len(self.orders) + 1:04d}",
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "price": price,
            "type": order_type,
            "status": "filled",
            "timestamp": datetime.now().isoformat(),
        }
        self.orders.append(order)
        logger.info(f"Order placed: {order}")
        return order

    def get_positions(self) -> Dict:
        return self.positions.copy()

    def get_account(self) -> Dict:
        return {"capital": self.capital, "n_positions": len(self.positions)}


class EventEngine:
    """Asynchronous event-driven trading engine.

    Orchestrates the full live trading pipeline:
    1. Poll for new market data
    2. Compute features
    3. Generate model signals
    4. Apply risk management
    5. Execute orders via broker interface
    6. Monitor and log portfolio state

    Args:
        strategy: Fitted strategy instance.
        risk_manager: RiskManager instance.
        broker: Broker interface (SimulatedBroker or real broker).
        symbols (list): Symbols to trade.
        poll_interval (int): Seconds between data polls.
        trading_start_time (str): HH:MM for JSE open.
        trading_end_time (str): HH:MM for JSE close.
    """

    def __init__(self,
                 strategy,
                 risk_manager,
                 broker: Optional[SimulatedBroker] = None,
                 symbols: list = None,
                 poll_interval: int = 300,
                 trading_start_time: str = "09:00",
                 trading_end_time: str = "17:00"):
        self.strategy = strategy
        self.risk_manager = risk_manager
        self.broker = broker or SimulatedBroker()
        self.symbols = symbols or []
        self.poll_interval = poll_interval
        self.trading_start_time = trading_start_time
        self.trading_end_time = trading_end_time
        self._running = False
        self._event_queue: asyncio.Queue = asyncio.Queue()
        self.event_log = []

    def _is_trading_hours(self) -> bool:
        """Check if current time is within JSE trading hours."""
        now = datetime.now().strftime("%H:%M")
        return self.trading_start_time <= now <= self.trading_end_time

    async def _poll_market_data(self):
        """Continuously poll for new market data and push to event queue."""
        import yfinance as yf
        while self._running:
            if self._is_trading_hours():
                try:
                    for symbol in self.symbols:
                        ticker = yf.Ticker(symbol)
                        info = ticker.fast_info
                        price = getattr(info, "last_price", None)
                        if price:
                            event = {
                                "type": "PRICE_UPDATE",
                                "symbol": symbol,
                                "price": float(price),
                                "timestamp": datetime.now().isoformat(),
                            }
                            await self._event_queue.put(event)
                except Exception as e:
                    logger.error(f"Data poll error: {e}")

            await asyncio.sleep(self.poll_interval)

    async def _process_events(self):
        """Process events from the queue."""
        latest_prices: Dict[str, float] = {}

        while self._running:
            try:
                event = await asyncio.wait_for(self._event_queue.get(), timeout=1.0)
                self.event_log.append(event)

                if event["type"] == "PRICE_UPDATE":
                    latest_prices[event["symbol"]] = event["price"]

                    # When all symbols have updated, generate signals
                    if set(latest_prices.keys()) >= set(self.symbols[:3]):
                        await self._generate_and_execute(latest_prices)
                        latest_prices = {}

            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Event processing error: {e}")

    async def _generate_and_execute(self, prices: Dict[str, float]):
        """Run the signal → risk → execute pipeline."""
        try:
            # Generate signals
            signals = self.strategy.generate_signals(prices=prices)
            signals = self.strategy.apply_risk_management(signals)

            # Execute orders
            for symbol, signal in signals.items():
                price = prices.get(symbol, 0)
                if price <= 0:
                    continue

                if signal > 0.05 and symbol not in self.risk_manager.positions:
                    # Buy signal
                    sizing = self.risk_manager.size_position_volatility_target(
                        symbol, signal, 0.20, price
                    )
                    if sizing["size_zar"] > 0:
                        self.broker.place_order(
                            symbol, "buy", sizing["units"], price
                        )
                        self.risk_manager.open_position(
                            symbol, "long", sizing["units"], price
                        )

                elif signal < -0.05 and symbol in self.risk_manager.positions:
                    # Sell/close signal
                    pos = self.risk_manager.positions[symbol]
                    self.broker.place_order(symbol, "sell", pos.quantity, price)
                    self.risk_manager.close_position(symbol, price)

        except Exception as e:
            logger.error(f"Signal/execution error: {e}")

    async def _monitor(self):
        """Periodic portfolio monitoring and alerting."""
        while self._running:
            await asyncio.sleep(60)  # Check every minute
            metrics = self.risk_manager.compute_metrics()
            logger.info(f"Portfolio: NAV={metrics.get('nav', 0):,.0f} ZAR | "
                        f"Drawdown={metrics.get('current_drawdown', 0):.2%} | "
                        f"Sharpe={metrics.get('sharpe_ratio', 0):.3f}")

            # Alert on drawdown threshold
            if metrics.get("current_drawdown", 0) > 0.08:
                logger.warning(f"⚠️ Drawdown alert: {metrics['current_drawdown']:.2%}")

    async def run_async(self):
        """Run all async tasks concurrently."""
        self._running = True
        logger.info("Event engine starting …")

        tasks = [
            asyncio.create_task(self._poll_market_data()),
            asyncio.create_task(self._process_events()),
            asyncio.create_task(self._monitor()),
        ]

        try:
            await asyncio.gather(*tasks)
        except Exception as e:
            logger.error(f"Engine error: {e}")
        finally:
            self._running = False

    def start(self):
        """Start the event engine (blocking)."""
        asyncio.run(self.run_async())

    def stop(self):
        """Gracefully stop the engine."""
        self._running = False
        logger.info("Event engine stopped.")
