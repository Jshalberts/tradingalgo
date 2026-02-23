"""
Options Hedging Module – Protective Puts and Collars.
Implements Black-Scholes pricing, delta calculation, and hedge sizing
for protective options strategies on JSE equity and ZAR forex positions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from loguru import logger
from scipy.stats import norm
from scipy.optimize import brentq


@dataclass
class OptionContract:
    """Represents a single option contract.

    Attributes:
        underlying: Ticker symbol.
        option_type: 'put' | 'call'.
        strike: Strike price in ZAR.
        expiry_days: Calendar days to expiration.
        quantity: Number of contracts (negative = short).
        premium_paid: Total premium paid in ZAR.
        implied_vol: Implied volatility at trade entry.
        delta: Option delta at entry.
        position_id: Reference to the equity position being hedged.
    """
    underlying: str
    option_type: str          # 'put' | 'call'
    strike: float
    expiry_days: int
    quantity: float
    premium_paid: float = 0.0
    implied_vol: float = 0.25
    delta: float = 0.0
    position_id: str = ""
    entry_date: str = ""

    @property
    def is_protective_put(self) -> bool:
        return self.option_type == "put" and self.quantity > 0

    @property
    def notional(self) -> float:
        return abs(self.quantity) * self.strike


class BlackScholes:
    """Black-Scholes option pricing and Greeks.

    Supports European puts and calls on equities and forex.
    For forex options uses Garman-Kohlhagen model (foreign rate = dividend yield).
    """

    @staticmethod
    def d1(S: float, K: float, T: float, r: float, sigma: float,
           q: float = 0.0) -> float:
        """Compute d1 parameter."""
        if T <= 0 or sigma <= 0:
            return 0.0
        return (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))

    @staticmethod
    def d2(S: float, K: float, T: float, r: float, sigma: float,
           q: float = 0.0) -> float:
        """Compute d2 parameter."""
        d1 = BlackScholes.d1(S, K, T, r, sigma, q)
        return d1 - sigma * np.sqrt(T)

    @classmethod
    def price(cls, S: float, K: float, T: float, r: float, sigma: float,
              option_type: str = "put", q: float = 0.0) -> float:
        """Compute theoretical option price.

        Args:
            S: Spot price.
            K: Strike price.
            T: Time to expiry in years.
            r: Domestic risk-free rate (annualised).
            sigma: Implied volatility (annualised).
            option_type: 'put' | 'call'.
            q: Dividend yield (or foreign risk-free rate for forex).

        Returns:
            float: Option price.
        """
        if T <= 0:
            return max(K - S, 0) if option_type == "put" else max(S - K, 0)

        d1 = cls.d1(S, K, T, r, sigma, q)
        d2 = cls.d2(S, K, T, r, sigma, q)

        if option_type == "call":
            return (S * np.exp(-q * T) * norm.cdf(d1)
                    - K * np.exp(-r * T) * norm.cdf(d2))
        else:  # put
            return (K * np.exp(-r * T) * norm.cdf(-d2)
                    - S * np.exp(-q * T) * norm.cdf(-d1))

    @classmethod
    def delta(cls, S: float, K: float, T: float, r: float, sigma: float,
              option_type: str = "put", q: float = 0.0) -> float:
        """Option delta (sensitivity to underlying price change)."""
        if T <= 0:
            return 0.0
        d1 = cls.d1(S, K, T, r, sigma, q)
        if option_type == "call":
            return np.exp(-q * T) * norm.cdf(d1)
        else:
            return np.exp(-q * T) * (norm.cdf(d1) - 1)

    @classmethod
    def gamma(cls, S: float, K: float, T: float, r: float, sigma: float,
              q: float = 0.0) -> float:
        """Option gamma (rate of change of delta)."""
        if T <= 0:
            return 0.0
        d1 = cls.d1(S, K, T, r, sigma, q)
        return np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))

    @classmethod
    def vega(cls, S: float, K: float, T: float, r: float, sigma: float,
             q: float = 0.0) -> float:
        """Option vega (sensitivity to volatility change)."""
        if T <= 0:
            return 0.0
        d1 = cls.d1(S, K, T, r, sigma, q)
        return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T) * 0.01  # Per 1% vol move

    @classmethod
    def implied_vol(cls, market_price: float, S: float, K: float, T: float,
                    r: float, option_type: str = "put",
                    q: float = 0.0) -> float:
        """Back out implied volatility from market price via Brent's method.

        Args:
            market_price: Observed option market price.
            S: Spot price.
            K: Strike.
            T: Time to expiry (years).
            r: Risk-free rate.
            option_type: 'put' | 'call'.
            q: Dividend / foreign rate.

        Returns:
            float: Implied volatility (annualised). Returns 0.25 if not solvable.
        """
        intrinsic = max(K - S, 0) if option_type == "put" else max(S - K, 0)
        if market_price <= intrinsic or T <= 0:
            return 0.25  # Default

        def objective(sigma):
            return cls.price(S, K, T, r, sigma, option_type, q) - market_price

        try:
            iv = brentq(objective, 1e-6, 10.0, xtol=1e-8, maxiter=200)
        except (ValueError, RuntimeError):
            iv = 0.25
        return iv


class OptionsHedgeManager:
    """Manages protective options hedges for equity and forex positions.

    Responsibilities:
    - Size protective puts (or collars) for long equity positions.
    - Size protective calls for short positions / FX exposure.
    - Roll expiring options.
    - Monitor and report hedge effectiveness.

    Args:
        risk_free_rate (float): South African prime rate proxy (annualised).
        max_premium_pct (float): Max % of portfolio value spent on premiums.
        hedge_ratio (float): Fraction of position to hedge (1.0 = full hedge).
        delta_target (float): Target option delta (e.g. -0.20 for 20-delta put).
        roll_days_before_expiry (int): Roll when this many days remain to expiry.
    """

    def __init__(self,
                 risk_free_rate: float = 0.0825,      # South African risk-free proxy
                 max_premium_pct: float = 0.02,
                 hedge_ratio: float = 1.0,
                 delta_target: float = -0.20,
                 roll_days_before_expiry: int = 5):
        self.risk_free_rate = risk_free_rate
        self.max_premium_pct = max_premium_pct
        self.hedge_ratio = hedge_ratio
        self.delta_target = delta_target
        self.roll_days_before_expiry = roll_days_before_expiry
        self.open_hedges: List[OptionContract] = []
        self.hedge_log: List[Dict] = []

    def _find_strike_for_delta(self, S: float, T: float, sigma: float,
                                target_delta: float = -0.20,
                                option_type: str = "put") -> float:
        """Find the strike price that achieves a target delta.

        Args:
            S: Spot price.
            T: Time to expiry (years).
            sigma: Implied volatility.
            target_delta: Desired delta (negative for puts).
            option_type: 'put' | 'call'.

        Returns:
            float: Strike price.
        """
        def delta_diff(K):
            d = BlackScholes.delta(S, K, T, self.risk_free_rate, sigma, option_type)
            return d - target_delta

        # Search range: 50% to 120% of spot
        low_k, high_k = 0.5 * S, 1.2 * S
        try:
            strike = brentq(delta_diff, low_k, high_k, xtol=0.01)
        except ValueError:
            # Fallback: ATM strike
            strike = S
        return round(strike, 2)

    def buy_protective_put(self,
                           symbol: str,
                           spot_price: float,
                           position_size_zar: float,
                           garch_vol: float,
                           expiry_days: int = 30,
                           portfolio_value: float = 1_000_000.0,
                           position_id: str = "") -> Optional[OptionContract]:
        """Purchase a protective put to hedge a long equity position.

        Args:
            symbol: Underlying ticker.
            spot_price: Current spot price in ZAR.
            position_size_zar: Total ZAR value of the position to hedge.
            garch_vol: GARCH-estimated annualised volatility (used for pricing).
            expiry_days: Days to expiration.
            portfolio_value: Total portfolio NAV in ZAR.
            position_id: Reference ID to the protected position.

        Returns:
            OptionContract if hedge purchased, else None.
        """
        T = expiry_days / 365.0
        sigma = garch_vol if garch_vol > 0.05 else 0.25

        # Find target delta strike
        strike = self._find_strike_for_delta(
            S=spot_price, T=T, sigma=sigma,
            target_delta=self.delta_target, option_type="put"
        )

        # Price the put
        put_price = BlackScholes.price(
            S=spot_price, K=strike, T=T,
            r=self.risk_free_rate, sigma=sigma, option_type="put"
        )

        # Number of contracts needed to hedge position_size_zar
        hedge_notional = position_size_zar * self.hedge_ratio
        n_contracts = hedge_notional / spot_price  # Units

        # Check premium budget
        total_premium = n_contracts * put_price
        max_premium = portfolio_value * self.max_premium_pct
        if total_premium > max_premium:
            # Scale down
            scale = max_premium / total_premium
            n_contracts *= scale
            total_premium = max_premium
            logger.warning(f"Put premium capped at {max_premium:,.0f} ZAR (budget). "
                           f"Hedge ratio reduced to {self.hedge_ratio * scale:.2%}")

        opt_delta = BlackScholes.delta(
            S=spot_price, K=strike, T=T,
            r=self.risk_free_rate, sigma=sigma, option_type="put"
        )

        contract = OptionContract(
            underlying=symbol,
            option_type="put",
            strike=strike,
            expiry_days=expiry_days,
            quantity=n_contracts,
            premium_paid=total_premium,
            implied_vol=sigma,
            delta=opt_delta,
            position_id=position_id,
        )
        self.open_hedges.append(contract)

        self.hedge_log.append({
            "action": "buy_put",
            "symbol": symbol,
            "strike": strike,
            "expiry_days": expiry_days,
            "quantity": n_contracts,
            "premium_zar": total_premium,
            "delta": opt_delta,
            "vol": sigma,
        })
        logger.info(f"Protective put: {symbol} K={strike:.2f} "
                    f"({expiry_days}D) | qty={n_contracts:.1f} | "
                    f"premium=ZAR {total_premium:,.0f} | δ={opt_delta:.3f}")
        return contract

    def buy_collar(self,
                   symbol: str,
                   spot_price: float,
                   position_size_zar: float,
                   garch_vol: float,
                   expiry_days: int = 30,
                   portfolio_value: float = 1_000_000.0,
                   call_delta_target: float = 0.30,
                   position_id: str = "") -> Tuple[Optional[OptionContract],
                                                   Optional[OptionContract]]:
        """Implement a collar: buy put + sell call to finance the hedge.

        The sold call premium offsets put cost but caps upside.

        Args:
            symbol: Underlying ticker.
            spot_price: Spot price.
            position_size_zar: Position size to collar.
            garch_vol: GARCH volatility estimate.
            expiry_days: Days to expiration.
            portfolio_value: Portfolio NAV.
            call_delta_target: Target delta for the sold call (positive).
            position_id: Reference to underlying position.

        Returns:
            (OptionContract put, OptionContract call) pair.
        """
        # Buy the put
        put_contract = self.buy_protective_put(
            symbol, spot_price, position_size_zar,
            garch_vol, expiry_days, portfolio_value, position_id
        )

        if put_contract is None:
            return None, None

        T = expiry_days / 365.0
        sigma = garch_vol if garch_vol > 0.05 else 0.25

        # Find the call strike for the sold call
        call_strike = self._find_strike_for_delta(
            S=spot_price, T=T, sigma=sigma,
            target_delta=call_delta_target, option_type="call"
        )

        call_price = BlackScholes.price(
            S=spot_price, K=call_strike, T=T,
            r=self.risk_free_rate, sigma=sigma, option_type="call"
        )

        n_contracts = put_contract.quantity
        call_premium_received = n_contracts * call_price
        call_delta = BlackScholes.delta(
            S=spot_price, K=call_strike, T=T,
            r=self.risk_free_rate, sigma=sigma, option_type="call"
        )

        call_contract = OptionContract(
            underlying=symbol,
            option_type="call",
            strike=call_strike,
            expiry_days=expiry_days,
            quantity=-n_contracts,   # Negative = short call
            premium_paid=-call_premium_received,  # Negative = premium received
            implied_vol=sigma,
            delta=call_delta,
            position_id=position_id,
        )
        self.open_hedges.append(call_contract)

        net_premium = put_contract.premium_paid - call_premium_received
        logger.info(f"Collar: {symbol} | Put K={put_contract.strike:.2f} "
                    f"/ Call K={call_strike:.2f} | Net premium=ZAR {net_premium:,.0f}")
        return put_contract, call_contract

    def value_hedges(self, spot_price: float, symbol: str,
                     current_vol: float, days_elapsed: int) -> Dict:
        """Mark-to-market all open option hedges for a given symbol.

        Args:
            spot_price: Current spot price.
            symbol: Underlying ticker.
            current_vol: Current implied/GARCH volatility.
            days_elapsed: Days since option purchase.

        Returns:
            dict: Mark-to-market summary.
        """
        total_mtm = 0.0
        total_delta = 0.0

        for contract in self.open_hedges:
            if contract.underlying != symbol:
                continue
            remaining_days = max(contract.expiry_days - days_elapsed, 0)
            T = remaining_days / 365.0
            price = BlackScholes.price(
                S=spot_price, K=contract.strike, T=T,
                r=self.risk_free_rate, sigma=current_vol,
                option_type=contract.option_type
            )
            mtm_value = contract.quantity * price
            total_mtm += mtm_value

            delta = BlackScholes.delta(
                S=spot_price, K=contract.strike, T=T,
                r=self.risk_free_rate, sigma=current_vol,
                option_type=contract.option_type
            )
            total_delta += contract.quantity * delta

        return {
            "symbol": symbol,
            "mtm_value_zar": total_mtm,
            "net_delta": total_delta,
            "n_contracts": len([c for c in self.open_hedges if c.underlying == symbol]),
        }

    def should_roll(self, contract: OptionContract, days_elapsed: int) -> bool:
        """Check if an option should be rolled forward."""
        remaining = contract.expiry_days - days_elapsed
        return remaining <= self.roll_days_before_expiry

    def close_hedge(self, symbol: str, spot_price: float,
                    current_vol: float, days_elapsed: int) -> float:
        """Close and remove all hedges for a symbol, returning ZAR PnL.

        Args:
            symbol: Underlying ticker.
            spot_price: Current price.
            current_vol: Current implied vol.
            days_elapsed: Days since position open.

        Returns:
            float: Realised hedge PnL in ZAR.
        """
        total_pnl = 0.0
        remaining_hedges = []

        for contract in self.open_hedges:
            if contract.underlying != symbol:
                remaining_hedges.append(contract)
                continue
            remaining_days = max(contract.expiry_days - days_elapsed, 0)
            T = remaining_days / 365.0
            current_price = BlackScholes.price(
                S=spot_price, K=contract.strike, T=T,
                r=self.risk_free_rate, sigma=current_vol,
                option_type=contract.option_type
            )
            # Sell back options: PnL = current value - cost
            pnl = (current_price * contract.quantity) - contract.premium_paid
            total_pnl += pnl

        self.open_hedges = remaining_hedges
        logger.info(f"Closed hedges for {symbol}: PnL=ZAR {total_pnl:,.0f}")
        return total_pnl

    def compute_portfolio_delta(self, portfolio_positions: Dict[str, Dict],
                                current_prices: Dict[str, float],
                                current_vols: Dict[str, float],
                                days_elapsed: Dict[str, int]) -> Dict[str, float]:
        """Compute net portfolio delta including option hedges.

        Args:
            portfolio_positions: {symbol: {'size_zar': float}} equity positions.
            current_prices: {symbol: float} current prices.
            current_vols: {symbol: float} GARCH volatility estimates.
            days_elapsed: {symbol: int} days since hedge purchase.

        Returns:
            dict: {symbol: net_delta}
        """
        net_deltas = {}
        for symbol, pos in portfolio_positions.items():
            equity_delta = pos.get("size_zar", 0)  # Long equity = positive delta
            hedge_info = self.value_hedges(
                spot_price=current_prices.get(symbol, 0),
                symbol=symbol,
                current_vol=current_vols.get(symbol, 0.25),
                days_elapsed=days_elapsed.get(symbol, 0),
            )
            option_delta_zar = hedge_info["net_delta"] * current_prices.get(symbol, 0)
            net_deltas[symbol] = equity_delta + option_delta_zar

        return net_deltas

    def get_hedge_summary(self) -> pd.DataFrame:
        """Return a DataFrame summary of all open option hedges."""
        if not self.open_hedges:
            return pd.DataFrame()
        records = [
            {
                "underlying": c.underlying,
                "type": c.option_type,
                "strike": c.strike,
                "expiry_days": c.expiry_days,
                "quantity": c.quantity,
                "premium_paid_zar": c.premium_paid,
                "delta": c.delta,
                "implied_vol": c.implied_vol,
                "position_id": c.position_id,
            }
            for c in self.open_hedges
        ]
        return pd.DataFrame(records)
