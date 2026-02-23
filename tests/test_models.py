"""
Comprehensive test suite for all trading algorithm modules.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timedelta


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def make_price_series(n: int = 500, seed: int = 42) -> pd.Series:
    """Generate synthetic AR(1) price series."""
    rng = np.random.default_rng(seed)
    log_returns = rng.normal(0.0003, 0.015, n)
    prices = 100 * np.exp(np.cumsum(log_returns))
    idx = pd.date_range("2019-01-01", periods=n, freq="B")
    return pd.Series(prices, index=idx, name="Close")


def make_ohlcv(n: int = 500) -> pd.DataFrame:
    close = make_price_series(n)
    spread = close * 0.005
    df = pd.DataFrame({
        "Open": close - spread * 0.5,
        "High": close + spread,
        "Low": close - spread,
        "Close": close,
        "Volume": np.random.randint(100_000, 1_000_000, n),
    }, index=close.index)
    return df


def make_features(n: int = 300, n_features: int = 30) -> tuple:
    rng = np.random.default_rng(0)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    X = pd.DataFrame(rng.normal(0, 1, (n, n_features)),
                     index=idx, columns=[f"f{i}" for i in range(n_features)])
    y = pd.Series(rng.normal(0, 0.01, n), index=idx, name="target")
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# ARIMA Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestARIMA:
    def test_fit_and_predict(self):
        from models.classical.arima_model import ARIMAModel
        prices = make_price_series(200)
        model = ARIMAModel(order=(1, 1, 1))
        model.fit(prices)
        assert model.is_fitted
        preds = model.predict(5)
        assert len(preds) == 5
        assert not np.any(np.isnan(preds))

    def test_save_load(self, tmp_path):
        from models.classical.arima_model import ARIMAModel
        prices = make_price_series(200)
        model = ARIMAModel(order=(2, 1, 2))
        model.fit(prices)
        fpath = tmp_path / "arima.pkl"
        model.save(fpath)
        loaded = ARIMAModel()
        loaded.load(fpath)
        assert loaded.is_fitted

    def test_residuals(self):
        from models.classical.arima_model import ARIMAModel
        prices = make_price_series(150)
        model = ARIMAModel(order=(1, 1, 0))
        model.fit(prices)
        resid = model.get_residuals()
        assert len(resid) > 0
        assert abs(np.mean(resid)) < 5


# ─────────────────────────────────────────────────────────────────────────────
# GARCH Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestGARCH:
    def test_fit_volatility_forecast(self):
        from models.classical.garch_model import GARCHModel
        prices = make_price_series(300)
        model = GARCHModel(p=1, q=1)
        model.fit(prices)
        assert model.is_fitted
        vol = model.predict(horizon=5)
        assert len(vol) == 5
        assert np.all(vol > 0)

    def test_var_es(self):
        from models.classical.garch_model import GARCHModel
        prices = make_price_series(300)
        model = GARCHModel()
        model.fit(prices)
        var = model.value_at_risk(confidence=0.95)
        es = model.expected_shortfall(confidence=0.99)
        assert var < 0
        assert es > 0  # ES is positive (loss magnitude)

    def test_conditional_vol_length(self):
        from models.classical.garch_model import GARCHModel
        prices = make_price_series(300)
        model = GARCHModel()
        model.fit(prices)
        cond_vol = model.conditional_volatility()
        assert len(cond_vol) > 200


# ─────────────────────────────────────────────────────────────────────────────
# Kalman Filter Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestKalman:
    def make_cointegrated_pair(self, n=400) -> pd.DataFrame:
        rng = np.random.default_rng(99)
        A = 100 + np.cumsum(rng.normal(0, 1, n))
        noise = rng.normal(0, 2, n)
        B = 0.7 * A + 50 + noise  # Cointegrated
        idx = pd.date_range("2019-01-01", periods=n, freq="B")
        return pd.DataFrame({"A": A, "B": B}, index=idx)

    def test_fit_and_hedge_ratio(self):
        from models.classical.kalman_model import KalmanModel
        pair_data = self.make_cointegrated_pair()
        model = KalmanModel()
        model.fit(pair_data)
        assert model.is_fitted
        hedge_ratios = model.hedge_ratios
        assert len(hedge_ratios) > 0
        # Hedge ratio should be close to 0.7
        assert 0.3 < hedge_ratios[-1] < 1.5

    def test_zscore(self):
        from models.classical.kalman_model import KalmanModel
        pair_data = self.make_cointegrated_pair()
        model = KalmanModel()
        model.fit(pair_data)
        zscores = model.zscore(window=20)
        non_nan = zscores[~np.isnan(zscores)]
        assert len(non_nan) > 0

    def test_online_update(self):
        from models.classical.kalman_model import KalmanModel
        pair_data = self.make_cointegrated_pair(300)
        model = KalmanModel()
        model.fit(pair_data)
        state_before = model.predict().copy()
        model.update([102.5, 122.0])
        state_after = model.predict()
        # State should change after update
        assert not np.allclose(state_before, state_after)


# ─────────────────────────────────────────────────────────────────────────────
# ML Model Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMLModels:
    def test_random_forest(self):
        from models.ml.ml_models import RandomForestModel
        X, y = make_features(300)
        model = RandomForestModel(n_estimators=50)
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == len(X)
        fi = model.get_feature_importance()
        assert fi is not None
        assert len(fi) == X.shape[1]

    def test_xgboost(self):
        from models.ml.ml_models import XGBoostModel
        X, y = make_features(300)
        model = XGBoostModel(n_estimators=50)
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == len(X)

    def test_lightgbm(self):
        from models.ml.ml_models import LightGBMModel
        X, y = make_features(300)
        model = LightGBMModel(n_estimators=50)
        model.fit(X, y)
        preds = model.predict(X)
        assert len(preds) == len(X)

    def test_directional_accuracy(self):
        from models.ml.ml_models import XGBoostModel
        X, y = make_features(500)
        model = XGBoostModel(n_estimators=100)
        model.fit(X.iloc[:400], y.iloc[:400])
        preds = model.predict(X.iloc[400:])
        y_test = y.iloc[400:].values
        dir_acc = np.mean(np.sign(preds) == np.sign(y_test))
        # Random baseline = 0.5; model should be at least 0.45–0.55
        assert 0.4 < dir_acc < 0.7


# ─────────────────────────────────────────────────────────────────────────────
# Options Pricing Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestOptions:
    def test_black_scholes_call_put_parity(self):
        from risk.options_hedging import BlackScholes
        S, K, T, r, sigma = 100.0, 100.0, 0.25, 0.0825, 0.25
        call = BlackScholes.price(S, K, T, r, sigma, "call")
        put = BlackScholes.price(S, K, T, r, sigma, "put")
        # Put-call parity: C - P = S - K*exp(-rT)
        parity = call - put - (S - K * np.exp(-r * T))
        assert abs(parity) < 0.01

    def test_put_delta_range(self):
        from risk.options_hedging import BlackScholes
        S, K, T, r, sigma = 100.0, 95.0, 0.25, 0.0825, 0.25
        delta = BlackScholes.delta(S, K, T, r, sigma, "put")
        assert -1 < delta < 0

    def test_implied_vol_roundtrip(self):
        from risk.options_hedging import BlackScholes
        S, K, T, r, sigma_true = 100.0, 100.0, 0.25, 0.0825, 0.22
        price = BlackScholes.price(S, K, T, r, sigma_true, "put")
        sigma_imp = BlackScholes.implied_vol(price, S, K, T, r, "put")
        assert abs(sigma_imp - sigma_true) < 0.005

    def test_protective_put_purchase(self):
        from risk.options_hedging import OptionsHedgeManager
        manager = OptionsHedgeManager()
        contract = manager.buy_protective_put(
            symbol="NPN.JO",
            spot_price=3000.0,
            position_size_zar=300_000.0,
            garch_vol=0.30,
            expiry_days=30,
            portfolio_value=1_000_000.0,
        )
        assert contract is not None
        assert contract.option_type == "put"
        assert contract.premium_paid > 0
        assert contract.premium_paid <= 1_000_000 * 0.02  # Budget constraint

    def test_collar_net_premium(self):
        from risk.options_hedging import OptionsHedgeManager
        manager = OptionsHedgeManager()
        put_c, call_c = manager.buy_collar(
            symbol="AGL.JO",
            spot_price=500.0,
            position_size_zar=200_000.0,
            garch_vol=0.25,
            expiry_days=30,
            portfolio_value=1_000_000.0,
        )
        assert put_c is not None
        assert call_c is not None
        net_premium = put_c.premium_paid + call_c.premium_paid  # Call is negative
        assert net_premium < put_c.premium_paid  # Collar cheaper than put alone


# ─────────────────────────────────────────────────────────────────────────────
# Risk Manager Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestRiskManager:
    def test_vol_target_sizing(self):
        from risk.risk_manager import RiskManager
        rm = RiskManager(initial_capital=1_000_000, enable_options_hedge=False)
        sizing = rm.size_position_volatility_target("NPN.JO", 0.8, 0.30, 3000.0)
        assert sizing["size_zar"] > 0
        assert sizing["size_zar"] <= 1_000_000 * 0.20
        assert sizing["side"] == "long"

    def test_kelly_sizing(self):
        from risk.risk_manager import RiskManager
        rm = RiskManager(initial_capital=1_000_000, enable_options_hedge=False)
        sizing = rm.size_position_kelly("NPN.JO", 0.6, 0.05, -0.03, 3000.0)
        assert sizing["size_zar"] >= 0

    def test_open_close_position(self):
        from risk.risk_manager import RiskManager
        rm = RiskManager(initial_capital=1_000_000, enable_options_hedge=False)
        pos = rm.open_position("TEST", "long", 100, 50.0)
        assert pos is not None
        assert "TEST" in rm.positions
        result = rm.close_position("TEST", 55.0, days_held=5)
        assert result["equity_pnl"] == pytest.approx(500.0, abs=1.0)
        assert "TEST" not in rm.positions

    def test_drawdown_halt(self):
        from risk.risk_manager import RiskManager
        rm = RiskManager(initial_capital=1_000_000,
                         max_drawdown_pct=0.10,
                         enable_options_hedge=False)
        rm.nav = 870_000  # 13% drawdown
        rm.peak_nav = 1_000_000
        rm.update_positions({}, {})
        assert rm.is_trading_halted

    def test_stop_loss_trigger(self):
        from risk.risk_manager import RiskManager
        rm = RiskManager(initial_capital=1_000_000,
                         stop_loss_pct=0.05,
                         enable_options_hedge=False)
        rm.open_position("ABC", "long", 100, 100.0)
        # Price drops 6% below entry → stop-loss
        triggers = rm.update_positions({"ABC": 93.0}, {"ABC": 0.20})
        assert "ABC" in triggers


# ─────────────────────────────────────────────────────────────────────────────
# RL Environment Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestRLEnv:
    def test_env_reset_and_step(self):
        from models.rl.trading_env import TradingEnv
        X, y = make_features(200)
        prices = make_price_series(200)
        prices.index = X.index
        env = TradingEnv(features=X, prices=prices)
        obs, info = env.reset()
        assert len(obs) == X.shape[1] + 3
        obs2, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert isinstance(reward, float)
        assert "nav" in info

    def test_env_full_episode(self):
        from models.rl.trading_env import TradingEnv
        X, y = make_features(100)
        prices = make_price_series(100)
        prices.index = X.index
        env = TradingEnv(features=X, prices=prices)
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done and steps < 200:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
        perf = env.get_performance()
        assert "sharpe_ratio" in perf
        assert perf["final_nav"] > -env.initial_capital  # Nav bounded by initial capital


# ─────────────────────────────────────────────────────────────────────────────
# Feature Pipeline Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestFeaturePipeline:
    def test_compute_features(self):
        from scripts.feature_pipeline import FeaturePipeline
        ohlcv = make_ohlcv(300)
        pipeline = FeaturePipeline(include_macro=False)
        feats = pipeline.compute_all(ohlcv)
        assert "log_return" in feats.columns
        assert "rsi_14" in feats.columns
        assert "macd" in feats.columns
        assert "garch_vol" in feats.columns
        assert len(feats) == len(ohlcv)

    def test_no_all_nan_columns(self):
        from scripts.feature_pipeline import FeaturePipeline
        ohlcv = make_ohlcv(300)
        pipeline = FeaturePipeline(include_macro=False)
        feats = pipeline.compute_all(ohlcv)
        all_nan_cols = [c for c in feats.columns if feats[c].isna().all()]
        assert len(all_nan_cols) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
