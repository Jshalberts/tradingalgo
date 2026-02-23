"""
Model Training Orchestrator – trains all classical, ML, DL and RL models,
builds ensemble, and saves everything to disk.
"""

import os
import sys
import yaml
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional, Tuple
from datetime import datetime
from loguru import logger

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.fetch_data import fetch_all_symbols, preprocess, build_macro_dataframe
from scripts.feature_pipeline import FeaturePipeline
from models.classical.arima_model import ARIMAModel
from models.classical.garch_model import GARCHModel
from models.classical.kalman_model import KalmanModel
from models.classical.cointegration import CointegrationAnalyser
from models.ml.ml_models import RandomForestModel, XGBoostModel, LightGBMModel, SVMModel
from models.dl.dl_models import LSTMModel, CNNModel, TransformerModel
from models.ensemble.ensemble_model import EnsembleModel


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_model_config(path: str = "config/models.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def prepare_data(symbol: str,
                 raw_data: Dict,
                 macro_df: Optional[pd.DataFrame],
                 cfg: dict,
                 mcfg: dict) -> Tuple[pd.DataFrame, pd.Series]:
    """Prepare features and targets for a single symbol.

    Returns:
        (X, y): Feature DataFrame and target return series.
    """
    df = raw_data.get(symbol)
    if df is None or df.empty:
        return pd.DataFrame(), pd.Series()

    df = preprocess(df)

    # GARCH volatility
    garch = GARCHModel(
        p=mcfg["garch"]["p"],
        q=mcfg["garch"]["q"],
        vol_model=mcfg["garch"]["vol_model"],
        dist=mcfg["garch"]["dist"],
    )
    try:
        garch.fit(df["Close"])
        garch_vol_series = pd.Series(
            garch.conditional_volatility(),
            index=df.index[-len(garch.conditional_volatility()):]
        )
    except Exception as e:
        logger.warning(f"GARCH failed for {symbol}: {e}")
        garch_vol_series = None

    pipeline = FeaturePipeline(include_macro=cfg["data"].get("use_macro", True))
    feats = pipeline.compute_all(df, macro=macro_df, garch_vol=garch_vol_series)

    # Drop rows with NaN (first ~50 rows due to rolling windows)
    feats = feats.dropna()

    # Separate features and target
    target_col = "target_1d"
    feature_cols = [c for c in feats.columns if c not in {"target_1d", "target_direction"}]

    X = feats[feature_cols]
    y = feats[target_col]

    return X, y


def train_all_models(symbol: str,
                     X: pd.DataFrame,
                     y: pd.Series,
                     mcfg: dict,
                     models_dir: str = "models/saved/",
                     val_pct: float = 0.10,
                     test_pct: float = 0.10) -> Dict:
    """Train all model types for a single symbol and save to disk.

    Args:
        symbol: Asset ticker.
        X: Feature matrix.
        y: Target returns.
        mcfg: Model hyperparameter config dict.
        models_dir: Directory to save trained models.
        val_pct: Validation fraction.
        test_pct: Test fraction (held out, not used for training).

    Returns:
        dict: {model_name: fitted_model_instance}.
    """
    save_dir = Path(models_dir) / symbol.replace(".", "_").replace("=", "_")
    save_dir.mkdir(parents=True, exist_ok=True)

    n = len(X)
    n_val = int(n * val_pct)
    n_test = int(n * test_pct)
    n_train = n - n_val - n_test

    X_train = X.iloc[:n_train]
    y_train = y.iloc[:n_train]
    X_val = X.iloc[n_train:n_train + n_val]
    y_val = y.iloc[n_train:n_train + n_val]

    logger.info(f"Training {symbol}: train={n_train}, val={n_val}, test={n_test}")

    trained = {}

    # ── ARIMA ────────────────────────────────────────────────────────────────
    try:
        arima = ARIMAModel(
            auto_order=mcfg["arima"]["auto_order"],
            order=tuple(mcfg["arima"]["default_order"]),
        )
        prices = X_train.iloc[:, X_train.columns.tolist().index("log_return")
                              if "log_return" in X_train.columns else 0]
        close_prices = (1 + prices).cumprod() * 100  # Reconstruct synthetic price
        arima.fit(close_prices)
        arima.save(save_dir / "arima.pkl")
        trained["arima"] = arima
        logger.info(f"{symbol} ARIMA trained ✓")
    except Exception as e:
        logger.error(f"{symbol} ARIMA failed: {e}")

    # ── GARCH ─────────────────────────────────────────────────────────────────
    try:
        garch = GARCHModel(
            p=mcfg["garch"]["p"],
            q=mcfg["garch"]["q"],
            vol_model=mcfg["garch"]["vol_model"],
            dist=mcfg["garch"]["dist"],
        )
        garch.fit(y_train)
        garch.save(save_dir / "garch.pkl")
        trained["garch"] = garch
        logger.info(f"{symbol} GARCH trained ✓")
    except Exception as e:
        logger.error(f"{symbol} GARCH failed: {e}")

    # ── Random Forest ─────────────────────────────────────────────────────────
    try:
        rf_cfg = mcfg["random_forest"]
        rf = RandomForestModel(
            n_estimators=rf_cfg["n_estimators"],
            max_depth=rf_cfg["max_depth"],
            min_samples_split=rf_cfg["min_samples_split"],
            min_samples_leaf=rf_cfg["min_samples_leaf"],
        )
        rf.fit(X_train, y_train)
        rf.save(save_dir / "random_forest.pkl")
        trained["random_forest"] = rf
        logger.info(f"{symbol} RandomForest trained ✓")
    except Exception as e:
        logger.error(f"{symbol} RandomForest failed: {e}")

    # ── XGBoost ───────────────────────────────────────────────────────────────
    try:
        xgb_cfg = mcfg["xgboost"]
        xgb_model = XGBoostModel(
            n_estimators=xgb_cfg["n_estimators"],
            max_depth=xgb_cfg["max_depth"],
            learning_rate=xgb_cfg["learning_rate"],
            subsample=xgb_cfg["subsample"],
        )
        xgb_model.fit(X_train, y_train, X_val=X_val.values, y_val=y_val.values)
        xgb_model.save(save_dir / "xgboost.pkl")
        trained["xgboost"] = xgb_model
        logger.info(f"{symbol} XGBoost trained ✓")
    except Exception as e:
        logger.error(f"{symbol} XGBoost failed: {e}")

    # ── LightGBM ──────────────────────────────────────────────────────────────
    try:
        lgb_cfg = mcfg["lightgbm"]
        lgb_model = LightGBMModel(
            n_estimators=lgb_cfg["n_estimators"],
            max_depth=lgb_cfg["max_depth"],
            learning_rate=lgb_cfg["learning_rate"],
        )
        lgb_model.fit(X_train, y_train, X_val=X_val.values, y_val=y_val.values)
        lgb_model.save(save_dir / "lgbm.pkl")
        trained["lgbm"] = lgb_model
        logger.info(f"{symbol} LightGBM trained ✓")
    except Exception as e:
        logger.error(f"{symbol} LightGBM failed: {e}")

    # ── LSTM ──────────────────────────────────────────────────────────────────
    try:
        lstm_cfg = mcfg["lstm"]
        lstm = LSTMModel(
            hidden_sizes=lstm_cfg["units"],
            dropout=lstm_cfg["dropout"],
            sequence_length=lstm_cfg["sequence_length"],
            batch_size=lstm_cfg["batch_size"],
            epochs=lstm_cfg["epochs"],
            patience=lstm_cfg["patience"],
            learning_rate=lstm_cfg["learning_rate"],
        )
        lstm.fit(X_train, y_train)
        lstm.save(save_dir / "lstm.pkl")
        trained["lstm"] = lstm
        logger.info(f"{symbol} LSTM trained ✓")
    except Exception as e:
        logger.error(f"{symbol} LSTM failed: {e}")

    # ── CNN ───────────────────────────────────────────────────────────────────
    try:
        cnn_cfg = mcfg["cnn"]
        cnn = CNNModel(
            filters=cnn_cfg["filters"],
            kernel_sizes=cnn_cfg["kernel_sizes"],
            dropout=cnn_cfg["dropout"],
            sequence_length=cnn_cfg["sequence_length"],
            epochs=cnn_cfg["epochs"],
            patience=cnn_cfg["patience"],
        )
        cnn.fit(X_train, y_train)
        cnn.save(save_dir / "cnn.pkl")
        trained["cnn"] = cnn
        logger.info(f"{symbol} CNN trained ✓")
    except Exception as e:
        logger.error(f"{symbol} CNN failed: {e}")

    # ── Transformer ───────────────────────────────────────────────────────────
    try:
        tr_cfg = mcfg["transformer"]
        transformer = TransformerModel(
            d_model=tr_cfg["d_model"],
            nhead=tr_cfg["nhead"],
            num_encoder_layers=tr_cfg["num_encoder_layers"],
            dim_feedforward=tr_cfg["dim_feedforward"],
            dropout=tr_cfg["dropout"],
            sequence_length=tr_cfg["sequence_length"],
            epochs=tr_cfg["epochs"],
            patience=tr_cfg["patience"],
        )
        transformer.fit(X_train, y_train)
        transformer.save(save_dir / "transformer.pkl")
        trained["transformer"] = transformer
        logger.info(f"{symbol} Transformer trained ✓")
    except Exception as e:
        logger.error(f"{symbol} Transformer failed: {e}")

    # ── Ensemble ──────────────────────────────────────────────────────────────
    try:
        if len(trained) >= 2:
            # Only stack ML / DL models (not ARIMA/GARCH which are different interfaces)
            stack_models = {k: v for k, v in trained.items()
                            if k not in {"arima", "garch"}}
            if stack_models:
                ensemble = EnsembleModel(
                    models=stack_models,
                    method="stacking",
                    weights=None,
                )
                ensemble.fit(X_train, y_train)
                ensemble.save(save_dir / "ensemble.pkl")
                trained["ensemble"] = ensemble
                logger.info(f"{symbol} Ensemble trained ✓")
    except Exception as e:
        logger.error(f"{symbol} Ensemble failed: {e}")

    # ── Summary ───────────────────────────────────────────────────────────────
    summary = {
        "symbol": symbol,
        "timestamp": datetime.now().isoformat(),
        "models_trained": list(trained.keys()),
        "n_train": n_train,
        "n_features": X_train.shape[1],
    }
    with open(save_dir / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"✅ {symbol}: {len(trained)} models trained and saved → {save_dir}")
    return trained


def train_rl_agent(symbol: str,
                   X: pd.DataFrame,
                   prices: pd.Series,
                   mcfg: dict,
                   models_dir: str = "models/saved/",
                   total_timesteps: int = 300_000):
    """Train PPO RL agent for a specific symbol.

    Args:
        symbol: Asset ticker.
        X: Feature matrix.
        prices: Close price series aligned to X.
        mcfg: Model config.
        models_dir: Save directory.
        total_timesteps: RL training steps.
    """
    try:
        from models.rl.trading_env import TradingEnv
        from models.rl.rl_agents import train_ppo_agent

        n = len(X)
        n_train = int(n * 0.80)

        X_train = X.iloc[:n_train]
        prices_train = prices.iloc[:n_train]
        X_eval = X.iloc[n_train:]
        prices_eval = prices.iloc[n_train:]

        train_env = TradingEnv(
            features=X_train,
            prices=prices_train,
            reward_type=mcfg["rl"]["reward_type"],
        )
        eval_env = TradingEnv(
            features=X_eval,
            prices=prices_eval,
            reward_type=mcfg["rl"]["reward_type"],
        )

        save_dir = Path(models_dir) / symbol.replace(".", "_").replace("=", "_")
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = str(save_dir / "ppo_agent")

        ppo = train_ppo_agent(
            env=train_env,
            total_timesteps=total_timesteps,
            learning_rate=mcfg["rl"]["learning_rate"],
            n_steps=mcfg["rl"]["n_steps"],
            batch_size=mcfg["rl"]["batch_size"],
            n_epochs=mcfg["rl"]["n_epochs"],
            gamma=mcfg["rl"]["gamma"],
            save_path=save_path,
            eval_env=eval_env,
        )
        logger.info(f"{symbol} PPO RL agent trained ✓")
        return ppo
    except Exception as e:
        logger.error(f"{symbol} RL training failed: {e}")
        return None


def main():
    """Main training pipeline – downloads data, trains all models for all symbols."""
    logger.info("=" * 60)
    logger.info("JSE SHORT-TERM TRADING ALGORITHM – MODEL TRAINING")
    logger.info("=" * 60)

    cfg = load_config()
    mcfg = load_model_config()

    # 1. Fetch data
    logger.info("Step 1: Fetching market data …")
    raw_data = fetch_all_symbols(cfg)

    # 2. Build macro DataFrame
    macro_df = build_macro_dataframe(raw_data)

    # 3. Find cointegrated pairs
    logger.info("Step 2: Cointegration analysis …")
    equity_symbols = cfg["symbols"]["equities"]
    equity_prices = pd.DataFrame({
        sym: raw_data[sym]["Close"]
        for sym in equity_symbols if sym in raw_data and not raw_data[sym].empty
    }).dropna()

    coint_analyser = CointegrationAnalyser()
    coint_analyser.fit(equity_prices)
    top_pairs = coint_analyser.get_top_pairs(n=5)
    logger.info(f"Top cointegrated pairs: {top_pairs}")

    # 4. Train all models per symbol
    logger.info("Step 3: Training models …")
    all_trained = {}
    for symbol in equity_symbols[:5]:  # Limit to first 5 for demo
        logger.info(f"\n── Training {symbol} ──")
        X, y = prepare_data(symbol, raw_data, macro_df, cfg, mcfg)
        if X.empty:
            continue
        trained = train_all_models(symbol, X, y, mcfg)
        all_trained[symbol] = trained

        # RL training (optional, computationally heavy)
        if len(X) > 300:
            prices_series = raw_data[symbol]["Close"].reindex(X.index).dropna()
            train_rl_agent(symbol, X.loc[prices_series.index], prices_series, mcfg)

    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info(f"Symbols trained: {list(all_trained.keys())}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
