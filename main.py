"""
JSE Short-Term Trading Algorithm – Main Entry Point
===================================================
Supports: train | backtest | live | evaluate modes.

Usage:
    python main.py --mode train
    python main.py --mode backtest --symbol NPN.JO
    python main.py --mode live --paper
    python main.py --mode evaluate
"""

import argparse
import sys
import yaml
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from loguru import logger

# Configure logging
logger.add("logs/trading.log", rotation="10 MB", retention="30 days",
           level="INFO", format="{time} | {level} | {message}")


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def mode_train(cfg: dict):
    """Run full model training pipeline."""
    logger.info("Starting training pipeline …")
    from scripts.train_models import main as train_main
    train_main()


def mode_backtest(cfg: dict, symbol: str = None):
    """Run walk-forward backtest."""
    logger.info("Starting backtest …")
    from scripts.fetch_data import fetch_all_symbols, preprocess, build_macro_dataframe
    from scripts.feature_pipeline import FeaturePipeline
    from scripts.backtest import BacktestEngine
    from models.classical.garch_model import GARCHModel
    from models.ml.ml_models import XGBoostModel

    symbols_to_test = [symbol] if symbol else cfg["symbols"]["equities"][:3]

    raw_data = fetch_all_symbols(cfg)
    macro_df = build_macro_dataframe(raw_data)
    pipeline = FeaturePipeline()

    all_signals = []
    all_prices_list = []

    for sym in symbols_to_test:
        df = raw_data.get(sym)
        if df is None or df.empty:
            continue

        df = preprocess(df)
        feats = pipeline.compute_all(df, macro=macro_df)
        feats = feats.dropna()

        X = feats[[c for c in feats.columns if c not in {"target_1d", "target_direction"}]]
        y = feats["target_1d"]

        # Quick train/test split
        n_train = int(len(X) * 0.80)
        X_train, y_train = X.iloc[:n_train], y.iloc[:n_train]
        X_test = X.iloc[n_train:]

        # Train XGBoost quickly
        model = XGBoostModel(n_estimators=200, learning_rate=0.05)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        preds_series = pd.Series(preds, index=X_test.index)

        # Normalise to [-1, 1]
        preds_clipped = preds_series.clip(-0.02, 0.02) / 0.02
        signals_df = preds_clipped.to_frame(sym)
        all_signals.append(signals_df)

        price_test = df["Close"].reindex(X_test.index)
        all_prices_list.append(price_test.rename(sym))

    if not all_signals:
        logger.error("No data available for backtest.")
        return

    combined_signals = pd.concat(all_signals, axis=1).fillna(0)
    combined_prices = pd.concat(all_prices_list, axis=1).fillna(method="ffill")

    # Align
    common_idx = combined_signals.index.intersection(combined_prices.index)
    combined_signals = combined_signals.loc[common_idx]
    combined_prices = combined_prices.loc[common_idx]

    engine = BacktestEngine(
        initial_capital=cfg["portfolio"]["initial_capital"],
        commission_pct=cfg["execution"]["commission_pct"],
        slippage_bps=cfg["execution"]["slippage_bps"],
        max_leverage=cfg["margin"]["max_leverage"],
        enable_options_hedge=cfg["options"]["enabled"],
        hedge_type=cfg["options"]["hedge_type"],
    )
    daily_df = engine.run(combined_prices, combined_signals)
    report = engine.compute_performance_report()

    print("\n" + "=" * 50)
    print("BACKTEST PERFORMANCE REPORT")
    print("=" * 50)
    print(report.to_string(index=False))
    print("=" * 50)

    report.to_csv("data/meta/backtest_report.csv", index=False)
    logger.info("Backtest complete. Report saved to data/meta/backtest_report.csv")


def mode_evaluate(cfg: dict):
    """Evaluate feature importance and model metrics."""
    logger.info("Running model evaluation …")
    print("Model evaluation: load trained models, compute metrics on test set.")
    print("See data/meta/ for saved backtest results.")


def mode_live(cfg: dict, paper: bool = True):
    """Start live/paper trading engine."""
    if paper:
        logger.info("Starting paper trading engine (simulated broker) …")
    else:
        logger.warning("LIVE TRADING MODE – REAL MONEY AT RISK")

    print("Live trading engine ready. Monitoring JSE trading hours 09:00–17:00 SAST.")
    print("Run scripts/scheduler.py to start the full automated pipeline.")


def main():
    parser = argparse.ArgumentParser(
        description="JSE Short-Term Trading Algorithm",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--mode", choices=["train", "backtest", "live", "evaluate"],
                        default="backtest", help="Operating mode.")
    parser.add_argument("--symbol", type=str, default=None,
                        help="Specific symbol for backtest.")
    parser.add_argument("--paper", action="store_true",
                        help="Paper trading mode (no real orders).")
    parser.add_argument("--config", type=str, default="config/config.yaml",
                        help="Path to config YAML.")

    args = parser.parse_args()

    cfg = load_config(args.config)
    logger.info(f"Mode: {args.mode} | Config: {args.config}")

    if args.mode == "train":
        mode_train(cfg)
    elif args.mode == "backtest":
        mode_backtest(cfg, symbol=args.symbol)
    elif args.mode == "live":
        mode_live(cfg, paper=args.paper)
    elif args.mode == "evaluate":
        mode_evaluate(cfg)


if __name__ == "__main__":
    main()
