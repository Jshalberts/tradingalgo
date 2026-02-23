"""
Data Fetching – downloads JSE equities, ZAR forex pairs, commodities
and macro indices via yfinance. Saves to data/raw/.
"""

import os
import yaml
import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from loguru import logger


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def fetch_ohlcv(symbol: str,
                start: str = "2010-01-01",
                end: Optional[str] = None,
                interval: str = "1d") -> pd.DataFrame:
    """Download OHLCV data for a single symbol via yfinance.

    Args:
        symbol: Ticker (e.g. 'NPN.JO', 'USDZAR=X').
        start: Start date YYYY-MM-DD.
        end: End date. Defaults to today.
        interval: Bar interval ('1d', '1h', etc.).

    Returns:
        pd.DataFrame with columns [Open, High, Low, Close, Volume].
    """
    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")

    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start, end=end, interval=interval, auto_adjust=True)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(how="all")
        logger.info(f"Downloaded {symbol}: {len(df)} rows "
                    f"({df.index[0].date()} – {df.index[-1].date()})")
        return df
    except Exception as e:
        logger.error(f"Failed to fetch {symbol}: {e}")
        return pd.DataFrame()


def fetch_all_symbols(config: dict, raw_path: str = "data/raw/") -> Dict[str, pd.DataFrame]:
    """Download all symbols defined in config.yaml.

    Args:
        config: Loaded config dict.
        raw_path: Directory to save raw CSVs.

    Returns:
        dict: {symbol: DataFrame}.
    """
    Path(raw_path).mkdir(parents=True, exist_ok=True)
    start = config["data"]["start_date"]
    interval = config["timeframes"]["primary"]

    all_symbols = (
        config["symbols"]["equities"]
        + config["symbols"]["forex"]
        + config["symbols"]["commodities"]
        + config["symbols"]["indices"]
    )

    data = {}
    for sym in all_symbols:
        df = fetch_ohlcv(sym, start=start, interval=interval)
        if not df.empty:
            safe_name = sym.replace("=", "_").replace("^", "").replace(".", "_")
            fpath = Path(raw_path) / f"{safe_name}.csv"
            df.to_csv(fpath)
            data[sym] = df

    # Save metadata
    meta = {
        "last_update": datetime.now().isoformat(),
        "symbols": list(data.keys()),
        "rows": {sym: len(df) for sym, df in data.items()},
    }
    import json
    meta_path = Path(raw_path).parent / "meta" / "fetch_meta.json"
    meta_path.parent.mkdir(exist_ok=True)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"Fetched {len(data)} symbols. Meta saved to {meta_path}")
    return data


def load_raw_data(symbol: str, raw_path: str = "data/raw/") -> pd.DataFrame:
    """Load a previously saved raw CSV for a symbol."""
    safe_name = symbol.replace("=", "_").replace("^", "").replace(".", "_")
    fpath = Path(raw_path) / f"{safe_name}.csv"
    if not fpath.exists():
        logger.error(f"No raw data file for {symbol} at {fpath}")
        return pd.DataFrame()
    df = pd.read_csv(fpath, index_col=0, parse_dates=True)
    return df


def preprocess(df: pd.DataFrame,
               timezone: str = "Africa/Johannesburg",
               fill_method: str = "ffill") -> pd.DataFrame:
    """Clean and align OHLCV data for South African market hours.

    - Aligns to JSE timezone.
    - Forward-fills missing trading days.
    - Drops duplicates and sorts by date.
    - Handles outliers (clip returns beyond 5σ).

    Args:
        df: Raw OHLCV DataFrame.
        timezone: Target timezone.
        fill_method: Missing value fill strategy.

    Returns:
        pd.DataFrame: Cleaned OHLCV DataFrame.
    """
    if df.empty:
        return df

    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()

    # Forward fill missing dates (market holidays, etc.)
    full_range = pd.date_range(df.index.min(), df.index.max(), freq="B")
    df = df.reindex(full_range)
    df = df.fillna(method="ffill").fillna(method="bfill")

    # Clip extreme returns (>5σ log-return)
    log_rets = np.log(df["Close"] / df["Close"].shift(1)).dropna()
    sigma = log_rets.std()
    mu = log_rets.mean()
    upper = mu + 5 * sigma
    lower = mu - 5 * sigma
    extreme_up = df["Close"] > df["Close"].shift(1) * np.exp(upper)
    extreme_dn = df["Close"] < df["Close"].shift(1) * np.exp(lower)
    if extreme_up.any() or extreme_dn.any():
        df.loc[extreme_up | extreme_dn, "Close"] = np.nan
        df["Close"] = df["Close"].fillna(method="ffill")
        logger.debug(f"Clipped {(extreme_up | extreme_dn).sum()} outliers.")

    # Ensure Volume has no negatives
    df["Volume"] = df["Volume"].clip(lower=0).fillna(0)

    return df


def build_macro_dataframe(data: Dict[str, pd.DataFrame],
                           macro_symbols: Optional[List[str]] = None) -> pd.DataFrame:
    """Construct a macro feature DataFrame from cross-asset data.

    Args:
        data: {symbol: DataFrame} dictionary of fetched data.
        macro_symbols: Optional list of macro symbols to include.
            Defaults to: USD/ZAR, Gold, Platinum, Brent, S&P 500, VIX.

    Returns:
        pd.DataFrame: Macro close prices indexed by date.
    """
    if macro_symbols is None:
        macro_symbols = ["USDZAR=X", "GC=F", "PL=F", "BZ=F", "^GSPC", "^VIX"]

    macro_dfs = []
    for sym in macro_symbols:
        if sym in data and not data[sym].empty:
            s = data[sym]["Close"].rename(sym)
            macro_dfs.append(s)

    if not macro_dfs:
        logger.warning("No macro symbols available.")
        return pd.DataFrame()

    macro = pd.concat(macro_dfs, axis=1).fillna(method="ffill").fillna(method="bfill")
    return macro


if __name__ == "__main__":
    cfg = load_config()
    all_data = fetch_all_symbols(cfg)
    print(f"Fetched {len(all_data)} symbols.")
