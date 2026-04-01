# ============================================================
# TASK 2: FEATURE ENGINEERING
# Adds technical indicators to raw stock price data.
# These extra columns help the ML model learn patterns.
# ============================================================

import pandas as pd
import numpy as np


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds common technical indicators to a stock DataFrame.

    Indicators added:
      - SMA 5, 10, 20, 50   → Simple Moving Averages
      - EMA 12, 26           → Exponential Moving Averages
      - MACD + Signal        → Momentum indicator
      - RSI (14)             → Overbought/oversold signal
      - Bollinger Bands      → Volatility bands
      - Daily return         → % change per day
      - Volatility (20d)     → Rolling standard deviation
      - Volume ratio         → Volume vs its own average
      - OBV                  → On-Balance Volume
      - Lag features (1–5d)  → Yesterday's price, etc.

    Args:
        df: DataFrame with at least a "close" or "adj_close" column

    Returns:
        df with all indicator columns added
    """
    df = df.copy()
    price = df["adj_close"] if "adj_close" in df.columns else df["close"]

    # ── Moving Averages ────────────────────────────────────────
    for window in [5, 10, 20, 50]:
        df[f"sma_{window}"] = price.rolling(window, min_periods=1).mean()

    df["ema_12"] = price.ewm(span=12, adjust=False).mean()
    df["ema_26"] = price.ewm(span=26, adjust=False).mean()

    # ── MACD (Moving Average Convergence/Divergence) ───────────
    df["macd"]         = df["ema_12"] - df["ema_26"]
    df["macd_signal"]  = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]    = df["macd"] - df["macd_signal"]

    # ── RSI (Relative Strength Index, 14-day) ──────────────────
    delta = price.diff()
    gain  = delta.clip(lower=0).rolling(14, min_periods=1).mean()
    loss  = (-delta.clip(upper=0)).rolling(14, min_periods=1).mean()
    rs    = gain / loss.replace(0, np.nan)
    df["rsi"] = (100 - 100 / (1 + rs)).fillna(50)

    # ── Bollinger Bands (20-day, ±2 std dev) ──────────────────
    bb_mid        = price.rolling(20, min_periods=1).mean()
    bb_std        = price.rolling(20, min_periods=1).std().fillna(0)
    df["bb_upper"]    = bb_mid + 2 * bb_std
    df["bb_lower"]    = bb_mid - 2 * bb_std
    df["bb_position"] = ((price - df["bb_lower"]) /
                         (df["bb_upper"] - df["bb_lower"]).replace(0, np.nan)).fillna(0.5)

    # ── Returns & Volatility ───────────────────────────────────
    df["daily_return"]  = price.pct_change()
    df["volatility_20"] = df["daily_return"].rolling(20, min_periods=1).std()
    df["momentum_10"]   = price / price.shift(10).replace(0, np.nan) - 1

    # ── Volume Features ────────────────────────────────────────
    if "volume" in df.columns:
        vol_sma = df["volume"].rolling(10, min_periods=1).mean()
        df["volume_sma_10"] = vol_sma
        df["volume_ratio"]  = (df["volume"] / vol_sma.replace(0, np.nan)).fillna(1)

        # OBV: cumulative volume directional indicator
        direction   = np.sign(price.diff().fillna(0))
        df["obv"]   = (df["volume"] * direction).cumsum()

    # ── Support & Resistance ───────────────────────────────────
    df["support_20"]    = price.rolling(20, min_periods=1).min()
    df["resistance_20"] = price.rolling(20, min_periods=1).max()

    # ── Lag Features (past N days' prices) ────────────────────
    for lag in [1, 2, 3, 5]:
        df[f"lag_{lag}"] = price.shift(lag)

    # ── High-Low Range ─────────────────────────────────────────
    if "high" in df.columns and "low" in df.columns:
        df["price_range"] = df["high"] - df["low"]

    return df


def build_supervised_dataset(df: pd.DataFrame, target_col: str = "adj_close",
                              prediction_days: int = 1):
    """
    Converts the indicator-enriched DataFrame into
    X (features) and y (target = future price).

    prediction_days=1 means: predict tomorrow's closing price.

    Returns:
        X : pd.DataFrame of feature columns
        y : pd.Series of future prices
    """
    df = df.copy()
    df["target"] = df[target_col].shift(-prediction_days)  # shift up = future value
    df = df.dropna(subset=["target"])                       # drop last N rows (no future)

    # Feature columns = everything except the target and date
    drop_cols = ["target", "date", target_col]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols].copy()
    y = df["target"].copy()

    # Drop any rows where features are NaN
    valid = ~X.isna().any(axis=1)
    return X[valid], y[valid]


def time_split(df: pd.DataFrame, test_fraction: float = 0.2):
    """
    Splits data chronologically (no shuffling — important for time series).
    Returns: train_df, test_df
    """
    split = int(len(df) * (1 - test_fraction))
    return df.iloc[:split].reset_index(drop=True), df.iloc[split:].reset_index(drop=True)
