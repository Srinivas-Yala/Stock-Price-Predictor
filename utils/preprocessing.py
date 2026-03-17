"""
utils/preprocessing.py
──────────────────────
Data pipeline: fetch → clean → scale → sequence generation.
All heavy lifting lives here so training and API code stay thin.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────
FEATURE_COLS = ["Open", "High", "Low", "Close", "Volume"]
TARGET_COL   = "Close"
DATA_DIR     = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ─── Data classes ─────────────────────────────────────────────────────────────
@dataclass
class StockDataset:
    """Container returned by build_dataset()."""
    X_train:       np.ndarray
    y_train:       np.ndarray
    X_test:        np.ndarray
    y_test:        np.ndarray
    scaler:        MinMaxScaler
    raw_df:        pd.DataFrame
    feature_cols:  list[str]         = field(default_factory=lambda: FEATURE_COLS)
    seq_len:       int               = 60
    ticker:        str               = ""


# ─── Step 1: Fetch ────────────────────────────────────────────────────────────
def fetch_data(
    ticker: str,
    period: str = "5y",
    interval: str = "1d",
    cache: bool = True,
) -> pd.DataFrame:
    """
    Download OHLCV data via yfinance.
    Results are cached to data/<ticker>.csv to avoid repeated API calls.

    Parameters
    ----------
    ticker   : e.g. "AAPL", "TSLA"
    period   : yfinance period string ("1y", "5y", "max", …)
    interval : bar interval ("1d", "1h", …)
    cache    : load from disk if file exists

    Returns
    -------
    DataFrame with DatetimeIndex and columns Open/High/Low/Close/Volume
    """
    cache_path = DATA_DIR / f"{ticker.upper()}_{period}.csv"

    if cache and cache_path.exists():
        logger.info("Loading cached data: %s", cache_path)
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        return df

    logger.info("Fetching %s from yfinance …", ticker)
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False)

    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'.")

    # Newer yfinance (0.2.40+) returns MultiIndex columns like ('Close', 'AAPL')
    # Flatten to single-level column names
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[FEATURE_COLS].copy()
    df.index = pd.to_datetime(df.index)
    df.to_csv(cache_path)
    logger.info("Saved %d rows → %s", len(df), cache_path)
    return df


# ─── Step 2: Clean ────────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values and remove anomalies.

    Strategy
    --------
    * Forward-fill then back-fill (handles weekends / holidays).
    * Drop any row that still has NaNs (e.g., if entire column is missing).
    * Drop zero-Close rows (data errors).
    """
    original_len = len(df)

    # 1. Sort chronologically
    df = df.sort_index()

    # 2. Fill NaNs
    df = df.ffill().bfill()

    # 3. Remove broken rows — use .loc with explicit boolean Series
    mask = (df["Close"].squeeze() > 0) & df.notna().all(axis=1)
    df = df.loc[mask]

    dropped = original_len - len(df)
    if dropped:
        logger.warning("Dropped %d problematic rows.", dropped)

    return df


# ─── Step 3: Feature engineering ─────────────────────────────────────────────
def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append RSI, MACD, Bollinger Bands, and moving averages.
    These additional features give the LSTM richer context.
    """
    close = df["Close"]

    # Simple moving averages
    df["SMA_10"] = close.rolling(10).mean()
    df["SMA_20"] = close.rolling(20).mean()
    df["SMA_50"] = close.rolling(50).mean()

    # Exponential moving average
    df["EMA_12"] = close.ewm(span=12, adjust=False).mean()
    df["EMA_26"] = close.ewm(span=26, adjust=False).mean()

    # MACD
    df["MACD"]        = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # RSI (14-period)
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    # Bollinger Bands
    df["BB_Mid"]   = close.rolling(20).mean()
    df["BB_Upper"] = df["BB_Mid"] + 2 * close.rolling(20).std()
    df["BB_Lower"] = df["BB_Mid"] - 2 * close.rolling(20).std()

    # Daily return
    df["Daily_Return"] = close.pct_change()

    # Volume moving average
    df["Volume_SMA"] = df["Volume"].rolling(10).mean()

    # Drop rows introduced by rolling windows
    df = df.dropna()
    return df


# ─── Step 4: Scale ────────────────────────────────────────────────────────────
def scale_data(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> Tuple[np.ndarray, MinMaxScaler]:
    """
    Fit a MinMaxScaler on ALL feature columns and return scaled array.

    Returns
    -------
    scaled : np.ndarray, shape (n_samples, n_features)
    scaler : fitted MinMaxScaler (needed to inverse-transform predictions)
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(df[feature_cols].values)
    return scaled, scaler


# ─── Step 5: Sequence generation ──────────────────────────────────────────────
def create_sequences(
    scaled: np.ndarray,
    seq_len: int,
    target_idx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Slide a window of size `seq_len` over the time-series.

    Parameters
    ----------
    scaled     : 2-D array (time, features)
    seq_len    : look-back window length (e.g. 60 trading days)
    target_idx : column index of the target (Close price)

    Returns
    -------
    X : shape (samples, seq_len, features)
    y : shape (samples,)  — next-step Close
    """
    X, y = [], []
    for i in range(seq_len, len(scaled)):
        X.append(scaled[i - seq_len : i])       # past `seq_len` steps
        y.append(scaled[i, target_idx])          # next-step target
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ─── Step 6: Train/test split ─────────────────────────────────────────────────
def train_test_split_time(
    X: np.ndarray,
    y: np.ndarray,
    test_ratio: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Chronological split — never shuffle time-series data!
    """
    split = int(len(X) * (1 - test_ratio))
    return X[:split], y[:split], X[split:], y[split:]


# ─── Master builder ───────────────────────────────────────────────────────────
def build_dataset(
    ticker:     str,
    period:     str  = "5y",
    seq_len:    int  = 60,
    test_ratio: float = 0.15,
    use_indicators: bool = True,
) -> StockDataset:
    """
    One-shot pipeline: fetch → clean → features → scale → sequences → split.

    Parameters
    ----------
    ticker         : stock symbol
    period         : history length ("2y", "5y", "max")
    seq_len        : LSTM look-back window
    test_ratio     : fraction reserved for evaluation
    use_indicators : whether to add technical indicator columns

    Returns
    -------
    StockDataset dataclass with all arrays and the fitted scaler
    """
    df = fetch_data(ticker, period=period)
    df = clean_data(df)

    if use_indicators:
        df = add_technical_indicators(df)

    # Decide which columns to feed the model
    available_features = [c for c in df.columns if c in df.columns]
    # Always put Close first so target_idx == 0 after scaler
    feature_cols = [TARGET_COL] + [c for c in available_features if c != TARGET_COL]

    scaled, scaler = scale_data(df, feature_cols)
    target_idx     = feature_cols.index(TARGET_COL)   # == 0 by design

    X, y = create_sequences(scaled, seq_len, target_idx)
    X_train, y_train, X_test, y_test = train_test_split_time(X, y, test_ratio)

    logger.info(
        "Dataset ready | ticker=%s | train=%d | test=%d | features=%d",
        ticker, len(X_train), len(X_test), len(feature_cols),
    )

    return StockDataset(
        X_train=X_train, y_train=y_train,
        X_test=X_test,   y_test=y_test,
        scaler=scaler,
        raw_df=df,
        feature_cols=feature_cols,
        seq_len=seq_len,
        ticker=ticker,
    )


# ─── Inverse transform helpers ────────────────────────────────────────────────
def inverse_close(scaler: MinMaxScaler, values: np.ndarray) -> np.ndarray:
    """
    Reverse MinMax scaling for the Close column only.
    The scaler was fit on all features; we reconstruct a dummy array
    with zeros in every column except Close (index 0) to invert correctly.
    """
    n_features = scaler.n_features_in_
    dummy      = np.zeros((len(values), n_features), dtype=np.float32)
    dummy[:, 0] = values.ravel()
    return scaler.inverse_transform(dummy)[:, 0]


def compute_trend(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """
    Compare actual vs predicted trend direction.

    Returns
    -------
    dict with:
      actual_trend    : list of 'UP' / 'DOWN'
      predicted_trend : list of 'UP' / 'DOWN'
      accuracy        : float  (0 – 1)
    """
    actual_diff    = np.diff(actual)
    predicted_diff = np.diff(predicted)

    actual_trend    = ["UP" if d > 0 else "DOWN" for d in actual_diff]
    predicted_trend = ["UP" if d > 0 else "DOWN" for d in predicted_diff]

    correct  = sum(a == p for a, p in zip(actual_trend, predicted_trend))
    accuracy = correct / len(actual_trend) if actual_trend else 0.0

    return {
        "actual_trend":    actual_trend,
        "predicted_trend": predicted_trend,
        "accuracy":        round(accuracy, 4),
    }
