"""
utils/daily_refresh.py
──────────────────────
Handles daily data refresh logic.
- Downloads the latest 10 trading days of data for any symbol
- Appends new rows to existing CSV (no full re-download)
- Tracks last refresh date per symbol in a JSON registry
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

ROOT     = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REGISTRY = DATA_DIR / "refresh_registry.json"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ── Registry helpers ──────────────────────────────────────────────────────────
def _load_registry() -> dict:
    if REGISTRY.exists():
        try:
            return json.loads(REGISTRY.read_text())
        except Exception:
            return {}
    return {}


def _save_registry(reg: dict) -> None:
    REGISTRY.write_text(json.dumps(reg, indent=2))


def last_refresh_date(symbol: str) -> str | None:
    return _load_registry().get(symbol.upper())


def needs_refresh(symbol: str) -> bool:
    last = last_refresh_date(symbol)
    if last is None:
        return True
    return last < str(date.today())


# ── Core refresh ──────────────────────────────────────────────────────────────
def refresh_symbol(symbol: str, days: int = 10) -> pd.DataFrame:
    """
    Download the latest `days` trading days for `symbol` and
    merge with any existing cached data. Saves result to CSV.
    """
    symbol   = symbol.upper()
    csv_path = DATA_DIR / f"{symbol}_daily.csv"

    fetch_start = (datetime.today() - timedelta(days=days * 2)).strftime("%Y-%m-%d")
    fetch_end   = (datetime.today() + timedelta(days=1)).strftime("%Y-%m-%d")

    try:
        new_df = yf.download(
            symbol,
            start=fetch_start,
            end=fetch_end,
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:
        logger.error("yfinance download failed for %s: %s", symbol, exc)
        return load_symbol_data(symbol) or pd.DataFrame()

    if new_df.empty:
        logger.warning("No data returned for %s", symbol)
        return load_symbol_data(symbol) or pd.DataFrame()

    # Flatten MultiIndex columns (yfinance >= 0.2.40)
    if isinstance(new_df.columns, pd.MultiIndex):
        new_df.columns = new_df.columns.get_level_values(0)

    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in new_df.columns]
    new_df = new_df[cols].copy()
    new_df.index = pd.to_datetime(new_df.index)
    new_df = new_df[new_df["Close"] > 0].dropna()
    new_df = new_df.tail(days)

    # Merge with existing cache
    if csv_path.exists():
        try:
            old_df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
            merged = pd.concat([old_df, new_df])
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        except Exception:
            merged = new_df
    else:
        merged = new_df

    merged.to_csv(csv_path)
    logger.info("Refreshed %s -> %d rows saved", symbol, len(merged))

    reg = _load_registry()
    reg[symbol] = str(date.today())
    _save_registry(reg)

    return merged


def load_symbol_data(symbol: str) -> pd.DataFrame | None:
    """Load cached CSV; auto-refresh if stale or missing."""
    symbol   = symbol.upper()
    csv_path = DATA_DIR / f"{symbol}_daily.csv"

    if needs_refresh(symbol) or not csv_path.exists():
        return refresh_symbol(symbol)

    try:
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        return df if not df.empty else None
    except Exception as exc:
        logger.error("Failed to load %s: %s", symbol, exc)
        return None


def get_latest_price_info(symbol: str) -> dict:
    """Return quick price snapshot for the dashboard banner."""
    df = load_symbol_data(symbol)
    if df is None or df.empty:
        return {}

    recent = df.tail(10)
    last   = float(df["Close"].iloc[-1])
    prev   = float(df["Close"].iloc[-2]) if len(df) >= 2 else last
    chg    = (last - prev) / prev * 100 if prev else 0.0

    return {
        "last":       round(last, 4),
        "prev":       round(prev, 4),
        "change_pct": round(chg, 4),
        "high_10d":   round(float(recent["High"].max()), 4),
        "low_10d":    round(float(recent["Low"].min()), 4),
        "volume":     int(df["Volume"].iloc[-1]) if "Volume" in df.columns else 0,
        "refreshed":  last_refresh_date(symbol) or "never",
    }