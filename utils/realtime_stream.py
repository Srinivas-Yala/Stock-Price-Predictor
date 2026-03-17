"""
utils/realtime_stream.py  (Bonus)
──────────────────────────────────
Real-time stock price streaming using yfinance's fast_info
and a background thread that periodically polls for new data
and runs model inference.

For production-grade streaming, replace the polling loop
with a WebSocket feed from a broker like Alpaca or Polygon.io.

Usage
─────
  from utils.realtime_stream import RealtimePredictor
  predictor = RealtimePredictor("AAPL", interval_secs=60)
  predictor.start()
  # ... your application runs ...
  predictor.stop()
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional

import numpy as np
import torch
import yfinance as yf

logger = logging.getLogger(__name__)


@dataclass
class PriceBar:
    """Single OHLCV bar."""
    timestamp:   datetime
    open:        float
    high:        float
    low:         float
    close:       float
    volume:      float


@dataclass
class StreamState:
    """Shared mutable state for the streaming thread."""
    bars:         deque        = field(default_factory=lambda: deque(maxlen=500))
    latest_pred:  Optional[float] = None
    latest_trend: Optional[str]   = None
    is_running:   bool            = False
    errors:       list            = field(default_factory=list)


class RealtimePredictor:
    """
    Polls yfinance every `interval_secs` seconds for the latest bar,
    keeps a rolling buffer, and runs the LSTM model on each new bar.

    Parameters
    ----------
    ticker         : stock symbol
    interval_secs  : polling frequency in seconds (minimum 60 for yfinance)
    model_path     : path to the saved .pt checkpoint (auto-detected from models/)
    scaler_path    : path to the saved scaler .pkl
    seq_len        : LSTM look-back window
    on_prediction  : optional callback(bar, predicted_price, trend)
    """

    def __init__(
        self,
        ticker:        str,
        interval_secs: int = 60,
        model_path:    Optional[str] = None,
        scaler_path:   Optional[str] = None,
        seq_len:       int = 60,
        on_prediction: Optional[Callable] = None,
    ) -> None:
        from pathlib import Path
        import joblib
        from training.model import get_model

        self.ticker        = ticker.upper()
        self.interval      = interval_secs
        self.seq_len       = seq_len
        self.on_prediction = on_prediction
        self.state         = StreamState()
        self._thread: Optional[threading.Thread] = None

        # Auto-detect model path
        root = Path(__file__).resolve().parents[1]
        if model_path is None:
            for mtype in ("lstm", "transformer"):
                p = root / "models" / f"{self.ticker}_{mtype}.pt"
                if p.exists():
                    model_path = str(p)
                    break
        if model_path is None:
            raise FileNotFoundError(
                f"No trained model found for {self.ticker}. "
                "Run train_model.py first."
            )
        if scaler_path is None:
            scaler_path = str(root / "models" / f"{self.ticker}_scaler.pkl")

        # Load model
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        self.model = get_model(
            ckpt["model_type"],
            input_size=ckpt["input_size"],
            hidden_size=ckpt.get("hidden_size", 128),
            num_layers=ckpt.get("num_layers", 2),
            dropout=ckpt.get("dropout", 0.2),
        )
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.feature_cols = ckpt.get("feature_cols", [])

        # Load scaler
        self.scaler = joblib.load(scaler_path)

        logger.info(
            "RealtimePredictor ready | ticker=%s | model=%s | interval=%ds",
            self.ticker, ckpt["model_type"], interval_secs,
        )

    # ── Public API ────────────────────────────────────────────────────────────
    def start(self) -> None:
        """Start the background polling thread."""
        if self.state.is_running:
            logger.warning("Already running.")
            return
        self.state.is_running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="StreamThread")
        self._thread.start()
        logger.info("Streaming started for %s", self.ticker)

    def stop(self) -> None:
        """Signal the background thread to stop."""
        self.state.is_running = False
        if self._thread:
            self._thread.join(timeout=10)
        logger.info("Streaming stopped.")

    @property
    def latest(self) -> dict:
        """Return the most recent prediction snapshot."""
        return {
            "ticker":          self.ticker,
            "latest_price":    self.state.bars[-1].close if self.state.bars else None,
            "predicted_price": self.state.latest_pred,
            "trend":           self.state.latest_trend,
            "bars_buffered":   len(self.state.bars),
        }

    # ── Internal ──────────────────────────────────────────────────────────────
    def _run(self) -> None:
        """Main polling loop."""
        # Seed the buffer with recent history
        self._seed_buffer()

        while self.state.is_running:
            try:
                bar = self._fetch_latest_bar()
                if bar and (
                    not self.state.bars or bar.timestamp > self.state.bars[-1].timestamp
                ):
                    self.state.bars.append(bar)
                    logger.info(
                        "[%s] New bar: close=%.2f  bars=%d",
                        self.ticker, bar.close, len(self.state.bars),
                    )
                    self._infer()
            except Exception as exc:
                logger.error("Stream error: %s", exc)
                self.state.errors.append(str(exc))

            time.sleep(self.interval)

    def _seed_buffer(self) -> None:
        """Pre-fill the bar buffer with historical data."""
        try:
            from utils.preprocessing import fetch_data, clean_data, add_technical_indicators
            df = add_technical_indicators(clean_data(fetch_data(self.ticker, period="1y")))
            for ts, row in df.iterrows():
                self.state.bars.append(
                    PriceBar(
                        timestamp=ts,
                        open=row["Open"], high=row["High"],
                        low=row["Low"],   close=row["Close"],
                        volume=row["Volume"],
                    )
                )
            logger.info("Buffer seeded with %d bars.", len(self.state.bars))
        except Exception as exc:
            logger.warning("Could not seed buffer: %s", exc)

    def _fetch_latest_bar(self) -> Optional[PriceBar]:
        """Fetch the most recent 1-minute bar from yfinance."""
        try:
            df = yf.download(self.ticker, period="1d", interval="1m", progress=False)
            if df.empty:
                return None
            last = df.iloc[-1]
            return PriceBar(
                timestamp=df.index[-1].to_pydatetime(),
                open=float(last["Open"]),
                high=float(last["High"]),
                low=float(last["Low"]),
                close=float(last["Close"]),
                volume=float(last["Volume"]),
            )
        except Exception:
            return None

    def _infer(self) -> None:
        """Run model inference on the latest buffer window."""
        if len(self.state.bars) < self.seq_len:
            return

        from utils.preprocessing import inverse_close
        import pandas as pd

        # Reconstruct a DataFrame from the bar buffer
        rows = list(self.state.bars)[-self.seq_len - 60:]   # extra for indicators
        df = pd.DataFrame([
            {
                "Open": b.open, "High": b.high,
                "Low":  b.low,  "Close": b.close,
                "Volume": b.volume,
            }
            for b in rows
        ])

        from utils.preprocessing import add_technical_indicators, scale_data, clean_data
        try:
            df = add_technical_indicators(df)
            if len(df) < self.seq_len:
                return
            scaled, _ = scale_data(df, self.feature_cols)
            window = scaled[-self.seq_len:]
            x = torch.tensor(window.reshape(1, self.seq_len, -1), dtype=torch.float32)

            with torch.no_grad():
                pred_scaled = self.model(x).numpy().ravel()[0]

            pred_price   = float(inverse_close(self.scaler, np.array([pred_scaled]))[0])
            last_close   = rows[-1].close
            trend        = "UP" if pred_price > last_close else "DOWN"

            self.state.latest_pred  = pred_price
            self.state.latest_trend = trend

            logger.info(
                "[%s] Prediction: last=%.2f  pred=%.2f  trend=%s",
                self.ticker, last_close, pred_price, trend,
            )

            if self.on_prediction:
                self.on_prediction(rows[-1], pred_price, trend)

        except Exception as exc:
            logger.error("Inference error: %s", exc)
