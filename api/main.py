"""
api/main.py
───────────
FastAPI backend exposing model training and inference endpoints.

Endpoints
─────────
GET  /health                  → service health check
GET  /train?ticker=AAPL       → trigger model training
GET  /predict?ticker=AAPL     → next-day price prediction
GET  /history?ticker=AAPL     → historical OHLCV data (for charts)
GET  /metrics?ticker=AAPL     → last training metrics
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Project path ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
from utils.preprocessing import build_dataset, inverse_close, compute_trend
from training.model       import get_model

# ── Optional Redis caching ────────────────────────────────────────────────────
try:
    import redis
    _redis = redis.Redis(host="localhost", port=6379, db=0, decode_responses=True)
    _redis.ping()
    REDIS_AVAILABLE = True
except Exception:
    REDIS_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("api")

MODELS_DIR = ROOT / "models"
CACHE_TTL  = 300  # seconds

# ─────────────────────────────────────────────────────────────────────────────
# App initialisation
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Stock Price Trend Predictor",
    description="LSTM-powered stock forecasting API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Allow Streamlit dashboard (and any local client) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic response models
# ─────────────────────────────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status: str
    redis:  bool
    gpu:    bool


class PredictionResponse(BaseModel):
    ticker:           str
    last_close:       float
    predicted_price:  float
    predicted_change: float    # percentage change
    trend:            str      # "UP" | "DOWN"
    confidence:       float    # heuristic based on recent trend accuracy
    model_type:       str


class TrainResponse(BaseModel):
    ticker:         str
    rmse:           float
    mae:            float
    trend_accuracy: float
    epochs_trained: int
    model_path:     str


class HistoryResponse(BaseModel):
    ticker:  str
    dates:   list[str]
    open:    list[float]
    high:    list[float]
    low:     list[float]
    close:   list[float]
    volume:  list[float]


class MetricsResponse(BaseModel):
    ticker:         str
    model_type:     str
    rmse:           float
    mae:            float
    trend_accuracy: float
    epochs_trained: int
    best_val_loss:  float


# ─────────────────────────────────────────────────────────────────────────────
# Model loading helper
# ─────────────────────────────────────────────────────────────────────────────
def load_model_and_scaler(ticker: str):
    """
    Load the saved checkpoint and MinMaxScaler for a given ticker.
    Raises HTTPException(404) if no trained model exists.
    """
    # Support multiple model types; default to lstm
    for model_type in ("lstm", "transformer"):
        ckpt_path   = MODELS_DIR / f"{ticker}_{model_type}.pt"
        scaler_path = MODELS_DIR / f"{ticker}_scaler.pkl"
        if ckpt_path.exists() and scaler_path.exists():
            ckpt   = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model  = get_model(
                ckpt["model_type"],
                input_size=ckpt["input_size"],
                hidden_size=ckpt.get("hidden_size", 128),
                num_layers=ckpt.get("num_layers", 2),
                dropout=ckpt.get("dropout", 0.2),
            )
            model.load_state_dict(ckpt["model_state"])
            model.eval()
            scaler = joblib.load(scaler_path)
            return model, scaler, ckpt
    raise HTTPException(
        status_code=404,
        detail=f"No trained model found for '{ticker}'. Call /train?ticker={ticker} first.",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Cache helpers
# ─────────────────────────────────────────────────────────────────────────────
def _cache_get(key: str) -> Optional[dict]:
    if not REDIS_AVAILABLE:
        return None
    try:
        raw = _redis.get(key)
        return json.loads(raw) if raw else None
    except Exception:
        return None


def _cache_set(key: str, data: dict) -> None:
    if not REDIS_AVAILABLE:
        return
    try:
        _redis.setex(key, CACHE_TTL, json.dumps(data))
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    """Service health check — always fast, no ML work performed."""
    return HealthResponse(
        status="ok",
        redis=REDIS_AVAILABLE,
        gpu=torch.cuda.is_available(),
    )


@app.get("/train", response_model=TrainResponse, tags=["Training"])
def train_endpoint(
    background_tasks: BackgroundTasks,
    ticker:      str   = Query("AAPL", description="Stock ticker symbol"),
    model:       str   = Query("lstm", description="'lstm' or 'transformer'"),
    epochs:      int   = Query(50,     description="Max training epochs"),
    seq_len:     int   = Query(60,     description="LSTM look-back window"),
    hidden_size: int   = Query(128,    description="LSTM hidden dimension"),
    num_layers:  int   = Query(2,      description="Number of LSTM layers"),
    dropout:     float = Query(0.2,    description="Dropout probability"),
):
    """
    Train (or re-train) the model for a ticker.
    This is synchronous for simplicity; wrap in BackgroundTasks for production.
    """
    ticker = ticker.upper()
    logger.info("Training requested for %s", ticker)

    try:
        # Import here to avoid circular at module level
        from training.train_model import train as run_train
        metrics = run_train(
            ticker=ticker,
            model_type=model,
            epochs=epochs,
            seq_len=seq_len,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
    except Exception as exc:
        logger.exception("Training failed")
        raise HTTPException(status_code=500, detail=str(exc))

    # Invalidate any cached prediction for this ticker
    _cache_set(f"pred:{ticker}", {})

    return TrainResponse(
        ticker=metrics["ticker"],
        rmse=metrics["rmse"],
        mae=metrics["mae"],
        trend_accuracy=metrics["trend_accuracy"],
        epochs_trained=metrics["epochs_trained"],
        model_path=metrics["model_path"],
    )


@app.get("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(
    ticker:  str = Query("AAPL", description="Stock ticker symbol"),
    seq_len: int = Query(60,     description="Look-back window used during training"),
):
    """
    Predict the next trading day's closing price for a given ticker.

    Returns actual last close, predicted close, % change, and UP/DOWN trend.
    Results are cached in Redis for 5 minutes.
    """
    ticker = ticker.upper()
    cache_key = f"pred:{ticker}"

    # Check cache
    cached = _cache_get(cache_key)
    if cached:
        logger.info("Cache hit for %s", ticker)
        return PredictionResponse(**cached)

    model, scaler, ckpt = load_model_and_scaler(ticker)

    # Re-fetch recent data to build the input sequence
    try:
        ds = build_dataset(ticker, seq_len=seq_len)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Data fetch error: {exc}")

    # The last `seq_len` rows of the scaled array form the input
    feature_cols = ckpt.get("feature_cols", ds.feature_cols)
    scaled, _    = __import__("utils.preprocessing", fromlist=["scale_data"]).scale_data(
        ds.raw_df, feature_cols
    )
    last_seq = torch.tensor(
        scaled[-seq_len:].reshape(1, seq_len, -1), dtype=torch.float32
    )

    with torch.no_grad():
        pred_scaled = model(last_seq).numpy().ravel()[0]

    # Inverse-transform
    predicted_price = float(inverse_close(scaler, np.array([pred_scaled]))[0])
    last_close      = float(ds.raw_df["Close"].iloc[-1])
    change_pct      = (predicted_price - last_close) / last_close * 100

    trend = "UP" if predicted_price > last_close else "DOWN"

    # Heuristic confidence from last training metrics
    metrics_path = MODELS_DIR / f"{ticker}_metrics.json"
    confidence = 0.5
    if metrics_path.exists():
        saved = json.loads(metrics_path.read_text())
        confidence = round(float(saved.get("trend_accuracy", 0.5)), 4)

    result = dict(
        ticker=ticker,
        last_close=round(last_close, 2),
        predicted_price=round(predicted_price, 2),
        predicted_change=round(change_pct, 4),
        trend=trend,
        confidence=confidence,
        model_type=ckpt.get("model_type", "lstm"),
    )

    _cache_set(cache_key, result)
    return PredictionResponse(**result)


@app.get("/history", response_model=HistoryResponse, tags=["Data"])
def history(
    ticker: str = Query("AAPL", description="Stock ticker symbol"),
    period: str = Query("1y",   description="yfinance period string"),
):
    """
    Return raw OHLCV data for front-end charting.
    """
    ticker = ticker.upper()
    try:
        from utils.preprocessing import fetch_data, clean_data
        df = clean_data(fetch_data(ticker, period=period, cache=False))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    return HistoryResponse(
        ticker=ticker,
        dates=[str(d.date()) for d in df.index],
        open=df["Open"].round(2).tolist(),
        high=df["High"].round(2).tolist(),
        low=df["Low"].round(2).tolist(),
        close=df["Close"].round(2).tolist(),
        volume=df["Volume"].tolist(),
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["Training"])
def get_metrics(ticker: str = Query("AAPL")):
    """Return the evaluation metrics from the last training run."""
    ticker       = ticker.upper()
    metrics_path = MODELS_DIR / f"{ticker}_metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail=f"No metrics for '{ticker}'.")
    data = json.loads(metrics_path.read_text())
    return MetricsResponse(**data)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
