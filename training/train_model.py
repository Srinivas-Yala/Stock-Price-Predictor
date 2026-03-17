"""
training/train_model.py
───────────────────────
Full training pipeline: data → model → train → evaluate → save.

Usage
─────
  python -m training.train_model --ticker AAPL --epochs 50
  python -m training.train_model --ticker TSLA --model transformer --tune
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")  # headless backend for servers
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── Project imports ────────────────────────────────────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.preprocessing import build_dataset, inverse_close, compute_trend
from training.model       import get_model

# ── Optional Optuna import (bonus) ────────────────────────────────────────
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("train")

# ── Directories ───────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
PLOTS_DIR  = ROOT / "data" / "plots"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: pick device
# ─────────────────────────────────────────────────────────────────────────────
def get_device() -> torch.device:
    """Auto-detect CUDA / MPS / CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info("Using device: %s", device)
    return device


# ─────────────────────────────────────────────────────────────────────────────
# Core training function
# ─────────────────────────────────────────────────────────────────────────────
def train(
    ticker:      str,
    model_type:  str   = "lstm",
    epochs:      int   = 50,
    batch_size:  int   = 32,
    lr:          float = 1e-3,
    hidden_size: int   = 128,
    num_layers:  int   = 2,
    dropout:     float = 0.2,
    seq_len:     int   = 60,
    patience:    int   = 10,
) -> dict:
    """
    Train the stock prediction model end-to-end.

    Returns
    -------
    metrics dict with rmse, mae, trend_accuracy, model_path
    """
    device = get_device()

    # ── 1. Data ────────────────────────────────────────────────────────────
    logger.info("Building dataset for %s …", ticker)
    ds = build_dataset(ticker, seq_len=seq_len)

    X_train = torch.tensor(ds.X_train, dtype=torch.float32)
    y_train = torch.tensor(ds.y_train, dtype=torch.float32).unsqueeze(1)
    X_test  = torch.tensor(ds.X_test,  dtype=torch.float32)
    y_test  = torch.tensor(ds.y_test,  dtype=torch.float32).unsqueeze(1)

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"),
    )

    input_size = X_train.shape[2]

    # ── 2. Model ───────────────────────────────────────────────────────────
    model = get_model(
        model_type,
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    logger.info("Model: %s | params: %s", model_type,
                f"{sum(p.numel() for p in model.parameters()):,}")

    # ── 3. Optimizer / Loss ────────────────────────────────────────────────
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )

    # ── 4. Training loop ──────────────────────────────────────────────────
    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    no_improve    = 0
    best_state    = None

    model_path = MODELS_DIR / f"{ticker}_{model_type}.pt"

    logger.info("Training for up to %d epochs …", epochs)
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        # ── Train ──────────────────────────────────────────────────────────
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item() * len(xb)

        epoch_loss /= len(X_train)
        train_losses.append(epoch_loss)

        # ── Validate ───────────────────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            val_pred = model(X_test.to(device))
            val_loss = criterion(val_pred, y_test.to(device)).item()
        val_losses.append(val_loss)

        scheduler.step(val_loss)

        # ── Early stopping ─────────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve    = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("Early stopping at epoch %d", epoch)
                break

        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                "Epoch %3d/%d | train_loss=%.6f | val_loss=%.6f | lr=%.2e",
                epoch, epochs, epoch_loss, val_loss,
                optimizer.param_groups[0]["lr"],
            )

    elapsed = time.time() - t0
    logger.info("Training complete in %.1fs", elapsed)

    # ── 5. Restore best weights & save checkpoint ─────────────────────────
    model.load_state_dict(best_state)
    torch.save(
        {
            "model_state":  model.state_dict(),
            "model_type":   model_type,
            "input_size":   input_size,
            "hidden_size":  hidden_size,
            "num_layers":   num_layers,
            "dropout":      dropout,
            "seq_len":      seq_len,
            "feature_cols": ds.feature_cols,
            "ticker":       ticker,
        },
        model_path,
    )
    logger.info("Model saved → %s", model_path)

    # Save scaler separately (for API inference)
    import joblib
    scaler_path = MODELS_DIR / f"{ticker}_scaler.pkl"
    joblib.dump(ds.scaler, scaler_path)

    # ── 6. Evaluate ───────────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        preds_scaled = model(X_test.to(device)).cpu().numpy().ravel()
        actual_scaled = ds.y_test.ravel()

    preds_price  = inverse_close(ds.scaler, preds_scaled)
    actual_price = inverse_close(ds.scaler, actual_scaled)

    rmse = float(np.sqrt(np.mean((actual_price - preds_price) ** 2)))
    mae  = float(np.mean(np.abs(actual_price - preds_price)))
    trend = compute_trend(actual_price, preds_price)

    logger.info(
        "Evaluation | RMSE=%.4f | MAE=%.4f | Trend Acc=%.2f%%",
        rmse, mae, trend["accuracy"] * 100,
    )

    # ── 7. Plots ──────────────────────────────────────────────────────────
    _plot_predictions(ticker, actual_price, preds_price)
    _plot_loss_curve(ticker, train_losses, val_losses)
    _plot_trend(ticker, actual_price, preds_price, trend)

    metrics = {
        "ticker":          ticker,
        "model_type":      model_type,
        "rmse":            round(rmse, 4),
        "mae":             round(mae, 4),
        "trend_accuracy":  round(trend["accuracy"], 4),
        "epochs_trained":  len(train_losses),
        "best_val_loss":   round(best_val_loss, 6),
        "model_path":      str(model_path),
    }

    # Persist metrics JSON
    metrics_path = MODELS_DIR / f"{ticker}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    logger.info("Metrics → %s", metrics_path)

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation helpers
# ─────────────────────────────────────────────────────────────────────────────
def _plot_predictions(ticker: str, actual: np.ndarray, predicted: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(actual,    label="Actual",    linewidth=1.5, color="#2196F3")
    ax.plot(predicted, label="Predicted", linewidth=1.5, color="#FF5722", linestyle="--")
    ax.set_title(f"{ticker} — Actual vs Predicted Close Price")
    ax.set_xlabel("Trading Days (test set)")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{ticker}_predictions.png", dpi=150)
    plt.close()


def _plot_loss_curve(ticker: str, train_losses: list, val_losses: list) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(train_losses, label="Train Loss", color="#4CAF50")
    ax.plot(val_losses,   label="Val Loss",   color="#F44336")
    ax.set_title(f"{ticker} — Training Loss Curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_yscale("log")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{ticker}_loss_curve.png", dpi=150)
    plt.close()


def _plot_trend(
    ticker:    str,
    actual:    np.ndarray,
    predicted: np.ndarray,
    trend:     dict,
) -> None:
    colours_a = ["#4CAF50" if t == "UP" else "#F44336" for t in trend["actual_trend"]]
    colours_p = ["#4CAF50" if t == "UP" else "#F44336" for t in trend["predicted_trend"]]
    x = np.arange(len(trend["actual_trend"]))

    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    axes[0].bar(x, np.diff(actual),    color=colours_a)
    axes[0].set_title(f"{ticker} — Actual Daily Change")
    axes[1].bar(x, np.diff(predicted), color=colours_p)
    axes[1].set_title(
        f"{ticker} — Predicted Daily Change  (Trend Accuracy={trend['accuracy']:.1%})"
    )
    for ax in axes:
        ax.axhline(0, color="black", linewidth=0.8)
        ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{ticker}_trend.png", dpi=150)
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Optuna hyperparameter tuning (bonus)
# ─────────────────────────────────────────────────────────────────────────────
def tune_hyperparameters(ticker: str, n_trials: int = 20) -> dict:
    """
    Use Optuna to search for the best LSTM hyperparameters.
    Returns the best params dict.
    """
    if not OPTUNA_AVAILABLE:
        raise RuntimeError("Install optuna: pip install optuna")

    def objective(trial: optuna.Trial) -> float:
        params = {
            "hidden_size": trial.suggest_categorical("hidden_size", [64, 128, 256]),
            "num_layers":  trial.suggest_int("num_layers", 1, 3),
            "dropout":     trial.suggest_float("dropout", 0.1, 0.5),
            "lr":          trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            "batch_size":  trial.suggest_categorical("batch_size", [16, 32, 64]),
        }
        metrics = train(ticker=ticker, epochs=20, patience=5, **params)
        return metrics["best_val_loss"]

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    logger.info("Best hyperparameters: %s", best)
    return best


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train stock price LSTM")
    p.add_argument("--ticker",      default="AAPL",  help="Stock symbol")
    p.add_argument("--model",       default="lstm",  choices=["lstm", "transformer"])
    p.add_argument("--epochs",      default=50,  type=int)
    p.add_argument("--batch-size",  default=32,  type=int)
    p.add_argument("--lr",          default=1e-3, type=float)
    p.add_argument("--hidden-size", default=128, type=int)
    p.add_argument("--seq-len",     default=60,  type=int)
    p.add_argument("--patience",    default=10,  type=int)
    p.add_argument("--tune",        action="store_true", help="Run Optuna tuning first")
    p.add_argument("--n-trials",    default=20,  type=int)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.tune:
        best = tune_hyperparameters(args.ticker, args.n_trials)
        metrics = train(ticker=args.ticker, model_type=args.model, **best)
    else:
        metrics = train(
            ticker=args.ticker,
            model_type=args.model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            hidden_size=args.hidden_size,
            seq_len=args.seq_len,
            patience=args.patience,
        )

    print("\n── Final Metrics ────────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k:<20} {v}")
