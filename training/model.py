"""
training/model.py
─────────────────
LSTM model + optional Transformer model for time-series forecasting.
Both follow the same interface so training/inference code is model-agnostic.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# 1. LSTM Model (primary)
# ─────────────────────────────────────────────────────────────────────────────
class LSTMStockPredictor(nn.Module):
    """
    Two-layer stacked LSTM with dropout regularisation.

    Architecture
    ────────────
    Input   : (batch, seq_len, n_features)
    LSTM ×2 : hidden_size units each, dropout between layers
    FC      : hidden_size → 1  (predicts next normalised Close price)

    Parameters
    ----------
    input_size  : number of input features (OHLCV + indicators)
    hidden_size : LSTM hidden state dimension (default 128)
    num_layers  : number of stacked LSTM layers (default 2)
    dropout     : dropout probability applied between LSTM layers
    """

    def __init__(
        self,
        input_size:  int,
        hidden_size: int  = 128,
        num_layers:  int  = 2,
        dropout:     float = 0.2,
    ) -> None:
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        # ── Stacked LSTM ──────────────────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,          # (batch, seq, features)
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # ── Regularisation ────────────────────────────────────────────────────
        self.dropout = nn.Dropout(dropout)

        # ── Output head ───────────────────────────────────────────────────────
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (batch, seq_len, input_size)
        returns : (batch, 1)  — predicted next Close (normalised)
        """
        batch_size = x.size(0)
        device     = x.device

        # Initialise hidden state & cell state with zeros
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)

        out, _ = self.lstm(x, (h0, c0))   # out: (batch, seq_len, hidden_size)
        out     = self.dropout(out[:, -1]) # take the last time-step output
        return self.fc(out)                # (batch, 1)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Transformer Model (bonus)
# ─────────────────────────────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequence data."""

    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe     = torch.zeros(max_len, d_model)
        pos    = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div    = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10_000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerStockPredictor(nn.Module):
    """
    Transformer encoder for time-series forecasting (bonus model).

    Architecture
    ────────────
    Input projection → Positional Encoding → N×TransformerEncoderLayer → FC

    Parameters
    ----------
    input_size   : number of input features
    d_model      : transformer embedding dimension (must be divisible by nhead)
    nhead        : number of attention heads
    num_layers   : number of encoder layers
    dim_ff       : feed-forward intermediate dimension
    dropout      : dropout probability
    """

    def __init__(
        self,
        input_size: int,
        d_model:    int   = 128,
        nhead:      int   = 8,
        num_layers: int   = 3,
        dim_ff:     int   = 256,
        dropout:    float = 0.1,
    ) -> None:
        super().__init__()

        # Project raw features to transformer dimension
        self.input_proj = nn.Linear(input_size, d_model)

        self.pos_enc    = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer   = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)

        self.fc = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)           # (batch, seq, d_model)
        x = self.pos_enc(x)
        x = self.transformer_encoder(x)  # (batch, seq, d_model)
        x = x[:, -1]                     # last position as summary
        return self.fc(x)                # (batch, 1)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Factory
# ─────────────────────────────────────────────────────────────────────────────
def get_model(
    model_type:  str,
    input_size:  int,
    **kwargs,
) -> nn.Module:
    """
    Factory function — keeps API and training code free of model-specific imports.

    Parameters
    ----------
    model_type : "lstm" | "transformer"
    input_size : number of input features
    **kwargs   : forwarded to the model constructor
    """
    registry = {
        "lstm":        LSTMStockPredictor,
        "transformer": TransformerStockPredictor,
    }
    if model_type not in registry:
        raise ValueError(f"Unknown model_type '{model_type}'. Choose from {list(registry)}")

    return registry[model_type](input_size=input_size, **kwargs)
