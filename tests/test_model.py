"""
tests/test_model.py
────────────────────
Unit tests for LSTM and Transformer models.
"""

import sys
from pathlib import Path
import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.model import LSTMStockPredictor, TransformerStockPredictor, get_model

BATCH    = 8
SEQ_LEN  = 60
N_FEAT   = 15


def _dummy_input():
    return torch.randn(BATCH, SEQ_LEN, N_FEAT)


class TestLSTM:
    def test_output_shape(self):
        model = LSTMStockPredictor(input_size=N_FEAT)
        out   = model(_dummy_input())
        assert out.shape == (BATCH, 1)

    def test_gradient_flows(self):
        model = LSTMStockPredictor(input_size=N_FEAT)
        x     = _dummy_input()
        loss  = model(x).sum()
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No grad for {name}"

    def test_deterministic_eval(self):
        model = LSTMStockPredictor(input_size=N_FEAT, dropout=0.5)
        model.eval()
        x = _dummy_input()
        with torch.no_grad():
            o1, o2 = model(x), model(x)
        assert torch.allclose(o1, o2)


class TestTransformer:
    def test_output_shape(self):
        model = TransformerStockPredictor(input_size=N_FEAT, d_model=64, nhead=4)
        out   = model(_dummy_input())
        assert out.shape == (BATCH, 1)

    def test_gradient_flows(self):
        model = TransformerStockPredictor(input_size=N_FEAT, d_model=64, nhead=4)
        loss  = model(_dummy_input()).sum()
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No grad for {name}"


class TestFactory:
    def test_lstm_factory(self):
        m = get_model("lstm", input_size=N_FEAT)
        assert isinstance(m, LSTMStockPredictor)

    def test_transformer_factory(self):
        m = get_model("transformer", input_size=N_FEAT, d_model=64, nhead=4)
        assert isinstance(m, TransformerStockPredictor)

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            get_model("unknown", input_size=N_FEAT)
