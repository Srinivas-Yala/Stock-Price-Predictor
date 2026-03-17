"""
tests/test_preprocessing.py
────────────────────────────
Unit tests for the data pipeline.
Run: pytest tests/ -v
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.preprocessing import (
    clean_data,
    create_sequences,
    train_test_split_time,
    inverse_close,
    compute_trend,
    add_technical_indicators,
)
from sklearn.preprocessing import MinMaxScaler


# ── Fixtures ─────────────────────────────────────────────────────────────────
def _make_df(n: int = 300) -> pd.DataFrame:
    """Create a synthetic OHLCV DataFrame."""
    np.random.seed(42)
    close  = 150 + np.cumsum(np.random.randn(n) * 0.5)
    open_  = close * (1 + np.random.randn(n) * 0.002)
    high   = np.maximum(close, open_) * (1 + np.abs(np.random.randn(n) * 0.003))
    low    = np.minimum(close, open_) * (1 - np.abs(np.random.randn(n) * 0.003))
    volume = np.random.randint(1_000_000, 10_000_000, n).astype(float)
    idx    = pd.bdate_range("2022-01-01", periods=n)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )


# ── Tests ─────────────────────────────────────────────────────────────────────
class TestCleanData:
    def test_removes_zero_close(self):
        df = _make_df(50)
        df.loc[df.index[5], "Close"] = 0
        cleaned = clean_data(df)
        assert (cleaned["Close"] > 0).all()

    def test_fills_nans(self):
        df = _make_df(50)
        df.loc[df.index[10], "Close"] = np.nan
        cleaned = clean_data(df)
        assert cleaned.isna().sum().sum() == 0


class TestTechnicalIndicators:
    def test_columns_added(self):
        df = _make_df(200)
        df = add_technical_indicators(df)
        for col in ["SMA_10", "RSI", "MACD", "BB_Upper", "BB_Lower"]:
            assert col in df.columns, f"Missing column: {col}"

    def test_no_nans_after_adding(self):
        df = _make_df(200)
        df = add_technical_indicators(df)
        assert df.isna().sum().sum() == 0


class TestSequences:
    def test_shape(self):
        arr = np.random.rand(200, 5).astype(np.float32)
        X, y = create_sequences(arr, seq_len=60, target_idx=0)
        assert X.shape == (140, 60, 5)
        assert y.shape == (140,)

    def test_target_is_next_step(self):
        arr = np.arange(100).reshape(100, 1).astype(np.float32)
        X, y = create_sequences(arr, seq_len=10, target_idx=0)
        # y[0] should be arr[10, 0] = 10
        np.testing.assert_almost_equal(y[0], 10.0)


class TestSplit:
    def test_no_overlap(self):
        n = 100
        X = np.arange(n).reshape(n, 1, 1).astype(np.float32)
        y = np.arange(n).astype(np.float32)
        X_tr, y_tr, X_te, y_te = train_test_split_time(X, y, test_ratio=0.2)
        assert len(X_tr) + len(X_te) == n
        assert X_tr[-1, 0, 0] < X_te[0, 0, 0]  # chronological

    def test_ratio(self):
        n = 1000
        X, y = np.zeros((n, 1, 1)), np.zeros(n)
        _, _, X_te, _ = train_test_split_time(X, y, test_ratio=0.15)
        assert abs(len(X_te) - 150) <= 2   # allow ±2 due to int rounding


class TestInverseClose:
    def test_round_trip(self):
        raw    = np.array([[100.], [200.], [150.]])
        scaler = MinMaxScaler().fit(raw)
        scaled = scaler.transform(raw)[:, 0]
        # Build a multi-feature scaler simulation
        multi_raw    = np.hstack([raw, raw * 1.01, raw * 0.99])
        multi_scaler = MinMaxScaler().fit(multi_raw)
        multi_scaled = multi_scaler.transform(multi_raw)[:, 0]
        recovered    = inverse_close(multi_scaler, multi_scaled)
        np.testing.assert_allclose(recovered, raw.ravel(), atol=1e-3)


class TestComputeTrend:
    def test_perfect_accuracy(self):
        a = np.array([1., 2., 3., 4., 5.])
        p = np.array([1., 2., 3., 4., 5.])
        result = compute_trend(a, p)
        assert result["accuracy"] == 1.0

    def test_zero_accuracy(self):
        a = np.array([1., 2., 3., 4., 5.])
        p = np.array([5., 4., 3., 2., 1.])
        result = compute_trend(a, p)
        assert result["accuracy"] == 0.0

    def test_structure(self):
        a = np.array([1., 2., 1., 2.])
        p = np.array([1., 2., 1., 2.])
        result = compute_trend(a, p)
        assert "actual_trend" in result
        assert "predicted_trend" in result
        assert len(result["actual_trend"]) == 3
