"""
tests/test_api.py
─────────────────
Integration tests for the FastAPI endpoints.
Uses TestClient so no server needs to be running.
"""

import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "redis" in data
    assert "gpu"   in data


def test_history_valid_ticker():
    response = client.get("/history", params={"ticker": "AAPL", "period": "1mo"})
    # May get 502 if no internet, but not 4xx or 5xx server error
    assert response.status_code in (200, 502)
    if response.status_code == 200:
        data = response.json()
        assert "dates"  in data
        assert "close"  in data
        assert len(data["dates"]) == len(data["close"])


def test_predict_untrained_ticker():
    response = client.get("/predict", params={"ticker": "ZZZZZZ"})
    assert response.status_code == 404


def test_metrics_missing():
    response = client.get("/metrics", params={"ticker": "ZZZZZZ"})
    assert response.status_code == 404
