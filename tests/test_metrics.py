"""Metrics endpoint tests."""

from fastapi.testclient import TestClient

from app.main import app
from app.metrics import metrics_store

client = TestClient(app)


def test_metrics_initial_shape() -> None:
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()
    assert "predict_requests_total" in body
    assert "predict_errors_total" in body
    assert "predict_latency_ms_avg" in body
    assert "uptime_seconds" in body


def test_metrics_increments_after_predict() -> None:
    before = metrics_store.snapshot()["predict_requests_total"]
    client.post("/predict", json={"values": [1.0], "iterations": 50})
    after = metrics_store.snapshot()["predict_requests_total"]
    assert after == before + 1
