"""Predict endpoint tests."""

from fastapi.testclient import TestClient

from app.inference import run_inference
from app.main import app

client = TestClient(app)


def test_predict_success() -> None:
    payload = {"values": [0.1, 0.2, 0.3], "iterations": 500, "seed": 7}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert "prediction" in body
    assert body["label"] in ("positive", "negative", "neutral")
    assert body["iterations"] == 500
    assert body["input_dim"] == 3
    assert body["execution_time_ms"] >= 0


def test_predict_deterministic() -> None:
    payload = {"values": [1.0, 2.0], "iterations": 200, "seed": 99}
    first = client.post("/predict", json=payload).json()["prediction"]
    second = client.post("/predict", json=payload).json()["prediction"]
    assert first == second


def test_predict_validation_empty_values() -> None:
    response = client.post("/predict", json={"values": []})
    assert response.status_code == 422


def test_predict_validation_iterations_too_high() -> None:
    response = client.post(
        "/predict",
        json={"values": [1.0], "iterations": 1_000_000},
    )
    assert response.status_code == 422


def test_run_inference_unit() -> None:
    a = run_inference([0.5, -0.5], iterations=100, seed=1)
    b = run_inference([0.5, -0.5], iterations=100, seed=1)
    assert a.prediction == b.prediction
    assert a.label == b.label
