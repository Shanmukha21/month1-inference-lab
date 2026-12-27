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


def test_run_inference_rejects_non_finite_values() -> None:
    for bad in ([float("inf")], [float("-inf")], [float("nan")], [1e305]):
        try:
            run_inference(bad, iterations=10, seed=1)
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for non-finite input {bad!r}")


def test_predict_non_finite_json_returns_400() -> None:
    response = client.post(
        "/predict",
        content='{"values": [1e500], "iterations": 10}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 400
    assert "finite" in response.json()["detail"]
