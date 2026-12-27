"""Failure handling and bounded load: errors must be reported, never disguised."""

from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from benchmark import one_request
from fastapi.testclient import TestClient
from summarize_benchmark import percentile, summarize

from app.inference import run_inference
from app.main import app
from app.metrics import metrics_store

client = TestClient(app, raise_server_exceptions=False)
JSON = {"Content-Type": "application/json"}


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ("", 422),
        ("not json", 422),
        ('{"values": [1', 422),
        ('{"values": "abc"}', 422),
        ('{"values": [null]}', 422),
        ('{"values": [1], "iterations": 0}', 422),
        ('{"values": [1], "iterations": 1.5}', 422),
        ('{"values": [1], "iterations": NaN}', 422),
        ('{"values": [1], "seed": Infinity}', 422),
        ('{"values": [1], "seed": -1}', 422),
        ('{"values": [NaN]}', 400),
        ('{"values": [1e305]}', 400),
    ],
)
def test_malformed_input_is_a_structured_client_error(body: str, status: int) -> None:
    before = metrics_store.snapshot()
    response = client.post("/predict", content=body, headers=JSON)
    after = metrics_store.snapshot()

    assert response.status_code == status
    assert response.json()["detail"]
    assert after["predict_errors_total"] == before["predict_errors_total"] + 1
    assert after["predict_requests_total"] == before["predict_requests_total"]


def test_too_many_values_is_rejected() -> None:
    assert client.post("/predict", json={"values": [0.0] * 256}).status_code == 200
    assert client.post("/predict", json={"values": [0.0] * 257}).status_code == 422


def test_concurrent_requests_get_their_own_answers() -> None:
    seeds = list(range(40))
    before = metrics_store.snapshot()["predict_requests_total"]

    def call(seed: int) -> float:
        body = {"values": [0.1, 0.9], "iterations": 200, "seed": seed}
        response = client.post("/predict", json=body)
        assert response.status_code == 200
        return response.json()["prediction"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        got = list(pool.map(call, seeds))

    want = [run_inference([0.1, 0.9], iterations=200, seed=s).prediction for s in seeds]
    assert got == want
    assert metrics_store.snapshot()["predict_requests_total"] == before + len(seeds)


def test_benchmark_client_reports_failures_as_failures() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/slow":
            raise httpx.ReadTimeout("too slow", request=request)
        return httpx.Response(503)

    with httpx.Client(transport=httpx.MockTransport(handler)) as mock:
        assert one_request(mock, "http://x/predict", {})[0] == "http-503"
        assert one_request(mock, "http://x/slow", {})[0] == "ReadTimeout"


def test_summary_excludes_failures_from_latency_and_throughput() -> None:
    def row(start: float, elapsed: float, status: str) -> dict:
        return {
            "batch": "1",
            "start_ms": start,
            "elapsed_ms": elapsed,
            "status": status,
        }

    stats = summarize(
        [row(0, 100, "ok"), row(100, 300, "ok"), row(400, 600, "http-500")]
    )
    assert (stats["runs"], stats["errors"]) == (3, 1)
    assert (stats["p50"], stats["mean"], stats["max"]) == (200, 200, 300)
    assert stats["throughput"] == 2.0  # 2 successes in 1 s of wall time


def test_percentile_matches_numpy_default() -> None:
    np = pytest.importorskip("numpy")
    data = [5.0, 1.0, 9.0, 3.5, 2.0, 8.0, 7.25]
    for p in (0, 50, 95, 99, 100):
        assert percentile(data, p) == pytest.approx(np.percentile(data, p))
