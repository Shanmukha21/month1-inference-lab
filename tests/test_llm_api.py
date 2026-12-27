"""Text generation over HTTP, against a real server running the tiny model."""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from app.main import app

PROMPT = "Once upon a time"


@pytest.fixture(scope="module")
def server(tiny_dir: Path) -> Iterator[str]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("LAB_MODEL_DIR", str(tiny_dir))
        patch.setenv("LAB_THREADS", "2")
        patch.setenv("LAB_MAX_WAITING", "8")
        patch.setenv("LAB_MAX_SEQUENCES", "4")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        config = uvicorn.Config(app, port=port, log_level="warning")
        instance = uvicorn.Server(config)
        thread = threading.Thread(target=instance.run)
        thread.start()
        wait_for(lambda: instance.started)
        yield f"http://127.0.0.1:{port}"
        instance.should_exit = True
        thread.join(10)
        assert not thread.is_alive(), "the server did not shut down"


@pytest.fixture
def client(server: str) -> Iterator[httpx.Client]:
    with httpx.Client(base_url=server, timeout=30) as client:
        yield client


def wait_for(condition: Callable[[], bool], seconds: float = 10) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def complete(client: httpx.Client, **fields) -> dict:
    body = {"prompt": PROMPT, "max_tokens": 20, "ignore_eos": True} | fields
    response = client.post("/v1/completions", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def read_events(response: httpx.Response) -> list[dict | str]:
    lines = [line for line in response.iter_lines() if line]
    assert all(line.startswith("data: ") for line in lines)
    payloads = [line.removeprefix("data: ") for line in lines]
    return [p if p == "[DONE]" else json.loads(p) for p in payloads]


def gauge(client: httpx.Client, name: str) -> float:
    text = client.get("/metrics/prometheus").text
    return next(
        float(line.split()[-1])
        for line in text.splitlines()
        if line.split(" ")[0] == name
    )


def test_completion_reports_usage_and_reason(client: httpx.Client) -> None:
    body = complete(client)
    assert body["object"] == "text_completion"
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["usage"]["prompt_tokens"] == len(PROMPT)
    assert body["usage"]["completion_tokens"] == 20


def test_streamed_text_equals_the_full_response(client: httpx.Client) -> None:
    for path, extra, text_of in (
        ("/v1/completions", {"prompt": PROMPT}, lambda c: c["text"]),
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": PROMPT}]},
            lambda c: (c.get("message") or c.get("delta") or {}).get("content", ""),
        ),
    ):
        body = {"max_tokens": 40, "temperature": 1.0, "seed": 5, **extra}
        full = client.post(path, json=body).json()
        with client.stream("POST", path, json=body | {"stream": True}) as response:
            assert response.headers["content-type"].startswith("text/event-stream")
            *chunks, done = read_events(response)
        assert done == "[DONE]"
        text = "".join(text_of(chunk["choices"][0]) for chunk in chunks)
        assert text == text_of(full["choices"][0])
        reasons = [chunk["choices"][0]["finish_reason"] for chunk in chunks]
        assert reasons == [None] * (len(chunks) - 1) + [
            full["choices"][0]["finish_reason"]
        ]
        for key in ("prompt_tokens", "completion_tokens"):
            assert chunks[-1]["usage"][key] == full["usage"][key]


def test_seed_makes_sampling_reproducible_under_load(client: httpx.Client) -> None:
    def call(seed: int) -> str:
        return complete(client, temperature=1.0, seed=seed)["choices"][0]["text"]

    alone = [call(seed) for seed in range(8)]
    assert len(set(alone)) > 1
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(call, range(8))) == alone


def test_stop_string_ends_the_request(client: httpx.Client) -> None:
    text = complete(client, max_tokens=60)["choices"][0]["text"]
    stop = next(c for c in text[5:] if c.isascii())
    body = complete(client, max_tokens=60, stop=[stop])
    assert body["choices"][0]["text"] == text[: text.index(stop)]
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["completion_tokens"] < 60


def test_repeated_prompt_reports_cached_tokens(client: httpx.Client) -> None:
    prompt = "The same long prompt, sent twice. " * 5
    complete(client, prompt=prompt)
    usage = complete(client, prompt=prompt)["usage"]
    assert usage["prompt_tokens_details"]["cached_tokens"] == 128


@pytest.mark.parametrize(
    ("fields", "status"),
    [
        ({"prompt": ""}, 400),
        ({"prompt": [1, 300]}, 400),
        ({"prompt": [-1]}, 400),
        ({"max_tokens": 5000}, 400),
        ({"model": "other"}, 404),
        ({"max_tokens": 0}, 422),
        ({"temperature": -1}, 422),
        ({"top_p": 0}, 422),
        ({"n": 2}, 422),
        ({"logit_bias": {}}, 422),
        ({"stop": ["a"] * 5}, 422),
    ],
)
def test_bad_requests_are_client_errors(client: httpx.Client, fields, status) -> None:
    response = client.post("/v1/completions", json={"prompt": PROMPT} | fields)
    assert response.status_code == status
    assert response.json()["detail"]


def test_full_queue_answers_429_and_recovers(client: httpx.Client, server: str) -> None:
    def call(_: int) -> int:
        body = {"prompt": PROMPT, "max_tokens": 400, "ignore_eos": True}
        return httpx.post(f"{server}/v1/completions", json=body, timeout=60).status_code

    with ThreadPoolExecutor(40) as pool:
        statuses = list(pool.map(call, range(40)))
    assert set(statuses) == {200, 429}
    assert complete(client)["usage"]["completion_tokens"] == 20


@pytest.mark.parametrize("streaming", [True, False])
def test_disconnecting_client_frees_its_resources(
    client, server: str, streaming: bool
) -> None:
    before = app.state.llm.service.engine.stats.generated_tokens
    body = {
        "prompt": PROMPT,
        "max_tokens": 490,
        "ignore_eos": True,
        "stream": streaming,
    }
    # Occupy the engine so that the request cannot finish before the disconnect.
    with ThreadPoolExecutor(3) as pool:
        busy = [pool.submit(complete, client, max_tokens=480) for _ in range(3)]
        if streaming:
            with httpx.stream(
                "POST", f"{server}/v1/completions", json=body
            ) as response:
                next(response.iter_lines())
        else:
            with pytest.raises(httpx.ReadTimeout):
                httpx.post(f"{server}/v1/completions", json=body, timeout=0.05)
        for future in busy:
            future.result()
    wait_for(lambda: gauge(client, "llm_requests_running") == 0)
    assert gauge(client, "llm_kv_blocks_in_use") == 0
    generated = app.state.llm.service.engine.stats.generated_tokens - before
    assert generated < 3 * 480 + 490


def test_metrics_count_requests(client: httpx.Client) -> None:
    name = 'llm_requests_total{outcome="length"}'
    complete(client)
    before = gauge(client, name)
    complete(client)
    assert gauge(client, name) == before + 1
    assert gauge(client, "llm_time_to_first_token_seconds_count") > 0


def test_timeout_is_an_error_not_a_short_answer(
    client: httpx.Client, monkeypatch
) -> None:
    monkeypatch.setattr(app.state.llm, "timeout_seconds", 0.0)
    body = {"prompt": PROMPT, "max_tokens": 400, "ignore_eos": True}
    assert client.post("/v1/completions", json=body).status_code == 504
    with client.stream(
        "POST", "/v1/completions", json=body | {"stream": True}
    ) as response:
        events = read_events(response)
    assert "error" in events[-1]
    wait_for(lambda: gauge(client, "llm_kv_blocks_in_use") == 0)


def test_without_a_model_the_rest_still_works() -> None:
    loaded = getattr(app.state, "llm", None)
    app.state.llm = None
    try:
        offline = TestClient(app)
        assert offline.get("/health").status_code == 200
        assert offline.get("/ready").status_code == 503
        response = offline.post("/v1/completions", json={"prompt": "x"})
        assert response.status_code == 503
        assert "download_model.py" in response.json()["detail"]
    finally:
        app.state.llm = loaded


def test_engine_crash_reaches_every_client(client: httpx.Client, monkeypatch) -> None:
    """Runs last: the engine does not restart after a crash."""
    assert client.get("/ready").status_code == 200
    engine = app.state.llm.service.engine
    real_forward, calls = engine.model.forward, []

    def failing_forward(*args, **kwargs):
        calls.append(1)
        if len(calls) > 5:
            raise RuntimeError("simulated crash")
        return real_forward(*args, **kwargs)

    monkeypatch.setattr(engine.model, "forward", failing_forward)
    body = {"prompt": PROMPT, "max_tokens": 100, "ignore_eos": True, "stream": True}
    with client.stream("POST", "/v1/completions", json=body) as response:
        events = read_events(response)
    assert "simulated crash" in events[-1]["error"]["message"]
    assert "[DONE]" not in events
    assert client.post("/v1/completions", json={"prompt": "x"}).status_code == 503
    assert client.get("/ready").status_code == 503
    assert client.get("/health").status_code == 200
