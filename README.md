# Month 1 Inference Lab

Foundational **AI infrastructure engineering lab** for building and measuring a small CPU inference HTTP service. This project teaches service structure, validation, metrics, testing, and benchmarking—it is **not** a production-grade inference engine or a replacement for ONNX/Triton/vLLM.

## Engineering objectives

- Expose a minimal FastAPI inference API with health, predict, and metrics endpoints.
- Run a **deterministic, CPU-bound** workload (no GPU, no paid external APIs).
- Collect basic in-process metrics and optional HTTP benchmark reports.
- Practice repeatable tests and environment/system introspection on Windows (and Linux where noted).

## Architecture

```text
Client (curl, httpx, benchmark.py)
        │
        ▼
┌───────────────────┐
│  FastAPI (main)   │
│  /health / /      │
│  /predict         │──► inference.run_inference()  (CPU loop)
│  /metrics         │──► metrics.MetricsStore       (in-memory counters)
└───────────────────┘
```

| Module | Role |
|--------|------|
| `app/main.py` | Routes, error handling, logging |
| `app/schemas.py` | Pydantic request/response models |
| `app/inference.py` | Deterministic CPU workload + timing |
| `app/metrics.py` | Thread-safe request/latency counters |
| `scripts/benchmark.py` | Load generator + JSON report under `reports/` |
| `scripts/system_info.py` | OS/CPU/memory snapshot |
| `scripts/environment_info.py` | Python and process environment |

## Technology stack

- Python 3.11+ (tested with 3.13)
- FastAPI + Uvicorn
- Pydantic v2
- pytest + httpx (TestClient)

## Installation (Windows PowerShell)

```powershell
cd "c:\Users\gsreenivas\OneDrive - Hitachi Digital Services LLC\Desktop\Shannu-Projects\month1-inference-lab"

py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

## Start the API

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open interactive docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### API examples (PowerShell)

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health

Invoke-RestMethod -Uri http://127.0.0.1:8000/

$body = @{
  values     = @(0.1, 0.2, 0.3)
  iterations = 1000
  seed       = 42
} | ConvertTo-Json

Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -Body $body -ContentType "application/json"

Invoke-RestMethod -Uri http://127.0.0.1:8000/metrics
```

Equivalent `curl` (if installed):

```powershell
curl.exe http://127.0.0.1:8000/health
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"values\":[1,2],\"iterations\":500}"
```

## Run tests

```powershell
.\.venv\Scripts\Activate.ps1
pytest -v
```

## Run benchmarks

With the API running in another terminal:

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/benchmark.py --base-url http://127.0.0.1:8000 -n 30 -c 4 -w 3 --iterations 1500
```

Options:

| Flag | Meaning |
|------|---------|
| `-n` | Total requests after warm-up |
| `-c` | Concurrent worker threads |
| `-w` | Warm-up requests (not counted in latency stats) |
| `--iterations` | CPU cost per request (payload field) |

Reports are saved as `reports/benchmark_<timestamp>.json`.

## Interpreting latency percentiles

- **p50 (median)**: Typical request experience; half of requests are faster.
- **p95**: Tail latency—only 5% of requests are slower; useful for SLO thinking.
- **p99**: Extreme tail; sensitive to GC, background OS tasks, and contention.

Benchmark script also reports **average** latency and **throughput (RPS)** over the whole run wall time.

## Performance methodology

1. Fix workload parameters (`iterations`, vector size) so cost is stable.
2. Warm up JIT/GC/cache effects with `-w`.
3. Run multiple `-c` and `-n` settings; compare on the **same machine** only.
4. Capture `scripts/system_info.py` and `scripts/environment_info.py` alongside JSON reports.

### CPU, GIL, threads, and processes

- `/predict` is **CPU-bound Python** in a single process.
- **Threads** (`benchmark.py -c`) improve overlapping I/O but do not parallelize pure Python CPU work on CPython because of the **GIL**.
- For higher parallel CPU throughput, run **multiple Uvicorn workers** (separate processes), e.g. `uvicorn app.main:app --workers 4`, or use multiprocessing in custom loaders—not threads alone.

## Known limitations

- In-memory metrics reset when the process restarts; no Prometheus export.
- No authentication, rate limiting, or model artifact versioning.
- Benchmark measures end-to-end HTTP latency from the client machine.
- Deterministic workload is a teaching stand-in, not a trained ML model.

## Future improvements

- Optional Prometheus `/metrics` text format
- Process-pool or worker-based inference for CPU parallelism
- Container image and CI workflow
- Structured logging (JSON) and request IDs
- Separate warm-up vs. measurement phases in automated reports

## License

Learning project—add a license if you publish beyond personal use.
