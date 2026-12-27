# Month 1 Inference Lab

A CPU inference server, built to learn AI infrastructure by measuring it. It has two parts:

- **A language model engine** written for this project. It serves a real model through an OpenAI-compatible API, with
  int8 kernels in C++, continuous batching and a shared prefix cache. On the test machine it generated 1.3x to 2.3x as
  many tokens per second as llama.cpp under the same load ([method, results and limits](reports/engine.md)).
- **The lab workload**, a deterministic `/predict` endpoint used to practise profiling, benchmarking and optimization
  ([evidence for each lab task](reports/README.md)).

## Set up

You need Python 3.11 or newer, and an x86-64 CPU with AVX2 for the engine. The C++ compiler comes from pip, so nothing
has to be installed system-wide.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m engine.build              # compiles the native core; about a minute the first time
python scripts/download_model.py    # SmolLM2-135M-Instruct, 269 MB, checksum verified
```

On Linux, use `python3 -m venv .venv` and `source .venv/bin/activate`; the rest is the same.
`requirements-lock.txt` lists the exact versions last tested on Windows.

## Run

```powershell
uvicorn app.main:app --port 8000
```

```powershell
$body = @{
  messages   = @(@{ role = "user"; content = "Name three primary colors." })
  max_tokens = 60
} | ConvertTo-Json -Depth 4
$reply = Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post -Body $body -ContentType "application/json"
$reply.choices[0].message.content
```

Add `stream = $true` to receive tokens as server-sent events. Interactive documentation is at
<http://127.0.0.1:8000/docs>. Without a downloaded model the server still starts, and `/v1` endpoints return 503.

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions`, `POST /v1/completions` | Generate text |
| `GET /v1/models` | The loaded model |
| `POST /predict` | The lab workload: `{"values": [0.1, 0.2], "iterations": 1000, "seed": 42}` |
| `GET /health`, `GET /ready` | Process is up; text generation is available |
| `GET /metrics`, `GET /metrics/prometheus` | `/predict` counters as JSON; engine metrics for Prometheus |

Unsupported options are rejected with 422 instead of being ignored. A full queue returns 429, and a timeout returns 504.

| Setting (environment variable) | Default | Meaning |
|---|---|---|
| `LAB_MODEL_DIR` | `models/SmolLM2-135M-Instruct` | Llama checkpoint: `config.json`, `model.safetensors`, `tokenizer.json` |
| `LAB_WEIGHTS` | `int8` | `int8` or `fp32` |
| `LAB_THREADS` | half the logical CPUs | Engine threads |
| `LAB_CACHE_TOKENS` | `8192` | KV cache size shared by all requests |
| `LAB_MAX_SEQUENCES` | `32` | Requests generating at once |
| `LAB_STEP_TOKENS` | `128` | Tokens per forward pass; lower means smoother streaming, higher means faster prompts |
| `LAB_MAX_WAITING` | `64` | Queue length before 429 |
| `LAB_TIMEOUT_SECONDS` | `120` | Limit per request |

Run a single Uvicorn worker for text generation. Each worker would load its own model and compete for the same cores.

## Test

```powershell
pytest
ruff check .
```

Most tests use a tiny random model and need no download. Two compare the real model with Hugging Face output and are
skipped if it is missing. After editing `engine/native/engine.cpp`, run `python -m engine.build` again.

## Measure

```powershell
python scripts/benchmark_workload.py --out run.csv --against m1-baseline --batches 10
python scripts/summarize_benchmark.py run.csv
python scripts/benchmark_llm.py --port 8000 --csv llm.csv    # needs the server running
```

Raw data is in [`benchmarks/`](benchmarks/README.md). When reading results: p50 is the typical request, and p95 is the
time that 95% of requests stay under. Compare runs only on the same machine, and repeat them in alternating order,
because background load can shift a whole batch.

## Layout

| Path | Contents |
|---|---|
| `app/` | HTTP API and the lab workload |
| `engine/` | The inference engine; the C++ core is in `engine/native/` |
| `cpp/` | C++ exercises |
| `scripts/` | Benchmarks, profiling, model download |
| `reports/`, `benchmarks/` | Written results and raw data |

The model is Apache-2.0 licensed. This repository has no license yet; add one before publishing it.
