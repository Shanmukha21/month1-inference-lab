#!/usr/bin/env python3
"""
HTTP benchmark client for the inference API.

Limitations:
- Measures client-observed latency (network + server), not pure in-process time.
- Default concurrency uses threads; CPU-bound /predict work is limited by the GIL
  on CPython unless you run multiple worker processes (e.g. uvicorn --workers N).
- Results vary with machine load, power settings, and warm-up count.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from summarize_benchmark import summarize, write_rows

DEFAULT_PAYLOAD: dict[str, Any] = {
    "values": [0.25, 0.5, 0.75, 1.0],
    "iterations": 2000,
    "seed": 42,
}


def one_request(
    client: httpx.Client, url: str, payload: dict[str, Any]
) -> tuple[str, float, float]:
    """Return (status, start, elapsed_ms); status is "ok" only for HTTP 200."""
    start = time.perf_counter()
    try:
        response = client.post(url, json=payload, timeout=120.0)
        status = "ok" if response.status_code == 200 else f"http-{response.status_code}"
    except httpx.HTTPError as exc:
        status = type(exc).__name__
    return status, start, (time.perf_counter() - start) * 1000.0


def run_benchmark(
    base_url: str,
    *,
    num_requests: int,
    concurrency: int,
    warmup: int,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the JSON report and the raw rows it was computed from."""
    url = f"{base_url.rstrip('/')}/predict"
    with httpx.Client() as client:
        for _ in range(warmup):
            one_request(client, url, payload)

        origin = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(
                pool.map(
                    lambda _: one_request(client, url, payload), range(num_requests)
                )
            )

    rows = [
        {
            "variant": "http",
            "batch": "1",
            "run": run,
            "start_ms": round((start - origin) * 1000, 6),
            "elapsed_ms": round(elapsed_ms, 6),
            "status": status,
        }
        for run, (status, start, elapsed_ms) in enumerate(results, start=1)
    ]
    stats = summarize(rows)
    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "base_url": base_url,
        "num_requests": num_requests,
        "concurrency": concurrency,
        "warmup_requests": warmup,
        "payload": payload,
        "success_count": num_requests - stats["errors"],
        "failure_count": stats["errors"],
        "throughput_rps": round(stats["throughput"], 2),
        "latency_ms": {
            key: round(stats[key], 4)
            for key in ("mean", "p50", "p95", "p99", "min", "max")
        },
        "limitations": [
            "Client-side latency includes HTTP stack overhead.",
            "Thread concurrency does not bypass CPython GIL for CPU-bound predict loops.",
            "Single host; not comparable to distributed inference clusters.",
        ],
    }
    return report, rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark POST /predict")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("-n", "--requests", type=int, default=50)
    parser.add_argument("-c", "--concurrency", type=int, default=4)
    parser.add_argument("-w", "--warmup", type=int, default=5)
    parser.add_argument(
        "--iterations",
        type=int,
        default=DEFAULT_PAYLOAD["iterations"],
        help="Workload iterations sent in each predict payload.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
    )
    parser.add_argument(
        "--csv", type=Path, help="Raw timings (default: next to report)."
    )
    args = parser.parse_args()

    payload = dict(DEFAULT_PAYLOAD)
    payload["iterations"] = args.iterations

    report, rows = run_benchmark(
        args.base_url,
        num_requests=args.requests,
        concurrency=args.concurrency,
        warmup=args.warmup,
        payload=payload,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.output_dir / f"benchmark_{stamp}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_path = args.csv or out_path.with_suffix(".csv")
    write_rows(csv_path, rows)

    print(json.dumps(report, indent=2))
    print(f"\nReport saved to: {out_path}\nRaw timings: {csv_path}")
    return 0 if report["failure_count"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
