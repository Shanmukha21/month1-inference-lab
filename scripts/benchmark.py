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
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

DEFAULT_PAYLOAD: dict[str, Any] = {
    "values": [0.25, 0.5, 0.75, 1.0],
    "iterations": 2000,
    "seed": 42,
}


def percentile(sorted_latencies: list[float], p: float) -> float:
    if not sorted_latencies:
        return 0.0
    k = (len(sorted_latencies) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_latencies) - 1)
    if f == c:
        return sorted_latencies[f]
    return sorted_latencies[f] + (sorted_latencies[c] - sorted_latencies[f]) * (k - f)


def one_request(
    client: httpx.Client, url: str, payload: dict[str, Any]
) -> tuple[bool, float]:
    start = time.perf_counter()
    try:
        response = client.post(url, json=payload, timeout=120.0)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return response.status_code == 200, elapsed_ms
    except httpx.HTTPError:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return False, elapsed_ms


def run_benchmark(
    base_url: str,
    *,
    num_requests: int,
    concurrency: int,
    warmup: int,
    payload: dict[str, Any],
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/predict"
    successes = 0
    failures = 0
    latencies: list[float] = []

    with httpx.Client() as client:
        for _ in range(warmup):
            one_request(client, url, payload)

        wall_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(one_request, client, url, payload)
                for _ in range(num_requests)
            ]
            for future in as_completed(futures):
                ok, latency_ms = future.result()
                if ok:
                    successes += 1
                    latencies.append(latency_ms)
                else:
                    failures += 1
        wall_seconds = time.perf_counter() - wall_start

    latencies.sort()
    avg = statistics.mean(latencies) if latencies else 0.0
    rps = num_requests / wall_seconds if wall_seconds > 0 else 0.0

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "num_requests": num_requests,
        "concurrency": concurrency,
        "warmup_requests": warmup,
        "payload": payload,
        "success_count": successes,
        "failure_count": failures,
        "wall_time_seconds": round(wall_seconds, 4),
        "throughput_rps": round(rps, 2),
        "latency_ms": {
            "avg": round(avg, 4),
            "p50": round(percentile(latencies, 50), 4),
            "p95": round(percentile(latencies, 95), 4),
            "p99": round(percentile(latencies, 99), 4),
            "min": round(latencies[0], 4) if latencies else 0.0,
            "max": round(latencies[-1], 4) if latencies else 0.0,
        },
        "limitations": [
            "Client-side latency includes HTTP stack overhead.",
            "Thread concurrency does not bypass CPython GIL for CPU-bound predict loops.",
            "Single host; not comparable to distributed inference clusters.",
        ],
    }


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
    args = parser.parse_args()

    payload = dict(DEFAULT_PAYLOAD)
    payload["iterations"] = args.iterations

    report = run_benchmark(
        args.base_url,
        num_requests=args.requests,
        concurrency=args.concurrency,
        warmup=args.warmup,
        payload=payload,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.output_dir / f"benchmark_{stamp}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nReport saved to: {out_path}")
    return 0 if report["failure_count"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
