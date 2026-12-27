#!/usr/bin/env python3
"""Sample the API's CPU and memory while the HTTP benchmark drives it (M1-12)."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark import run_benchmark

PORT = 8765
URL = f"http://127.0.0.1:{PORT}"
PAYLOAD = {"values": [0.25, 0.5, 0.75, 1.0], "iterations": 20_000, "seed": 42}


def tree(root: psutil.Process) -> list[psutil.Process]:
    return [root, *root.children(recursive=True)]


def cpu_seconds(procs: list[psutil.Process]) -> float:
    total = 0.0
    for proc in procs:
        try:
            times = proc.cpu_times()
            total += times.user + times.system
        except psutil.NoSuchProcess:
            pass
    return total


def rss_mib(procs: list[psutil.Process]) -> float:
    total = 0
    for proc in procs:
        try:
            total += proc.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total / 2**20


def observe(workers: int, concurrency: int, requests: int) -> str:
    server = psutil.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(PORT)]
        + ["--workers", str(workers), "--log-level", "warning"],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(100):
            try:
                httpx.get(f"{URL}/health", timeout=1).raise_for_status()
                break
            except httpx.HTTPError:
                time.sleep(0.1)
        else:
            raise RuntimeError("server did not start")

        run_benchmark(URL, num_requests=20, concurrency=4, warmup=5, payload=PAYLOAD)
        procs = tree(server)
        peak = [rss_mib(procs)]
        done = threading.Event()

        def sample() -> None:
            while not done.wait(0.1):
                peak[0] = max(peak[0], rss_mib(procs))

        sampler = threading.Thread(target=sample)
        sampler.start()
        cpu_before, start = cpu_seconds(procs), time.perf_counter()
        report, _ = run_benchmark(
            URL,
            num_requests=requests,
            concurrency=concurrency,
            warmup=0,
            payload=PAYLOAD,
        )
        cores = (cpu_seconds(procs) - cpu_before) / (time.perf_counter() - start)
        done.set()
        sampler.join()
        latency = report["latency_ms"]
        return (
            f"| {workers} | {concurrency} | {requests} | {report['failure_count']} "
            f"| {report['throughput_rps']:.0f} | {latency['p50']:.1f} "
            f"| {latency['p95']:.1f} | {cores:.2f} | {peak[0]:.0f} |"
        )
    finally:
        for proc in reversed(tree(server)):
            try:
                proc.kill()
            except psutil.NoSuchProcess:
                pass
        server.wait(10)


def main() -> None:
    print(
        "| server workers | client threads | requests | errors | req/s | p50 ms | p95 ms",
        end="",
    )
    print(" | server CPU cores used | server RSS MiB |")
    print("|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for workers, concurrency, requests in [(1, 1, 200), (1, 4, 300), (4, 4, 1000)]:
        print(observe(workers, concurrency, requests), flush=True)


if __name__ == "__main__":
    main()
