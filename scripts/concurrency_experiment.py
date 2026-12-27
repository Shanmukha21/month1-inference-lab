#!/usr/bin/env python3
"""Compare sequential, threads, processes and async on CPU- and I/O-bound tasks."""

from __future__ import annotations

import asyncio
import statistics
import sys
import time
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.workload import deterministic_mix

TASKS, WORKERS, REPEATS = 16, 4, 5


def cpu_task(_: int) -> float:
    return deterministic_mix([0.25, 0.5, 0.75, 1.0], iterations=100_000, seed=42)


def io_task(_: int) -> None:
    time.sleep(0.05)


async def io_task_async() -> None:
    await asyncio.sleep(0.05)


async def cpu_task_async() -> None:
    cpu_task(0)


async def gather(task) -> None:
    await asyncio.gather(*(task() for _ in range(TASKS)))


def timed(fn) -> float:
    samples = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def on(pool: Executor, task):
    return lambda: list(pool.map(task, range(TASKS)))


def main() -> None:
    print(f"{TASKS} tasks, {WORKERS} workers, median of {REPEATS} repeats\n")
    print("| approach | CPU-bound s | speedup | I/O-bound s | speedup |")
    print("|---|--:|--:|--:|--:|")
    with ThreadPoolExecutor(WORKERS) as threads, ProcessPoolExecutor(WORKERS) as procs:
        list(procs.map(cpu_task, range(WORKERS)))  # start workers before timing
        rows = {
            "sequential": (
                lambda: [cpu_task(i) for i in range(TASKS)],
                lambda: [io_task(i) for i in range(TASKS)],
            ),
            "threads": (on(threads, cpu_task), on(threads, io_task)),
            "processes": (on(procs, cpu_task), on(procs, io_task)),
            "async": (
                lambda: asyncio.run(gather(cpu_task_async)),
                lambda: asyncio.run(gather(io_task_async)),
            ),
        }
        base: tuple[float, float] | None = None
        for name, (cpu, io) in rows.items():
            got = timed(cpu), timed(io)
            base = base or got
            print(
                f"| {name} | {got[0]:.3f} | {base[0] / got[0]:.2f}x "
                f"| {got[1]:.3f} | {base[1] / got[1]:.2f}x |"
            )


if __name__ == "__main__":
    main()
