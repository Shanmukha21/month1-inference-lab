#!/usr/bin/env python3
"""Profile ``deterministic_mix`` with cProfile and save the report (M1-09)."""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.workload import deterministic_mix

VALUES = [0.25, 0.5, 0.75, 1.0]


def workload(calls: int, iterations: int) -> None:
    for _ in range(calls):
        deterministic_mix(VALUES, iterations=iterations, seed=42)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    workload(20, args.iterations)
    start = time.perf_counter()
    workload(args.calls, args.iterations)
    plain = time.perf_counter() - start

    profiler = cProfile.Profile()
    profiler.runcall(workload, args.calls, args.iterations)
    text = io.StringIO()
    stats = pstats.Stats(profiler, stream=text).strip_dirs()
    stats.sort_stats("cumulative").print_stats(12)

    report = (
        f"command:  python scripts/profile_workload.py --calls {args.calls} "
        f"--iterations {args.iterations} --out {args.out.as_posix()}\n"
        f"workload: {args.calls} calls x {args.iterations} iterations, "
        f"{len(VALUES)} values, seed 42\n"
        f"wall time without profiler: {plain:.4f} s\n"
        f"wall time under profiler:   {stats.total_tt:.4f} s "
        f"({stats.total_tt / plain:.1f}x; the overhead lands on call-heavy code)\n"
        f"{text.getvalue().rstrip()}\n"
    )
    args.out.write_text(report, encoding="utf-8", newline="\n")
    print(report)


if __name__ == "__main__":
    main()
