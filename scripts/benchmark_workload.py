#!/usr/bin/env python3
"""
Time ``deterministic_mix`` in-process and save every raw timing to CSV.

With ``--against REF`` the version of app/workload.py at that git ref is timed too.
The two versions alternate, batch by batch and in swapped order, so that slow drift
(thermal state, background load) hits both of them equally.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import types
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from summarize_benchmark import markdown_table, write_rows

from app.workload import deterministic_mix

VALUES = [0.25, 0.5, 0.75, 1.0]
SEED = 42


def load_at_ref(ref: str) -> Callable[..., float]:
    source = subprocess.run(
        ["git", "show", f"{ref}:app/workload.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    module = types.ModuleType(f"workload_at_{ref}")
    exec(compile(source, f"{ref}:app/workload.py", "exec"), module.__dict__)  # noqa: S102 (our own code)
    return module.deterministic_mix


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark the CPU workload")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--batches", type=int, default=1)
    parser.add_argument("--against", metavar="REF", help="Also time this git ref.")
    args = parser.parse_args()

    variants = {"current": deterministic_mix}
    if args.against:
        variants = {args.against: load_at_ref(args.against), **variants}

    expected = {
        name: fn(VALUES, iterations=args.iterations, seed=SEED)
        for name, fn in variants.items()
    }
    if len(set(expected.values())) != 1:
        print(f"Variants disagree, refusing to compare: {expected}", file=sys.stderr)
        return 1
    reference = next(iter(expected.values()))

    rows = []
    origin = time.perf_counter()
    for batch in range(1, args.batches + 1):
        order = list(variants.items())
        if batch % 2 == 0:
            order.reverse()
        for name, fn in order:
            for _ in range(args.warmup):
                fn(VALUES, iterations=args.iterations, seed=SEED)
            for run in range(1, args.runs + 1):
                start = time.perf_counter()
                result = fn(VALUES, iterations=args.iterations, seed=SEED)
                end = time.perf_counter()
                rows.append(
                    {
                        "variant": name,
                        "batch": str(batch),
                        "run": run,
                        "start_ms": round((start - origin) * 1000, 6),
                        "elapsed_ms": round((end - start) * 1000, 6),
                        "status": "ok" if result == reference else "wrong-result",
                    }
                )
    write_rows(args.out, rows)
    print(markdown_table(rows))
    print(f"\nRaw timings: {args.out}")
    return 0 if all(r["status"] == "ok" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
