#!/usr/bin/env python3
"""
Time long prompts on the current engine and on the one from another git revision.

For each history length this measures the wait for the first token with an empty cache, the
same wait when the history is cached and 100 tokens are new, and the generation speed after
that. Engines take turns in fresh processes, and their outputs are compared exactly.

    python scripts/benchmark_long_prompts.py --against main
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ablation import MODEL, ROOT, keep_awake, power_source, prompt

import engine._native as native
from engine.build import SOURCE, compiler
from engine.core import Engine, EngineConfig, SamplingParams

METRICS = {
    "cold_ms": "first token, nothing cached (ms)",
    "cached_ms": "first token, history cached (ms)",
    "tok_s": "generation (tok/s)",
}


def build(source: str, directory: Path, name: str) -> None:
    path = directory / f"{name}.cpp"
    path.write_text(source, encoding="utf-8")
    flags = ["-std=c++17", "-O3", "-w", "-shared"]
    if sys.platform != "win32":
        flags += ["-fPIC", "-fvisibility=hidden", "-pthread"]
    output = str(directory / f"{name}.lib.bin")
    subprocess.run([*compiler(), *flags, "-o", output, str(path)], check=True)


def generate(
    engine: Engine, tokens: list[int], count: int
) -> tuple[float, float, list[int]]:
    """Return first-token ms, tokens/s after the first one, and the generated tokens."""
    start = time.perf_counter()
    sequence = engine.add(tokens, SamplingParams(max_tokens=count))
    first = None
    while engine.has_work:
        if engine.step() and first is None:
            first = time.perf_counter()
    rate = (count - 1) / (time.perf_counter() - first)
    return (first - start) * 1000, rate, sequence.tokens[sequence.prompt_length :]


def measure(name: str, directory: Path, lengths: list[int]) -> list[dict]:
    native.LIBRARY = directory / f"{name}.lib.bin"
    native.SOURCE = directory / f"{name}.cpp"
    engine = Engine(EngineConfig(MODEL))
    rng = random.Random(0)
    generate(engine, prompt(rng, 128), 8)  # warm-up
    rows = []
    for length in lengths:
        history = prompt(rng, length)
        cold, _, one = generate(engine, history, 1)
        cached, rate, text = generate(engine, history + prompt(rng, 100), 32)
        digest = hashlib.sha256(json.dumps([one, text]).encode()).hexdigest()[:12]
        rows.append(
            {
                "history": length,
                "cold_ms": round(cold, 1),
                "cached_ms": round(cached, 1),
                "tok_s": round(rate, 1),
                "output_digest": digest,
            }
        )
    engine.close()
    return rows


def report(path: Path) -> str:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    lines = [
        "| History tokens | Metric | Before | After | Change by round |",
        "|--:|---|--:|--:|---|",
    ]
    for length in dict.fromkeys(r["history"] for r in rows):
        for metric, label in METRICS.items():
            values = {
                name: [
                    float(r[metric])
                    for r in rows
                    if (r["engine"], r["history"]) == (name, length)
                ]
                for name in ("before", "after")
            }
            pairs = zip(values["before"], values["after"], strict=True)
            faster = [a / b if metric == "tok_s" else b / a for b, a in pairs]
            lines.append(
                f"| {length} | {label} | {statistics.median(values['before']):,.0f} "
                f"| {statistics.median(values['after']):,.0f} "
                f"| {min(faster):.2f}x to {max(faster):.2f}x faster |"
            )
    outputs = {(r["history"], r["output_digest"]) for r in rows}
    same = len(outputs) == len({r["history"] for r in rows})
    lines.append(f"\nGenerated tokens: {'identical' if same else 'DIFFERENT'}")
    lines.append(
        f"Rounds: {max(int(r['round']) for r in rows)}. Power: {rows[0]['power']}."
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--against", default="main", help="Git revision to compare with."
    )
    parser.add_argument("--lengths", type=int, nargs="+", default=[500, 2000, 7500])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--csv", type=Path, default=ROOT / "benchmarks" / "long_prompts.csv"
    )
    parser.add_argument("--report", action="store_true", help="Only summarize the CSV.")
    parser.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        print(json.dumps(measure(args.child[0], Path(args.child[1]), args.lengths)))
        return
    if not args.report:
        keep_awake()
        power, rows = power_source(), []
        old = subprocess.run(
            ["git", "show", f"{args.against}:{SOURCE.relative_to(ROOT).as_posix()}"],
            cwd=ROOT, capture_output=True, check=True,
        ).stdout.decode("utf-8")  # fmt: skip
        with tempfile.TemporaryDirectory() as directory:
            build(old, Path(directory), "before")
            build(SOURCE.read_text(encoding="utf-8"), Path(directory), "after")
            for number in range(1, args.rounds + 1):
                order = ["before", "after"] if number % 2 else ["after", "before"]
                for name in order:
                    command = [sys.executable, __file__, "--child", name, directory]
                    command += ["--lengths", *map(str, args.lengths)]
                    done = subprocess.run(
                        command, capture_output=True, text=True, check=False
                    )
                    if done.returncode:
                        raise SystemExit(f"{name} failed:\n{done.stderr}")
                    if power_source() != power:
                        raise SystemExit("The power source changed; run it again")
                    row = {"round": number, "engine": name, "power": power}
                    rows += [row | r for r in json.loads(done.stdout)]
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(report(args.csv))


if __name__ == "__main__":
    main()
