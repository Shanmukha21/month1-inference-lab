#!/usr/bin/env python3
"""
Ablation study: remove one engine feature at a time and measure what it was worth.

Every variant runs in its own process, and each round visits the variants in a new random
order. Changes are computed against the full engine of the same round, so slow drift of the
machine mostly cancels out. The full engine also runs a second time per round as a control:
its "change" shows how large a difference pure noise can produce. The run stops if the
power source changes, because that changes the CPU speed. Requests go straight to the
engine, without HTTP. Workloads:

  single   one request: 128 prompt tokens, 48 generated
  load     16 such requests at once
  shared   8 requests at once with 576 of 640 prompt tokens in common, after a first one
  stall    3 requests are generating when a 1500-token prompt arrives; the longest gap
           between two of their tokens is reported
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import engine._native as native
from engine.build import SOURCE, compiler
from engine.core import Engine, EngineConfig, SamplingParams

MODEL = ROOT / "models" / "SmolLM2-135M-Instruct"
THREADS = EngineConfig(MODEL).threads

# Source edits that take a feature out of the native core.
NATIVE_EDITS = {
    "no-thread-policy": (
        "const bool memory_bound = batch.tokens <= 5;",
        "const bool memory_bound = false;",
    ),
    "old-kernel": (
        "_mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(v, w))",
        "_mm256_maddubs_epi16(_mm256_abs_epi8(v), _mm256_sign_epi8(w, v))",
    ),
}
# name: (engine options, native edit)
VARIANTS: dict[str, tuple[dict, str | None]] = {
    "full engine": ({}, None),
    "control (full engine again)": ({}, None),
    "- int8 weights (fp32)": ({"quantized": False}, None),
    "- batching (one at a time)": ({"max_sequences": 1}, None),
    "- multithreading (1 thread)": ({"threads": 1}, None),
    "- prefix cache": ({"prefix_cache": False}, None),
    "- prompt chunking": ({"step_tokens": 2048}, None),
    "- fewer threads for small batches": ({}, "no-thread-policy"),
    "- shared-abs int8 kernel": ({}, "old-kernel"),
    "none of the above": (
        {
            "quantized": False,
            "max_sequences": 1,
            "threads": 1,
            "prefix_cache": False,
            "step_tokens": 2048,
        },
        None,
    ),
}
SLOW_VARIANT, SLOW_ROUNDS = "none of the above", 2  # its effect dwarfs the noise
METRICS = {
    "single_tok_s": "single tok/s",
    "load_tok_s": "load tok/s",
    "load_ttft_ms": "load first token ms",
    "shared_tok_s": "shared tok/s",
    "shared_ttft_ms": "shared first token ms",
    "stall_ms": "worst stall ms",
}


def build_native(directory: Path) -> None:
    source = SOURCE.read_text(encoding="utf-8")
    for name, (old, new) in NATIVE_EDITS.items():
        if source.count(old) != 1:
            raise SystemExit(f"engine.cpp changed; update the edit for {name}")
        edited = directory / f"{name}.cpp"
        edited.write_text(source.replace(old, new), encoding="utf-8")
        flags = ["-std=c++17", "-O3", "-w", "-shared"]
        if sys.platform != "win32":
            flags += ["-fPIC", "-fvisibility=hidden", "-pthread"]
        output = str(directory / f"{name}.lib.bin")
        subprocess.run([*compiler(), *flags, "-o", output, str(edited)], check=True)


def prompt(rng: random.Random, length: int) -> list[int]:
    return [rng.randrange(1000, 40_000) for _ in range(length)]


def run(
    engine: Engine, prompts: list[list[int]], tokens: int
) -> tuple[float, float, list]:
    """Submit everything at once; return tokens/s, median first-token ms, and the output."""
    start = time.perf_counter()
    sequences = [engine.add(p, SamplingParams(max_tokens=tokens)) for p in prompts]
    first: dict[int, float] = {}
    while engine.has_work:
        outputs = engine.step()
        now = time.perf_counter()
        for output in outputs:
            first.setdefault(id(output.sequence), now - start)
    rate = len(prompts) * tokens / (time.perf_counter() - start)
    texts = [s.tokens[s.prompt_length :] for s in sequences]
    return rate, statistics.median(first.values()) * 1000, texts


def measure(name: str, native_dir: Path) -> dict:
    options, edit = VARIANTS[name]
    if edit:
        native.LIBRARY = native_dir / f"{edit}.lib.bin"
        native.SOURCE = native_dir / f"{edit}.cpp"
    engine = Engine(EngineConfig(MODEL, **({"threads": THREADS} | options)))
    rng = random.Random(0)
    outputs = []
    run(engine, [prompt(rng, 128)], 8)  # warm-up

    singles = [run(engine, [prompt(rng, 128)], 48) for _ in range(7)]
    outputs += [texts for _, _, texts in singles]

    load_rate, load_first, texts = run(
        engine, [prompt(rng, 128) for _ in range(16)], 48
    )
    outputs.append(texts)

    shared = prompt(rng, 576)
    run(engine, [shared + prompt(rng, 64)], 1)
    prompts = [shared + prompt(rng, 64) for _ in range(8)]
    shared_rate, shared_first, texts = run(engine, prompts, 32)
    outputs.append(texts)

    talkers = [
        engine.add(prompt(rng, 16), SamplingParams(max_tokens=60)) for _ in range(3)
    ]
    for _ in range(8):
        engine.step()
    late = engine.add(prompt(rng, 1500), SamplingParams(max_tokens=1))
    last = dict.fromkeys(talkers, time.perf_counter())
    stall = 0.0
    while engine.has_work:
        produced = engine.step()
        now = time.perf_counter()
        for output in produced:
            if output.sequence in last:
                stall = max(stall, now - last[output.sequence])
                last[output.sequence] = now
    outputs.append([s.tokens[s.prompt_length :] for s in (*talkers, late)])
    engine.close()
    return {
        "single_tok_s": statistics.median(rate for rate, _, _ in singles),
        "load_tok_s": load_rate,
        "load_ttft_ms": load_first,
        "shared_tok_s": shared_rate,
        "shared_ttft_ms": shared_first,
        "stall_ms": stall * 1000,
        "output_digest": hashlib.sha256(json.dumps(outputs).encode()).hexdigest()[:12],
    }


def report(path: Path) -> str:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    names = [name for name in VARIANTS if any(r["variant"] == name for r in rows)]

    def values(name: str, metric: str) -> dict[str, float]:
        return {r["round"]: float(r[metric]) for r in rows if r["variant"] == name}

    lines = [
        "| variant | " + " | ".join(METRICS.values()) + " | output |",
        "|---|" + "--:|" * len(METRICS) + "---|",
    ]
    reference = {r["output_digest"] for r in rows if r["variant"] == "full engine"}
    for name in names:
        cells = []
        for metric in METRICS:
            own, base = values(name, metric), values("full engine", metric)
            cell = f"{statistics.median(own.values()):.0f}"
            if name != "full engine":
                changes = [100 * (own[n] / base[n] - 1) for n in own]
                cell += (
                    f" ({statistics.median(changes):+.0f}%,"
                    f" {min(changes):+.0f} to {max(changes):+.0f})"
                )
            cells.append(cell)
        digests = {r["output_digest"] for r in rows if r["variant"] == name}
        same = "identical" if digests == reference and len(digests) == 1 else "differs"
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {same} |")
    note = (
        f"Median of {len({r['round'] for r in rows})} rounds ({SLOW_ROUNDS} for the last row). "
        "In brackets: change from the full engine in the same round, as median and range. "
        f"Power: {', '.join(sorted({r['power'] for r in rows}))}."
    )
    return "\n".join(lines) + f"\n\n{note}"


def power_source() -> str:
    battery = psutil.sensors_battery()
    return "mains" if battery is None or battery.power_plugged else "battery"


def keep_awake() -> None:
    """Stop Windows from sleeping while this process runs (closing the lid still can)."""
    if sys.platform == "win32":
        continuous, system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(continuous | system_required)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", type=Path, default=ROOT / "benchmarks" / "ablation.csv"
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--report", action="store_true", help="Only summarize the CSV.")
    parser.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        print(json.dumps(measure(args.child[0], Path(args.child[1]))))
        return
    if not args.report:
        rows = []
        keep_awake()
        power = power_source()
        with tempfile.TemporaryDirectory() as directory:
            build_native(Path(directory))
            for number in range(1, args.rounds + 1):
                order = list(VARIANTS)
                random.Random(number).shuffle(order)
                if number > SLOW_ROUNDS:
                    order.remove(SLOW_VARIANT)
                for name in order:
                    command = [sys.executable, __file__, "--child", name, directory]
                    done = subprocess.run(
                        command, capture_output=True, text=True, check=False
                    )
                    if done.returncode:
                        raise SystemExit(f"{name} failed:\n{done.stderr}")
                    if power_source() != power:
                        raise SystemExit("The power source changed; run it again")
                    row = {"round": number, "variant": name, "power": power}
                    rows.append(row | json.loads(done.stdout))
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(report(args.csv))


if __name__ == "__main__":
    main()
