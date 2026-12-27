#!/usr/bin/env python3
"""
Load test for any OpenAI-compatible /v1/completions server.

Each client sends its next request as soon as the last one finishes (closed loop). Every
prompt is different, so a prefix cache does not help. A request only counts if it streamed
to [DONE] with exactly the requested number of tokens. Raw timings are appended to a CSV,
and --report turns that CSV into a table.

It speaks HTTP over plain sockets because the load generator shares the machine with the
server, and a full HTTP client would take a noticeable share of the CPU.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import statistics
import time
from pathlib import Path

from summarize_benchmark import percentile

FIELDS = [
    *("server", "round", "clients", "prompt_tokens", "shared_prefix", "request"),
    *("start_s", "ttft_ms", "total_ms", "tokens", "status"),
]


async def one_request(host: str, port: int, prompt: list[int], tokens: int) -> dict:
    body = json.dumps(
        {
            "prompt": prompt,
            "max_tokens": tokens,
            "temperature": 0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    head = (
        f"POST /v1/completions HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
    )
    start = time.perf_counter()
    first = None
    received = b""
    try:
        reader, writer = await asyncio.open_connection(host, port)
        writer.write(head.encode() + body)
        while data := await reader.read(65536):
            received += data
            if first is None and b"data: " in received:
                first = time.perf_counter()
        writer.close()
    except OSError as exc:
        status = type(exc).__name__
    else:
        code = received[9:12].decode(errors="replace")
        complete = b"data: [DONE]" in received
        counted = f'"completion_tokens":{tokens}'.encode() in received.replace(
            b" ", b""
        )
        status = "ok" if code == "200" and complete and counted else f"bad-{code}"
    end = time.perf_counter()
    return {
        "start_s": start,
        "ttft_ms": ((first or end) - start) * 1000,
        "total_ms": (end - start) * 1000,
        "tokens": tokens if status == "ok" else 0,
        "status": status,
    }


async def run(args: argparse.Namespace, clients: int, requests: int) -> list[dict]:
    rng = random.Random(f"{args.round}-{clients}-{requests}")
    shared_rng = random.Random(0)
    shared = [shared_rng.randrange(1000, 40_000) for _ in range(args.shared_prefix)]
    prompts = [
        shared
        + [
            rng.randrange(1000, 40_000)
            for _ in range(args.prompt_tokens - args.shared_prefix)
        ]
        for _ in range(requests)
    ]
    rows: list[dict] = []

    async def client() -> None:
        while prompts:
            row = await one_request(args.host, args.port, prompts.pop(), args.tokens)
            rows.append(row)

    await asyncio.gather(*(client() for _ in range(clients)))
    origin = min(row["start_s"] for row in rows)
    for row in rows:
        row["start_s"] -= origin
    return rows


def measure(args: argparse.Namespace) -> int:
    asyncio.run(run(args, 4, 8))  # warm-up, not recorded
    failures = 0
    is_new = not args.csv.exists()
    with args.csv.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        if is_new:
            writer.writeheader()
        for clients in args.clients:
            for i, row in enumerate(
                asyncio.run(run(args, clients, clients * args.per_client))
            ):
                failures += row["status"] != "ok"
                measured = {
                    k: round(v, 4) if isinstance(v, float) else v
                    for k, v in row.items()
                }
                writer.writerow(
                    {
                        "server": args.name,
                        "round": args.round,
                        "clients": clients,
                        "prompt_tokens": args.prompt_tokens,
                        "shared_prefix": args.shared_prefix,
                        "request": i + 1,
                    }
                    | measured
                )
    return 1 if failures else 0


def report(path: Path) -> str:
    """Throughput is the median over rounds; latencies pool the requests of all rounds."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    groups: dict[tuple, dict[str, list[dict]]] = {}
    for row in rows:
        key = (int(row["shared_prefix"]), int(row["clients"]), row["server"])
        groups.setdefault(key, {}).setdefault(row["round"], []).append(row)
    lines = [
        (
            "| shared prefix | clients | server | requests | errors | output tok/s (range) "
            "| first token p50 / p95 ms | per token p50 ms |"
        ),
        "|--:|--:|---|--:|--:|--:|--:|--:|",
    ]
    for (shared, clients, server), rounds in sorted(groups.items()):
        rates = []
        for batch in rounds.values():
            wall = max(float(r["start_s"]) + float(r["total_ms"]) / 1000 for r in batch)
            rates.append(sum(int(r["tokens"]) for r in batch) / wall)
        every = [r for batch in rounds.values() for r in batch]
        ok = [r for r in every if r["status"] == "ok"]
        first = [float(r["ttft_ms"]) for r in ok]
        each = [
            (float(r["total_ms"]) - float(r["ttft_ms"])) / (int(r["tokens"]) - 1)
            for r in ok
        ]
        lines.append(
            f"| {shared} | {clients} | {server} | {len(every)} | {len(every) - len(ok)} "
            f"| {statistics.median(rates):.0f} ({min(rates):.0f}-{max(rates):.0f}) "
            f"| {percentile(first, 50):.0f} / {percentile(first, 95):.0f} "
            f"| {percentile(each, 50):.1f} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Appended to.")
    parser.add_argument("--report", action="store_true", help="Only summarize the CSV.")
    parser.add_argument("--name", default="this engine", help="Label for the CSV rows.")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument(
        "--shared-prefix", type=int, default=0, help="Leading shared tokens."
    )
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--per-client", type=int, default=4)
    args = parser.parse_args()
    if not args.report and (status := measure(args)):
        print("Some requests failed; see the status column.")
        return status
    print(report(args.csv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
