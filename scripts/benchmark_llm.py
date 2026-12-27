#!/usr/bin/env python3
"""
Load test for any OpenAI-compatible /v1/completions server.

Each client sends its next request as soon as the last one finishes (closed loop). Every
prompt is different, so a prefix cache does not help. A request only counts if it streamed
to [DONE] with exactly the requested number of tokens. Raw timings go to CSV.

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

FIELDS = "server clients request start_s ttft_ms total_ms tokens status".split()  # noqa: SIM905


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
    rng = random.Random(clients)
    prompts = [
        [rng.randrange(1000, 40_000) for _ in range(args.prompt_tokens)]
        for _ in range(requests)
    ]
    rows: list[dict] = []

    async def client() -> None:
        while prompts:
            row = await one_request(args.host, args.port, prompts.pop(), args.tokens)
            rows.append(row)

    await asyncio.gather(*(client() for _ in range(clients)))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="Label for the CSV rows.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--per-client", type=int, default=6)
    parser.add_argument("--csv", type=Path, required=True, help="Appended to.")
    args = parser.parse_args()

    asyncio.run(run(args, 4, 8))  # warm-up, not recorded
    is_new = not args.csv.exists()
    failures = 0
    with args.csv.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        if is_new:
            writer.writeheader()
        for clients in args.clients:
            rows = asyncio.run(run(args, clients, clients * args.per_client))
            origin = min(r["start_s"] for r in rows)
            wall = max(r["start_s"] + r["total_ms"] / 1000 for r in rows) - origin
            for i, row in enumerate(rows, start=1):
                row["start_s"] -= origin
                rounded = {
                    k: round(v, 4) if isinstance(v, float) else v
                    for k, v in row.items()
                }
                writer.writerow(
                    {"server": args.name, "clients": clients, "request": i} | rounded
                )
            ok = [r for r in rows if r["status"] == "ok"]
            failures += len(rows) - len(ok)
            if not ok:
                print(
                    f"{args.name} clients={clients}: every request failed: {rows[0]['status']}"
                )
                continue
            per_token = [(r["total_ms"] - r["ttft_ms"]) / (args.tokens - 1) for r in ok]
            ttft = [r["ttft_ms"] for r in ok]
            print(
                f"{args.name:14} clients={clients:<3} errors={len(rows) - len(ok)} "
                f"output {sum(r['tokens'] for r in ok) / wall:7.0f} tok/s   "
                f"TTFT p50 {percentile(ttft, 50):6.0f} p95 {percentile(ttft, 95):6.0f} ms   "
                f"per token {statistics.median(per_token):5.1f} ms",
                flush=True,
            )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
