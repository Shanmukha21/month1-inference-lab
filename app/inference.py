"""Deterministic CPU-bound inference workload (no external models or GPU)."""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class InferenceResult:
    """Outcome of a single inference run."""

    prediction: float
    label: str
    execution_time_ms: float


def _deterministic_mix(values: tuple[float, ...], seed: int, iterations: int) -> float:
    """
    CPU-bound deterministic computation.

    Uses a seeded PRNG (LCG) and repeated floating-point mixing so results are
    stable for the same inputs but scale with ``iterations``.
    """
    state = (seed * 1_000_003 + sum(int(v * 10_000) for v in values)) & 0xFFFFFFFF
    acc = sum(values) / len(values)

    for i in range(iterations):
        state = (state * 1_664_525 + 1_013_904_223) & 0xFFFFFFFF
        u = state / 0xFFFFFFFF
        acc = math.sin(acc + u) * math.cos(acc - u) + (values[i % len(values)] * 0.001)
        if i % 97 == 0:
            digest = hashlib.sha256(f"{seed}:{i}:{acc}".encode()).hexdigest()
            acc += int(digest[:8], 16) * 1e-12

    return acc


def classify_score(score: float) -> str:
    """Map a continuous score to a simple label."""
    if score > 0.05:
        return "positive"
    if score < -0.05:
        return "negative"
    return "neutral"


def run_inference(
    values: list[float],
    *,
    iterations: int,
    seed: int,
) -> InferenceResult:
    """Execute the workload and measure wall-clock time in milliseconds."""
    if not values:
        raise ValueError("values must not be empty")
    if not all(math.isfinite(v) and math.isfinite(v * 10_000) for v in values):
        raise ValueError("values must contain only finite numbers within scaling range")

    start = time.perf_counter()
    score = _deterministic_mix(tuple(values), seed, iterations)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return InferenceResult(
        prediction=score,
        label=classify_score(score),
        execution_time_ms=elapsed_ms,
    )
