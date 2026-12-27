"""Timed, labelled wrapper around the deterministic workload."""

from __future__ import annotations

import time
from dataclasses import dataclass

from app.workload import deterministic_mix


@dataclass(frozen=True)
class InferenceResult:
    """Outcome of a single inference run."""

    prediction: float
    label: str
    execution_time_ms: float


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
    start = time.perf_counter()
    score = deterministic_mix(tuple(values), iterations=iterations, seed=seed)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return InferenceResult(
        prediction=score,
        label=classify_score(score),
        execution_time_ms=elapsed_ms,
    )
