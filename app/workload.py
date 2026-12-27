"""Deterministic CPU-bound workload: input validation plus the numeric loop."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence


def validate_inputs(values: Sequence[float], *, iterations: int, seed: int) -> None:
    """Raise ``ValueError`` with a clear message if the workload cannot run."""
    if not values:
        raise ValueError("values must not be empty")
    if not all(math.isfinite(v) and math.isfinite(v * 10_000) for v in values):
        raise ValueError("values must contain only finite numbers within scaling range")
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    if seed < 0:
        raise ValueError("seed must be non-negative")


def deterministic_mix(values: Sequence[float], *, iterations: int, seed: int) -> float:
    """
    Mix ``values`` with a seeded LCG for ``iterations`` steps.

    The same inputs always give the same float, and cost scales linearly with
    ``iterations``.
    """
    validate_inputs(values, iterations=iterations, seed=seed)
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
