"""Deterministic CPU-bound workload: input validation plus the numeric loop."""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Sequence

HASH_EVERY = 97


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

    # Everything that does not change per step is computed once, out here.
    sin, cos = math.sin, math.cos
    offsets = itertools.cycle([v * 0.001 for v in values])

    # Steps 0, 97, 194, ... are followed by a hash, so run up to each one in turn.
    done = 0
    for hashed in range(0, iterations + HASH_EVERY, HASH_EVERY):
        end = min(hashed + 1, iterations)
        for offset in itertools.islice(offsets, end - done):
            state = (state * 1_664_525 + 1_013_904_223) & 0xFFFFFFFF
            u = state / 0xFFFFFFFF
            acc = sin(acc + u) * cos(acc - u) + offset
        done = end
        if hashed < iterations:
            digest = hashlib.sha256(f"{seed}:{hashed}:{acc}".encode()).hexdigest()
            acc += int(digest[:8], 16) * 1e-12

    return acc
