"""Unit tests for the deterministic workload."""

import pytest

from app.workload import deterministic_mix

# Exact outputs recorded from the original implementation. An optimization must
# reproduce these bit for bit, otherwise it has changed the workload.
GOLDEN = [
    (([0.25, 0.5, 0.75, 1.0], 2000, 42), 0.9198369137720316),
    (([0.5], 1, 0), 0.594472438571017),
    (([0.1, 0.2, 0.3], 97, 7), 0.9202131233532863),
    (([0.1, 0.2, 0.3], 98, 7), 0.6345619496587747),
    (([-3.5, 1e6, 0.0, 2.25, -1e-9], 1000, 2**40), 0.8011763784643132),
]


@pytest.mark.parametrize(("args", "expected"), GOLDEN)
def test_output_is_bit_exact(args: tuple, expected: float) -> None:
    values, iterations, seed = args
    assert deterministic_mix(values, iterations=iterations, seed=seed) == expected


def test_same_input_gives_same_output() -> None:
    runs = {deterministic_mix([1.0, 2.0], iterations=300, seed=9) for _ in range(5)}
    assert len(runs) == 1


def test_seed_and_values_change_the_output() -> None:
    base = deterministic_mix([1.0, 2.0], iterations=300, seed=9)
    assert deterministic_mix([1.0, 2.0], iterations=300, seed=10) != base
    assert deterministic_mix([1.0, 2.5], iterations=300, seed=9) != base


@pytest.mark.parametrize("size", [1, 256])
def test_boundary_vector_sizes(size: int) -> None:
    assert -2.0 < deterministic_mix([0.5] * size, iterations=1, seed=0) < 2.0


@pytest.mark.parametrize(
    ("values", "iterations", "seed", "message"),
    [
        ([], 10, 1, "empty"),
        ([float("nan")], 10, 1, "finite"),
        ([float("inf")], 10, 1, "finite"),
        ([1e305], 10, 1, "finite"),
        ([1.0], 0, 1, "iterations"),
        ([1.0], 10, -1, "seed"),
    ],
)
def test_invalid_input_fails_clearly(values, iterations, seed, message) -> None:
    with pytest.raises(ValueError, match=message):
        deterministic_mix(values, iterations=iterations, seed=seed)
