"""The native core against independent references, and its batching invariant."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tiny_model

from engine._native import SAMPLE_DTYPE, NativeModel
from engine.weights import SafeTensors, load_model, read_config

BLOCK = 64
IDS = np.random.default_rng(1).integers(0, 296, 150).tolist()
SMOLLM = Path(__file__).parent.parent / "models" / "SmolLM2-135M-Instruct"


def open_model(directory: Path, *, quantized: bool, threads: int = 2) -> NativeModel:
    return load_model(
        directory,
        quantized=quantized,
        blocks=32,
        max_batch=256,
        max_outputs=256,
        threads=threads,
    )


def params(count: int, **fields: float) -> np.ndarray:
    out = np.zeros(count, SAMPLE_DTYPE)
    out["top_p"] = 1.0
    for name, value in fields.items():
        out[name] = value
    return out


def run(
    model: NativeModel, parts: list[tuple[list[int], int, list[int]]]
) -> list[np.ndarray]:
    """Run (ids, first position, blocks) parts as one batch; return logits per part."""
    ids = [i for part, _, _ in parts for i in part]
    positions = [p for part, start, _ in parts for p in range(start, start + len(part))]
    owners = [i for i, (part, _, _) in enumerate(parts) for _ in part]
    width = max(len(blocks) for _, _, blocks in parts)
    tables = np.array([b + [0] * (width - len(b)) for _, _, b in parts], np.int32)
    _, _, logits = model.forward(
        np.array(ids, np.int32),
        np.array(positions, np.int32),
        np.array(owners, np.int32),
        tables,
        np.arange(len(ids), dtype=np.int32),
        params(len(ids)),
        want_logits=True,
    )
    return np.split(logits, np.cumsum([len(part) for part, _, _ in parts])[:-1])


def test_fp32_matches_the_numpy_reference(tiny_dir: Path) -> None:
    model = open_model(tiny_dir, quantized=False)
    (got,) = run(model, [(IDS, 0, [5, 1, 9])])
    want = tiny_model.reference_logits(tiny_model.random_tensors(), IDS)
    np.testing.assert_allclose(got, want, atol=2e-4 * np.abs(want).max())
    assert (got.argmax(-1) == want.argmax(-1)).mean() > 0.99


def test_int8_matches_the_reference_with_int8_rounding(tiny_dir: Path) -> None:
    model = open_model(tiny_dir, quantized=True)
    (got,) = run(model, [(IDS, 0, [5, 1, 9])])
    tensors = tiny_model.random_tensors()
    rounded = tiny_model.reference_logits(tensors, IDS, int8=True)
    exact = tiny_model.reference_logits(tensors, IDS)

    def distance(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sqrt(((a - b) ** 2).mean()))

    # The kernel must reproduce the rounding error itself. A few values round the other
    # way because of fp32 noise, so allow a small fraction of that error.
    assert distance(got, rounded) < 0.1 * distance(exact, rounded)


@pytest.mark.parametrize("quantized", [False, True])
def test_results_do_not_depend_on_batching_or_threads(
    tiny_dir: Path, quantized: bool
) -> None:
    """Bit-exact equality, not closeness: this is what makes output reproducible."""
    model = open_model(tiny_dir, quantized=quantized, threads=1)
    (whole,) = run(model, [(IDS, 0, [0, 1, 2])])

    # 16 threads make single tokens split attention by head instead of grouping heads.
    for threads in (1, 2, 5, 8, 16):
        model = open_model(tiny_dir, quantized=quantized, threads=threads)
        # One token at a time, in scattered blocks.
        singles = [run(model, [([t], i, [7, 3, 11])])[0] for i, t in enumerate(IDS)]
        assert np.array_equal(np.concatenate(singles), whole)
        # In uneven chunks, next to two unrelated sequences.
        chunks, start, other = [], 0, IDS[::-1]
        for size in (1, 2, 3, 5, 6, 7, 50, 76):
            part = IDS[start : start + size]
            mine, _, _ = run(
                model,
                [
                    (part, start, [20, 21, 22]),
                    (other[start : start + size], start, [23, 24, 25]),
                    ([size], 0, [26]),
                ],
            )
            chunks.append(mine)
            start += size
        assert start == len(IDS)
        assert np.array_equal(np.concatenate(chunks), whole)


def forward_with(model: NativeModel, **changes) -> None:
    arguments = {
        "ids": np.array([1, 2], np.int32),
        "positions": np.array([0, 1], np.int32),
        "sequence": np.array([0, 0], np.int32),
        "tables": np.array([[0]], np.int32),
        "output_rows": np.array([1], np.int32),
        "params": params(1),
    }
    model.forward(**(arguments | changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"ids": np.array([1, 300], np.int32)},
        {"ids": np.array([1, -1], np.int32)},
        {"positions": np.array([0, 512], np.int32)},
        {"positions": np.array([0, 64], np.int32)},  # beyond the block table
        {"sequence": np.array([0, 1], np.int32)},
        {"tables": np.array([[32]], np.int32)},
        {"output_rows": np.array([2], np.int32)},
    ],
)
def test_out_of_range_arguments_are_rejected(tiny_dir: Path, changes: dict) -> None:
    model = open_model(tiny_dir, quantized=True)
    forward_with(model)
    with pytest.raises(ValueError, match="out of range"):
        forward_with(model, **changes)


def sample(model: NativeModel, **fields: float) -> tuple[int, float]:
    tokens, logprobs, _ = model.forward(
        np.array(IDS[:9], np.int32),
        np.arange(9, dtype=np.int32),
        np.zeros(9, np.int32),
        np.array([[0]], np.int32),
        np.array([8], np.int32),
        params(1, **fields),
    )
    return int(tokens[0]), float(logprobs[0])


def test_sampling_follows_the_requested_distribution(tiny_dir: Path) -> None:
    model = open_model(tiny_dir, quantized=False)
    logits = run(model, [(IDS[:9], 0, [0])])[0][-1].astype(np.float64)
    log_probs = logits - np.log(np.exp(logits).sum())

    token, logprob = sample(model)
    assert token == logits.argmax()
    assert logprob == pytest.approx(log_probs[token], abs=1e-4)

    def expected(temperature: float, top_k: int, top_p: float, uniform: float) -> int:
        weights = np.exp((logits - logits.max()) / temperature)
        order = np.arange(len(weights))
        if top_k or top_p < 1:
            order = np.argsort(-weights, kind="stable")
            order = order[: top_k or None]
            share = np.cumsum(weights[order]) / weights[order].sum()
            order = order[: np.searchsorted(share, top_p) + 1]
        share = np.cumsum(weights[order]) / weights[order].sum()
        return int(order[np.searchsorted(share, uniform, side="right")])

    for temperature, top_k, top_p in [
        (1, 0, 1),
        (0.7, 0, 0.9),
        (1.5, 5, 1),
        (1, 40, 0.5),
    ]:
        for uniform in np.linspace(0.003, 0.997, 60):
            token, logprob = sample(
                model,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                uniform=uniform,
            )
            assert token == expected(temperature, top_k, top_p, uniform)
            assert logprob == pytest.approx(log_probs[token], abs=1e-4)


def test_damaged_or_unsupported_checkpoints_are_refused(
    tiny_dir: Path, tmp_path: Path
) -> None:
    data = (tiny_dir / "model.safetensors").read_bytes()
    broken = tmp_path / "model.safetensors"
    broken.write_bytes(data[:-100])
    with pytest.raises(ValueError, match="truncated"):
        SafeTensors(broken)
    config = tiny_model.CONFIG | {"rope_scaling": {"type": "linear"}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="rope_scaling"):
        read_config(tmp_path)


@pytest.mark.skipif(not SMOLLM.exists(), reason="run scripts/download_model.py first")
def test_real_model_matches_hugging_face() -> None:
    fixture = Path(__file__).parent / "fixtures" / "smollm2_reference.json"
    reference = json.loads(fixture.read_text(encoding="utf-8"))
    model = open_model(SMOLLM, quantized=False, threads=4)
    for case in reference["cases"]:
        ids = case["prompt_ids"] + case["greedy_ids"]
        (logits,) = run(model, [(ids, 0, [0, 1, 2, 3])])
        prompt_end = len(case["prompt_ids"]) - 1
        got = logits[prompt_end][case["top_ids"]]
        np.testing.assert_allclose(got, case["top_logits"], atol=1e-3)
        assert logits[prompt_end:-1].argmax(-1).tolist() == case["greedy_ids"]
