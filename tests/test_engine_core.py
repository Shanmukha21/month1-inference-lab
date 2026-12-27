"""Scheduling, preemption, prefix sharing and cancellation."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from engine.blocks import ROOT_DIGEST, BlockManager, chain_digest
from engine.core import Engine, EngineConfig, SamplingParams


def make_engine(directory: Path, **options) -> Engine:
    defaults = {
        "threads": 2,
        "cache_tokens": 4096,
        "max_sequences": 8,
        "step_tokens": 32,
    }
    return Engine(EngineConfig(directory, **(defaults | options)))


def workload(count: int, seed: int = 0) -> tuple[list[list[int]], list[SamplingParams]]:
    rng = random.Random(seed)
    prompts = [
        [rng.randrange(296) for _ in range(rng.randrange(1, 180))] for _ in range(count)
    ]
    params = [
        SamplingParams(
            max_tokens=rng.randrange(1, 50),
            temperature=rng.choice([0.0, 0.8, 1.2]),
            top_p=rng.choice([1.0, 0.9]),
            top_k=rng.choice([0, 20]),
            seed=i,
        )
        for i in range(count)
    ]
    return prompts, params


@pytest.fixture(scope="module")
def alone(tiny_dir: Path) -> list[list[int]]:
    """What each request of the workload produces when it runs by itself."""
    prompts, params = workload(20)
    engine = make_engine(tiny_dir, prefix_cache=False)
    return [engine.generate([p], s)[0] for p, s in zip(prompts, params, strict=True)]


def test_batched_output_equals_running_alone(tiny_dir: Path, alone: list) -> None:
    prompts, params = workload(20)
    engine = make_engine(tiny_dir)
    assert engine.generate(prompts, params) == alone
    assert engine.stats.preemptions == 0
    assert engine.blocks.in_use == 0


def test_requests_can_join_and_leave_at_any_step(tiny_dir: Path, alone: list) -> None:
    prompts, params = workload(20)
    engine = make_engine(tiny_dir)
    rng = random.Random(3)
    todo, sequences = list(zip(prompts, params, strict=True)), []
    while todo or engine.has_work:
        if todo and rng.random() < 0.3:
            sequences.append(engine.add(*todo.pop(0)))
        engine.step()
        engine.blocks.check()
    assert [s.tokens[s.prompt_length :] for s in sequences] == alone


@pytest.mark.parametrize("prefix_cache", [False, True])
def test_preemption_does_not_change_output(
    tiny_dir: Path, alone: list, prefix_cache: bool
) -> None:
    prompts, params = workload(20)
    engine = make_engine(tiny_dir, cache_tokens=320, prefix_cache=prefix_cache)
    sequences = [engine.add(p, s) for p, s in zip(prompts, params, strict=True)]
    while engine.has_work:
        engine.step()
        engine.blocks.check()
    assert engine.stats.preemptions > 0
    assert [s.tokens[s.prompt_length :] for s in sequences] == alone
    assert engine.blocks.in_use == 0


def test_shared_prefix_is_reused_without_changing_output(tiny_dir: Path) -> None:
    shared = [i % 290 for i in range(200)]
    prompts = [[*shared, i, i + 1] for i in range(4)] + [shared[:128]]
    params = SamplingParams(max_tokens=8)
    plain = make_engine(tiny_dir, prefix_cache=False)
    expected = [plain.generate([p], params)[0] for p in prompts]

    engine = make_engine(tiny_dir)
    assert [engine.generate([p], params)[0] for p in prompts] == expected
    # 3 later prompts reuse 3 blocks each. The last is exactly 2 blocks long and reuses
    # only 1, because its final token must be computed to get a next token.
    assert engine.stats.prefix_hit_tokens == (3 * 3 + 1) * 64


def test_long_prompt_does_not_stall_running_requests(tiny_dir: Path) -> None:
    engine = make_engine(tiny_dir)
    first = engine.add([1, 2, 3], SamplingParams(max_tokens=60))
    engine.step()
    engine.add([5] * 400, SamplingParams(max_tokens=1))
    for _ in range(12):  # the long prompt takes 13 steps of 31 tokens
        assert [o.sequence for o in engine.step()] == [first]


def test_cancel_frees_memory_and_keeps_others_running(
    tiny_dir: Path, alone: list
) -> None:
    prompts, params = workload(20)
    engine = make_engine(tiny_dir)
    sequences = [engine.add(p, s) for p, s in zip(prompts, params, strict=True)]
    engine.step()
    cancelled = {0, 3, 19}  # running, running, still waiting
    for i in cancelled:
        engine.cancel(sequences[i])
        engine.cancel(sequences[i])  # a second cancel is harmless
    while engine.has_work:
        engine.step()
    engine.blocks.check()
    assert engine.blocks.in_use == 0
    for i, sequence in enumerate(sequences):
        if i in cancelled:
            assert sequence.finish_reason == "cancelled"
        else:
            assert sequence.tokens[sequence.prompt_length :] == alone[i]


def test_stop_token_ends_generation(tiny_dir: Path, alone: list) -> None:
    prompts, _ = workload(20)
    engine = make_engine(tiny_dir)
    full = engine.generate([prompts[0]], SamplingParams(max_tokens=30))[0]
    stop = full[7]
    cut = engine.generate(
        [prompts[0]], SamplingParams(max_tokens=30, stop_ids=frozenset({stop}))
    )[0]
    assert cut == full[: full.index(stop) + 1]


@pytest.mark.parametrize(
    ("prompt", "options", "message"),
    [
        ([], {}, "empty"),
        ([300], {}, "between 0 and 299"),
        ([-1], {}, "between 0 and 299"),
        ([1] * 500, {"max_tokens": 13}, "exceed the limit of 512"),
    ],
)
def test_impossible_requests_are_refused(
    tiny_dir: Path, prompt, options, message
) -> None:
    engine = make_engine(tiny_dir)
    with pytest.raises(ValueError, match=message):
        engine.add(prompt, SamplingParams(**options))
    assert not engine.has_work


def test_block_manager_under_random_use() -> None:
    rng = random.Random(0)
    manager = BlockManager(24, 4)
    held: list[list[int]] = []
    for _ in range(5000):
        if held and rng.random() < 0.5:
            manager.release(held.pop(rng.randrange(len(held))))
        else:
            tokens = [rng.randrange(2) for _ in range(rng.randrange(1, 20))]
            blocks, digest = manager.match(tokens)
            assert len(blocks) * 4 < len(tokens)
            while (
                len(blocks) * 4 < len(tokens)
                and (new := manager.allocate()) is not None
            ):
                start = (len(blocks)) * 4
                blocks.append(new)
                if start + 4 <= len(tokens):
                    digest = chain_digest(digest, tokens[start : start + 4])
                    manager.file(new, digest)
            held.append(blocks)
        manager.check()
    for blocks in held:
        manager.release(blocks)
    manager.check()
    assert manager.in_use == 0


def test_digest_depends_on_everything_before_the_block() -> None:
    first = chain_digest(ROOT_DIGEST, [1, 2])
    other = chain_digest(ROOT_DIGEST, [2, 1])
    assert first != other
    assert chain_digest(first, [3, 4]) != chain_digest(other, [3, 4])
