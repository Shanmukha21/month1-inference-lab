"""Continuous-batching scheduler around the native model.

``step()`` runs one forward pass over whatever mix of work is ready:

1. every sequence that is generating contributes its latest token;
2. the rest of the token budget goes to prompts, oldest first, in chunks.

New requests therefore join, and finished ones leave, between any two tokens, and a long
prompt slows other requests down by at most one budget's worth of work per token.

This module is synchronous and not thread-safe; see ``engine.service`` for the
background thread that drives it.
"""

from __future__ import annotations

import os
import random
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from engine._native import SAMPLE_DTYPE, NativeModel, library
from engine.blocks import ROOT_DIGEST, BlockManager, chain_digest
from engine.weights import load_model


@dataclass(frozen=True)
class EngineConfig:
    model_dir: Path
    quantized: bool = True  # int8 weights; False keeps fp32
    threads: int = max(1, (os.cpu_count() or 2) // 2)  # physical cores on most x86 CPUs
    cache_tokens: int = 8192  # KV capacity shared by all sequences
    max_sequences: int = 32  # sequences running at the same time
    step_tokens: int = 128  # tokens per forward pass
    max_positions: int | None = None  # defaults to the model's own limit
    prefix_cache: bool = True

    def __post_init__(self) -> None:
        if self.step_tokens < self.max_sequences:
            raise ValueError("step_tokens must be at least max_sequences")


@dataclass(frozen=True)
class SamplingParams:
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int | None = None
    stop_ids: frozenset[int] = frozenset()

    def __post_init__(self) -> None:
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if not 0.0 <= self.temperature <= 10.0:
            raise ValueError("temperature must be between 0 and 10")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ValueError("top_k must not be negative")


@dataclass(eq=False)
class Sequence:
    """One request. ``tokens`` is the prompt followed by everything generated so far."""

    tokens: list[int]
    prompt_length: int
    params: SamplingParams
    rng: random.Random
    submitted: float = field(default_factory=time.perf_counter)
    first_scheduled: float | None = None
    computed: int = 0  # leading tokens whose keys and values are in the cache
    cached_prompt_tokens: int = 0  # how many of those came from the prefix cache
    blocks: list[int] = field(default_factory=list)
    filed: int = 0  # leading blocks already offered to the prefix cache
    digest: bytes = ROOT_DIGEST  # digest of the last filed block
    preemptions: int = 0
    finish_reason: str | None = None


@dataclass(frozen=True)
class Output:
    """One generated token. ``finish_reason`` is set on the last one."""

    sequence: Sequence
    token: int
    logprob: float
    finish_reason: str | None


@dataclass
class EngineStats:
    steps: int = 0
    computed_tokens: int = 0  # everything run through the model
    generated_tokens: int = 0
    prefix_hit_tokens: int = 0
    preemptions: int = 0
    forward_seconds: float = 0.0


class Engine:
    def __init__(self, config: EngineConfig, model: NativeModel | None = None) -> None:
        self.config = config
        block_tokens = library().eng_block_tokens()
        blocks = max(1, config.cache_tokens // block_tokens)
        self.model = model or load_model(
            config.model_dir,
            quantized=config.quantized,
            blocks=blocks,
            max_batch=config.step_tokens,
            max_outputs=config.max_sequences,
            threads=config.threads,
            max_positions=config.max_positions,
        )
        self.blocks = BlockManager(
            blocks, block_tokens, prefix_cache=config.prefix_cache
        )
        self.max_length = min(self.model.config.max_positions, blocks * block_tokens)
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []  # oldest first
        self.stats = EngineStats()

    # -- requests ----------------------------------------------------------

    def validate(self, prompt: list[int], params: SamplingParams) -> None:
        if not prompt:
            raise ValueError("The prompt is empty")
        vocab = self.model.config.vocab
        if not all(0 <= token < vocab for token in prompt):
            raise ValueError(f"Prompt token ids must be between 0 and {vocab - 1}")
        total = len(prompt) + params.max_tokens
        if total > self.max_length:
            raise ValueError(
                f"The prompt has {len(prompt)} tokens and max_tokens is {params.max_tokens}; "
                f"together they exceed the limit of {self.max_length}"
            )

    def add(self, prompt: list[int], params: SamplingParams) -> Sequence:
        self.validate(prompt, params)
        rng = random.Random(params.seed)
        sequence = Sequence(list(prompt), len(prompt), params, rng)
        self.waiting.append(sequence)
        return sequence

    def cancel(self, sequence: Sequence) -> None:
        """Stop a request and free its memory. Does nothing if it already finished."""
        if sequence.finish_reason is None:
            self._finish(sequence, "cancelled")

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    # -- scheduling --------------------------------------------------------

    def _finish(self, sequence: Sequence, reason: str) -> None:
        sequence.finish_reason = reason
        if sequence in self.running:
            self.running.remove(sequence)
        elif sequence in self.waiting:
            self.waiting.remove(sequence)
        self.blocks.release(sequence.blocks)
        sequence.blocks = []

    def _preempt(self, sequence: Sequence) -> None:
        """Take a sequence's memory back. It restarts later and recomputes its tokens."""
        self.running.remove(sequence)
        self.blocks.release(sequence.blocks)
        sequence.blocks = []
        sequence.computed = sequence.filed = 0
        sequence.digest = ROOT_DIGEST
        sequence.preemptions += 1
        self.stats.preemptions += 1
        self.waiting.appendleft(sequence)

    def _reserve(self, sequence: Sequence, length: int) -> bool:
        """Give a sequence blocks for ``length`` tokens, preempting newer ones if needed.

        Returns False if the sequence itself had to be preempted. The oldest sequence can
        always take what it needs, and any single request fits in the cache, so some
        request always makes progress.
        """
        size = self.blocks.block_tokens
        while len(sequence.blocks) * size < length:
            block = self.blocks.allocate()
            if block is not None:
                sequence.blocks.append(block)
                continue
            victim = self.running[-1]
            self._preempt(victim)
            if victim is sequence:
                return False
        return True

    def _admit(self) -> Sequence | None:
        """Start the next waiting request if there is room for its whole prompt."""
        if not self.waiting or len(self.running) >= self.config.max_sequences:
            return None
        sequence = self.waiting[0]
        size = self.blocks.block_tokens
        matched, digest = self.blocks.match(sequence.tokens)
        needed = -(-len(sequence.tokens) // size) - len(matched)
        if needed > self.blocks.available:
            self.blocks.release(matched)
            return None
        self.waiting.popleft()
        sequence.blocks = matched
        sequence.filed = len(matched)
        sequence.digest = digest
        sequence.computed = len(matched) * size
        self.stats.prefix_hit_tokens += sequence.computed
        if sequence.first_scheduled is None:
            sequence.first_scheduled = time.perf_counter()
            sequence.cached_prompt_tokens = sequence.computed
        self.running.append(sequence)
        return sequence

    def _schedule(self) -> list[tuple[Sequence, int]]:
        """Choose how many tokens each sequence computes in this step."""
        budget = self.config.step_tokens
        chunks: dict[Sequence, int] = {}
        # Generating sequences first (one token each), then prompts, oldest first.
        pending = sorted(self.running, key=lambda s: len(s.tokens) - s.computed > 1)
        for sequence in pending:
            if budget == 0:
                break
            if sequence not in self.running:  # preempted by an older one just now
                continue
            chunk = min(budget, len(sequence.tokens) - sequence.computed)
            if self._reserve(sequence, sequence.computed + chunk):
                chunks[sequence] = chunk
                budget -= chunk
            # A victim may already have been given a chunk; take it back.
            for victim in [s for s in chunks if s not in self.running]:
                budget += chunks.pop(victim)
        while budget > 0 and (sequence := self._admit()) is not None:
            chunk = min(budget, len(sequence.tokens) - sequence.computed)
            reserved = self._reserve(sequence, sequence.computed + chunk)
            assert reserved, "_admit checked that the prompt fits"
            chunks[sequence] = chunk
            budget -= chunk
        return list(chunks.items())

    def step(self) -> list[Output]:
        """Run one forward pass and return the tokens it produced."""
        batch = self._schedule()
        if not batch:
            return []

        ids: list[int] = []
        positions: list[int] = []
        owners: list[int] = []
        output_rows: list[int] = []
        sampling: list[tuple[float, float, int, float]] = []
        producers: list[Sequence] = []
        width = max(len(sequence.blocks) for sequence, _ in batch)
        tables = np.zeros((len(batch), width), np.int32)
        for index, (sequence, chunk) in enumerate(batch):
            start, end = sequence.computed, sequence.computed + chunk
            ids += sequence.tokens[start:end]
            positions += range(start, end)
            owners += [index] * chunk
            tables[index, : len(sequence.blocks)] = sequence.blocks
            if end == len(sequence.tokens):
                p = sequence.params
                output_rows.append(len(ids) - 1)
                sampling.append(
                    (p.temperature, p.top_p, p.top_k, sequence.rng.random())
                )
                producers.append(sequence)

        started = time.perf_counter()
        tokens, logprobs, _ = self.model.forward(
            np.array(ids, np.int32),
            np.array(positions, np.int32),
            np.array(owners, np.int32),
            tables,
            np.array(output_rows, np.int32),
            np.array(sampling, SAMPLE_DTYPE),
        )
        self.stats.forward_seconds += time.perf_counter() - started
        self.stats.steps += 1
        self.stats.computed_tokens += len(ids)
        self.stats.generated_tokens += len(output_rows)

        for sequence, chunk in batch:
            sequence.computed += chunk
            self._file_full_blocks(sequence)

        outputs = []
        for sequence, token, logprob in zip(
            producers, tokens.tolist(), logprobs.tolist(), strict=True
        ):
            sequence.tokens.append(token)
            generated = len(sequence.tokens) - sequence.prompt_length
            reason = None
            if token in sequence.params.stop_ids:
                reason = "stop"
            elif generated >= sequence.params.max_tokens:
                reason = "length"
            if reason:
                self._finish(sequence, reason)
            outputs.append(Output(sequence, token, logprob, reason))
        return outputs

    def _file_full_blocks(self, sequence: Sequence) -> None:
        size = self.blocks.block_tokens
        while (sequence.filed + 1) * size <= sequence.computed:
            start = sequence.filed * size
            sequence.digest = chain_digest(
                sequence.digest, sequence.tokens[start : start + size]
            )
            self.blocks.file(sequence.blocks[sequence.filed], sequence.digest)
            sequence.filed += 1

    # -- convenience -------------------------------------------------------

    def generate(
        self, prompts: list[list[int]], params: SamplingParams | list[SamplingParams]
    ) -> list[list[int]]:
        """Run prompts to completion and return the generated tokens of each."""
        if isinstance(params, SamplingParams):
            params = [params] * len(prompts)
        sequences = [self.add(p, s) for p, s in zip(prompts, params, strict=True)]
        while any(s.finish_reason is None for s in sequences):
            self.step()
        return [s.tokens[s.prompt_length :] for s in sequences]

    def close(self) -> None:
        self.model.close()
