"""OpenAI-compatible text generation endpoints backed by ``engine/``."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from prometheus_client import CollectorRegistry, Counter, Histogram
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from pydantic import BaseModel, ConfigDict, Field

from engine.core import Engine, EngineConfig, SamplingParams
from engine.service import EngineFailed, EngineOverloaded, EngineService, Stream
from engine.tokenizer import ChatTokenizer

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1")

DEFAULT_MODEL_DIR = Path(__file__).parent.parent / "models" / "SmolLM2-135M-Instruct"


# -- requests ----------------------------------------------------------------


class GenerationRequest(BaseModel):
    """Fields shared by both endpoints. Unsupported options are rejected, not ignored."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.0, ge=0, le=2, allow_inf_nan=False)
    top_p: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    top_k: int = Field(default=0, ge=0, le=1_000_000)
    seed: int | None = None
    stop: str | Annotated[list[str], Field(max_length=4)] | None = None
    ignore_eos: bool = False
    stream: bool = False
    # Accepted only with the value that means "off", so common clients still work.
    n: Literal[1] = 1
    frequency_penalty: float = Field(default=0.0, ge=0, le=0)
    presence_penalty: float = Field(default=0.0, ge=0, le=0)
    # Usage is always part of the last streamed chunk, so there is nothing to switch.
    stream_options: dict[Literal["include_usage"], bool] | None = None
    user: str | None = None

    def stop_strings(self) -> list[str]:
        return [self.stop] if isinstance(self.stop, str) else list(self.stop or [])


class CompletionRequest(GenerationRequest):
    prompt: str | list[int]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(GenerationRequest):
    messages: list[ChatMessage] = Field(min_length=1)


# -- runtime -----------------------------------------------------------------


class EngineMetrics:
    """Prometheus metrics. Totals kept by the engine are read when scraped."""

    LATENCY_BUCKETS = (
        *(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1),
        *(0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
    )

    def __init__(self, service: EngineService) -> None:
        self._service = service
        self.registry = CollectorRegistry()
        self.registry.register(self)
        self.requests = Counter(
            "llm_requests",
            "Finished requests by outcome",
            ["outcome"],
            registry=self.registry,
        )
        self.first_token, self.between_tokens, self.queue = (
            Histogram(name, text, buckets=self.LATENCY_BUCKETS, registry=self.registry)
            for name, text in (
                ("llm_time_to_first_token_seconds", "Submission to first token"),
                ("llm_inter_token_seconds", "Time between tokens of one request"),
                ("llm_queue_seconds", "Submission to first scheduling"),
            )
        )

    def collect(self):
        engine = self._service.engine
        stats = engine.stats
        for name, text, value in (
            ("llm_steps", "Forward passes", stats.steps),
            (
                "llm_computed_tokens",
                "Tokens run through the model",
                stats.computed_tokens,
            ),
            ("llm_generated_tokens", "Tokens generated", stats.generated_tokens),
            ("llm_prefix_hit_tokens", "Prompt tokens reused", stats.prefix_hit_tokens),
            ("llm_preemptions", "Requests restarted to free memory", stats.preemptions),
            ("llm_forward_seconds", "Time in the model", stats.forward_seconds),
        ):
            yield CounterMetricFamily(name, text, value=value)
        for name, text, value in (
            ("llm_requests_running", "Requests being computed", len(engine.running)),
            ("llm_requests_waiting", "Requests in the queue", self._service.waiting),
            (
                "llm_kv_blocks_in_use",
                "KV blocks held by requests",
                engine.blocks.in_use,
            ),
            ("llm_kv_blocks", "KV blocks in total", engine.blocks.count),
        ):
            yield GaugeMetricFamily(name, text, value=value)


@dataclass
class Runtime:
    model_name: str
    tokenizer: ChatTokenizer
    service: EngineService
    metrics: EngineMetrics
    timeout_seconds: float

    @classmethod
    def from_environment(cls) -> Runtime | None:
        """Load the model named by LAB_MODEL_DIR, or return None if it is not there."""
        env = os.environ
        model_dir = Path(env.get("LAB_MODEL_DIR", DEFAULT_MODEL_DIR))
        if not (model_dir / "model.safetensors").exists():
            logger.warning("No model in %s; /v1 endpoints are disabled", model_dir)
            return None
        defaults = EngineConfig(model_dir)
        config = EngineConfig(
            model_dir=model_dir,
            quantized=env.get("LAB_WEIGHTS", "int8") == "int8",
            threads=int(env.get("LAB_THREADS", defaults.threads)),
            cache_tokens=int(env.get("LAB_CACHE_TOKENS", defaults.cache_tokens)),
            max_sequences=int(env.get("LAB_MAX_SEQUENCES", defaults.max_sequences)),
            step_tokens=int(env.get("LAB_STEP_TOKENS", defaults.step_tokens)),
        )
        service = EngineService(
            Engine(config), max_waiting=int(env.get("LAB_MAX_WAITING", "64"))
        )
        service.start()
        logger.info("Serving %s (%d threads)", model_dir.name, config.threads)
        return cls(
            model_name=model_dir.name,
            tokenizer=ChatTokenizer(model_dir),
            service=service,
            metrics=EngineMetrics(service),
            timeout_seconds=float(env.get("LAB_TIMEOUT_SECONDS", "120")),
        )


def runtime_of(request: Request) -> Runtime:
    runtime = getattr(request.app.state, "llm", None)
    if runtime is None:
        raise HTTPException(
            503, "No model is loaded. Run: python scripts/download_model.py"
        )
    return runtime


# -- generation --------------------------------------------------------------


@dataclass
class Generation:
    """One request in flight, yielding pieces of text."""

    runtime: Runtime
    stream: Stream
    stop: list[str]
    tokens: int = 0
    finish_reason: str | None = None

    async def pieces(self) -> AsyncIterator[str]:
        metrics = self.runtime.metrics
        text = self.runtime.tokenizer.stream(self.stream.prompt, self.stop)
        previous = self.stream.submitted
        outcome = "cancelled"
        try:
            async with asyncio.timeout(self.runtime.timeout_seconds):
                async for output in self.stream:
                    now = time.perf_counter()
                    if self.tokens == 0:
                        metrics.first_token.observe(now - previous)
                        started = output.sequence.first_scheduled or now
                        metrics.queue.observe(max(0.0, started - previous))
                    else:
                        metrics.between_tokens.observe(now - previous)
                    previous = now
                    self.tokens += 1
                    piece = text.push(output.token)
                    if text.stopped:
                        self.finish_reason = "stop"
                    elif output.finish_reason:
                        self.finish_reason = output.finish_reason
                        piece += text.finish()
                    if piece:
                        yield piece
                    if self.finish_reason:
                        break
            outcome = self.finish_reason or "failed"
        except TimeoutError:
            outcome = "timeout"
            raise
        except EngineFailed:
            outcome = "failed"
            raise
        finally:
            self.stream.cancel()
            metrics.requests.labels(outcome).inc()

    def usage(self) -> dict:
        prompt = len(self.stream.prompt)
        sequence = self.stream.sequence
        return {
            "prompt_tokens": prompt,
            "completion_tokens": self.tokens,
            "total_tokens": prompt + self.tokens,
            "prompt_tokens_details": {
                "cached_tokens": sequence.cached_prompt_tokens if sequence else 0
            },
        }


def start(runtime: Runtime, body: GenerationRequest, prompt: list[int]) -> Generation:
    if body.model not in (None, runtime.model_name):
        raise HTTPException(
            404, f"Unknown model; this server runs {runtime.model_name}"
        )
    params = SamplingParams(
        max_tokens=body.max_tokens,
        temperature=body.temperature,
        top_p=body.top_p,
        top_k=body.top_k,
        seed=body.seed,
        stop_ids=frozenset() if body.ignore_eos else runtime.tokenizer.stop_ids,
    )
    try:
        stream = runtime.service.submit(prompt, params)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except EngineOverloaded as exc:
        runtime.metrics.requests.labels("rejected").inc()
        raise HTTPException(429, str(exc), headers={"Retry-After": "1"}) from exc
    except EngineFailed as exc:
        raise HTTPException(503, str(exc)) from exc
    return Generation(runtime, stream, body.stop_strings())


async def collect(request: Request, generation: Generation) -> str:
    """Wait for the whole text, giving up if the client disconnects."""

    async def read() -> str:
        return "".join([piece async for piece in generation.pieces()])

    async def disconnected() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    reader, watcher = asyncio.create_task(read()), asyncio.create_task(disconnected())
    try:
        await asyncio.wait({reader, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if not reader.done():
            raise HTTPException(499, "The client disconnected")
        return reader.result()
    except TimeoutError as exc:
        raise HTTPException(504, "Generation took too long") from exc
    except EngineFailed as exc:
        raise HTTPException(503, str(exc)) from exc
    finally:
        for task in (reader, watcher):
            task.cancel()
        await asyncio.gather(reader, watcher, return_exceptions=True)


async def events(
    generation: Generation, chunk: Callable[[str | None, str | None], dict]
) -> AsyncIterator[str]:
    """Server-sent events: text chunks, a final chunk with usage, then [DONE]."""
    try:
        async for piece in generation.pieces():
            yield f"data: {json.dumps(chunk(piece, None))}\n\n"
    except (TimeoutError, EngineFailed) as exc:
        # The 200 status is already sent, so the error has to travel in the stream.
        # Without [DONE], a client cannot mistake this for a complete answer.
        message = str(exc) or "Generation took too long"
        yield f"data: {json.dumps({'error': {'message': message}})}\n\n"
        return
    final = chunk(None, generation.finish_reason) | {"usage": generation.usage()}
    yield f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n"


async def respond(
    request: Request,
    generation: Generation,
    *,
    streaming: bool,
    kind: str,
    chunk_kind: str,
    full: Callable[[str], dict],
    delta: Callable[[str | None], dict],
):
    head = {
        "id": f"{'chatcmpl' if kind.startswith('chat') else 'cmpl'}-{uuid.uuid4().hex}",
        "created": int(time.time()),
        "model": generation.runtime.model_name,
    }

    def body(name: str, content: dict, finish_reason: str | None) -> dict:
        choice = {
            "index": 0,
            **content,
            "logprobs": None,
            "finish_reason": finish_reason,
        }
        return {**head, "object": name, "choices": [choice]}

    if streaming:
        source = events(
            generation, lambda t, reason: body(chunk_kind, delta(t), reason)
        )
        return StreamingResponse(source, media_type="text/event-stream")
    text = await collect(request, generation)
    return body(kind, full(text), generation.finish_reason) | {
        "usage": generation.usage()
    }


@router.get("/models")
async def models(request: Request) -> dict:
    runtime = runtime_of(request)
    entry = {"id": runtime.model_name, "object": "model", "owned_by": "local"}
    return {"object": "list", "data": [entry]}


@router.post("/completions")
async def completions(body: CompletionRequest, request: Request):
    runtime = runtime_of(request)
    prompt = body.prompt
    ids = runtime.tokenizer.encode(prompt) if isinstance(prompt, str) else prompt
    return await respond(
        request,
        start(runtime, body, ids),
        streaming=body.stream,
        kind="text_completion",
        chunk_kind="text_completion",
        full=lambda text: {"text": text},
        delta=lambda text: {"text": text or ""},
    )


@router.post("/chat/completions")
async def chat_completions(body: ChatRequest, request: Request):
    runtime = runtime_of(request)
    try:
        ids = runtime.tokenizer.encode_chat(
            [(m.role, m.content) for m in body.messages]
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return await respond(
        request,
        start(runtime, body, ids),
        streaming=body.stream,
        kind="chat.completion",
        chunk_kind="chat.completion.chunk",
        full=lambda text: {"message": {"role": "assistant", "content": text}},
        delta=lambda text: {"delta": {} if text is None else {"content": text}},
    )
