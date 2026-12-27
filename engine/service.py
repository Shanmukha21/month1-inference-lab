"""Runs the engine on a background thread and streams its output to asyncio code."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable

from engine.core import Engine, Output, SamplingParams, Sequence

logger = logging.getLogger(__name__)


class EngineOverloaded(Exception):
    """The waiting queue is full; the caller should retry later."""


class EngineFailed(Exception):
    """The engine stopped because of an internal error or a shutdown."""


class Stream:
    """Output of one request. Iterate over it, and always call ``cancel`` when done."""

    def __init__(
        self, service: EngineService, prompt: list[int], params: SamplingParams
    ) -> None:
        self.prompt = prompt
        self.params = params
        self.submitted = time.perf_counter()
        self.sequence: Sequence | None = None  # set by the engine thread
        self._service = service
        self._loop = asyncio.get_running_loop()
        self._queue: asyncio.Queue[Output | Exception] = asyncio.Queue()
        self._finished = False

    async def __aiter__(self) -> AsyncIterator[Output]:
        while not self._finished:
            item = await self._queue.get()
            if isinstance(item, Exception):
                self._finished = True
                raise item
            self._finished = item.finish_reason is not None
            yield item

    def cancel(self) -> None:
        """Free the request's resources. Does nothing if it already finished."""
        if not self._finished:
            self._finished = True
            self._service._enqueue(self._service._cancel, self)


class EngineService:
    def __init__(self, engine: Engine, *, max_waiting: int = 64) -> None:
        self.engine = engine
        self.max_waiting = max_waiting
        self.failure: str | None = None
        self._streams: dict[Sequence, Stream] = {}  # engine thread only
        self._commands: list[tuple[Callable[[Stream], None], Stream]] = []
        self._incoming = 0  # submitted but not yet seen by the engine thread
        self._wake = threading.Condition()
        self._stopping = False
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """Stop after the current step. Unfinished requests fail with EngineFailed."""
        with self._wake:
            self._stopping = True
            self._wake.notify()
        self._thread.join()
        self.engine.close()

    @property
    def waiting(self) -> int:
        return self._incoming + len(self.engine.waiting)

    def submit(self, prompt: list[int], params: SamplingParams) -> Stream:
        """Queue a request. Raises ValueError if it can never run."""
        if self.failure or self._stopping:
            raise EngineFailed(self.failure or "The engine is shutting down")
        self.engine.validate(prompt, params)
        if self.waiting >= self.max_waiting:
            raise EngineOverloaded(f"{self.waiting} requests are already waiting")
        stream = Stream(self, prompt, params)
        with self._wake:
            self._incoming += 1
        self._enqueue(self._add, stream)
        return stream

    # -- engine thread -----------------------------------------------------

    def _enqueue(self, action: Callable[[Stream], None], stream: Stream) -> None:
        with self._wake:
            self._commands.append((action, stream))
            self._wake.notify()

    def _add(self, stream: Stream) -> None:
        stream.sequence = self.engine.add(stream.prompt, stream.params)
        self._streams[stream.sequence] = stream
        with self._wake:
            self._incoming -= 1

    def _cancel(self, stream: Stream) -> None:
        if stream.sequence is not None:
            self.engine.cancel(stream.sequence)
            self._streams.pop(stream.sequence, None)

    def _run(self) -> None:
        try:
            while True:
                with self._wake:
                    while not (
                        self._commands or self.engine.has_work or self._stopping
                    ):
                        self._wake.wait()
                    if self._stopping:
                        raise EngineFailed("The engine is shutting down")
                    commands, self._commands = self._commands, []
                for action, stream in commands:
                    action(stream)
                self._deliver(self.engine.step())
        except Exception as exc:
            if not self._stopping:
                logger.exception("The engine stopped")
            self._fail(exc)

    def _deliver(self, outputs: list[Output]) -> None:
        # One wake-up per event loop and step, however many requests are running.
        by_loop: dict[asyncio.AbstractEventLoop, list[tuple[Stream, Output]]] = {}
        for output in outputs:
            stream = self._streams.get(output.sequence)
            if stream is None:
                continue
            by_loop.setdefault(stream._loop, []).append((stream, output))
            if output.finish_reason:
                del self._streams[output.sequence]
        for loop, items in by_loop.items():
            self._post(loop, items)

    @staticmethod
    def _post(loop: asyncio.AbstractEventLoop, items: list) -> None:
        def put() -> None:
            for stream, item in items:
                stream._queue.put_nowait(item)

        try:
            loop.call_soon_threadsafe(put)
        except RuntimeError:  # the loop is closed, so nobody is listening any more
            logger.debug("Dropped output for a closed event loop")

    def _fail(self, exc: Exception) -> None:
        """Tell every open request that it will not complete."""
        with self._wake:
            self.failure = str(exc) or type(exc).__name__
            commands, self._commands = self._commands, []
        streams = set(self._streams.values())
        streams.update(stream for action, stream in commands if action == self._add)
        self._streams.clear()
        for stream in streams:
            self._post(stream._loop, [(stream, EngineFailed(self.failure))])
