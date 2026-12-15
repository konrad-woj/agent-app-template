"""Serving variants for the latency matrix — PLAN-decision-models.md, "Bake-Off Design".

Each variant turns a synchronous model call into an awaitable `submit(item)`:

- **S1 shared** — one model in the process; calls run in threads, at most `max_inflight` at a
  time. This is the app's current guard pattern (`asyncio.Semaphore(4)` plus `to_thread`).
- **S2 micro-batch** — one model; requests queue up and one worker sends them to the library's
  batch call, up to `max_batch` items or `max_wait_ms` after the first one arrives. Only for
  clients with a batch path.
- **S3 worker pool** — `processes` copies of the model in separate processes, each pinned to
  `threads` torch threads; requests go to whichever process is free.

Phase 0 showed every model is safe to share across threads, so S1 needs no lock beyond the
semaphore.
"""

from __future__ import annotations

import asyncio
import contextlib
import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any


class SharedModel:
    """S1: one model, calls in threads, bounded concurrency."""

    def __init__(self, call: Callable[[Any], Any], max_inflight: int = 4) -> None:
        self.call = call
        self.max_inflight = max_inflight
        self._semaphore: asyncio.Semaphore | None = None

    async def submit(self, item: Any) -> Any:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.max_inflight)
        async with self._semaphore:
            return await asyncio.to_thread(self.call, item)

    async def aclose(self) -> None:
        return None


class MicroBatcher:
    """S2: queue requests and send them to the model in batches from one worker task."""

    def __init__(self, batch_call: Callable[[list[Any]], list[Any]], max_batch: int = 16, max_wait_ms: float = 5.0):
        self.batch_call = batch_call
        self.max_batch = max_batch
        self.max_wait_ms = max_wait_ms
        self.batch_sizes: list[int] = []
        self._queue: asyncio.Queue[tuple[Any, asyncio.Future[Any]]] | None = None
        self._worker: asyncio.Task[None] | None = None

    def _start(self) -> asyncio.Queue[tuple[Any, asyncio.Future[Any]]]:
        if self._queue is None:
            self._queue = asyncio.Queue()
            self._worker = asyncio.create_task(self._run(self._queue))
        return self._queue

    async def submit(self, item: Any) -> Any:
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        await self._start().put((item, future))
        return await future

    async def _run(self, queue: asyncio.Queue[tuple[Any, asyncio.Future[Any]]]) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch = [await queue.get()]
            deadline = loop.time() + self.max_wait_ms / 1000
            while len(batch) < self.max_batch:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(queue.get(), remaining))
                except TimeoutError:
                    break
            self.batch_sizes.append(len(batch))
            try:
                outputs = await asyncio.to_thread(self.batch_call, [item for item, _ in batch])
            except Exception as exc:  # surface the failure to every waiting request
                for _, future in batch:
                    if not future.done():
                        future.set_exception(exc)
                continue
            for (_, future), output in zip(batch, outputs, strict=True):
                if not future.done():
                    future.set_result(output)

    async def aclose(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker


class WorkerPool:
    """S3: model copies in separate processes; `initializer(*initargs)` loads one per process."""

    def __init__(
        self,
        call: Callable[[Any], Any],
        initializer: Callable[..., object],
        initargs: tuple[Any, ...],
        processes: int = 2,
    ) -> None:
        self.call = call
        self.processes = processes
        # spawn, not fork: forking a process that already runs torch's thread pool can deadlock
        self._pool = ProcessPoolExecutor(
            max_workers=processes,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=initializer,
            initargs=initargs,
        )

    def warm(self) -> None:
        """Make every process load its model before timing starts."""
        list(self._pool.map(_noop, range(self.processes * 2)))

    async def submit(self, item: Any) -> Any:
        return await asyncio.get_running_loop().run_in_executor(self._pool, self.call, item)

    async def aclose(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)


def _noop(_: int) -> None:
    return None
