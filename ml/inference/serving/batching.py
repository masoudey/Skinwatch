"""Dynamic request batching for the model server.

Collects individual inference requests into batches up to a maximum size
or a maximum wait time, whichever comes first.  Each request receives an
``asyncio.Future`` that resolves with its individual result once the
batch has been processed.

This approach amortises per-batch overhead (GPU kernel launches, memory
copies) while keeping per-request latency bounded by *max_wait_ms*.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Generic, TypeVar

from loguru import logger

T_in = TypeVar("T_in")
T_out = TypeVar("T_out")


@dataclass
class _PendingRequest(Generic[T_in]):
    item: T_in
    future: asyncio.Future[Any]
    enqueued_at: float = field(default_factory=time.monotonic)


class DynamicBatcher(Generic[T_in, T_out]):
    """Asynchronous dynamic batcher.

    Parameters
    ----------
    predict_fn:
        A **synchronous** callable that accepts ``list[T_in]`` and
        returns ``list[T_out]``.  It will be run in a thread via
        ``loop.run_in_executor`` so it doesn't block the event loop.
    max_batch_size:
        Maximum items to batch before dispatching.
    max_wait_ms:
        Maximum milliseconds to wait before flushing a partial batch.
    name:
        Human-readable name for logging.
    """

    def __init__(
        self,
        predict_fn: Callable[[list[T_in]], list[T_out]],
        *,
        max_batch_size: int = 32,
        max_wait_ms: float = 50.0,
        name: str = "batcher",
    ) -> None:
        self._predict_fn = predict_fn
        self._max_batch_size = max_batch_size
        self._max_wait_s = max_wait_ms / 1000.0
        self._name = name

        self._queue: asyncio.Queue[_PendingRequest[T_in]] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None

        # Simple metrics.
        self._total_batches = 0
        self._total_items = 0
        self._batch_sizes: deque[int] = deque(maxlen=100)

    # ── lifecycle ───────────────────────────────────────────────────────

    async def start(self) -> None:
        """Start the background batch-collection loop."""
        if self._task is not None:
            return
        self._task = asyncio.create_task(self._batch_loop(), name=f"{self._name}-loop")
        logger.info("DynamicBatcher '{}' started (max_batch={}, max_wait={}ms)",
                     self._name, self._max_batch_size, self._max_wait_s * 1000)

    async def stop(self) -> None:
        """Gracefully stop the batcher, draining remaining requests."""
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None
        logger.info("DynamicBatcher '{}' stopped", self._name)

    # ── public API ──────────────────────────────────────────────────────

    async def submit(self, item: T_in) -> T_out:
        """Enqueue a single item and await its result."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future[T_out] = loop.create_future()
        await self._queue.put(_PendingRequest(item=item, future=future))
        return await future

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "total_batches": self._total_batches,
            "total_items": self._total_items,
            "avg_batch_size": (
                self._total_items / self._total_batches
                if self._total_batches > 0
                else 0.0
            ),
        }

    # ── internals ───────────────────────────────────────────────────────

    async def _batch_loop(self) -> None:
        """Continuously drain the queue and dispatch batches."""
        loop = asyncio.get_running_loop()
        while True:
            batch: list[_PendingRequest[T_in]] = []

            # Block until at least one request arrives.
            try:
                first = await self._queue.get()
            except asyncio.CancelledError:
                return
            batch.append(first)

            # Collect more until max_batch_size or timeout.
            deadline = time.monotonic() + self._max_wait_s
            while len(batch) < self._max_batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    batch.append(item)
                except asyncio.TimeoutError:
                    break
                except asyncio.CancelledError:
                    # Flush what we have, then exit.
                    break

            # Dispatch.
            items = [req.item for req in batch]
            try:
                results = await loop.run_in_executor(None, self._predict_fn, items)
                for req, result in zip(batch, results):
                    if not req.future.done():
                        req.future.set_result(result)
            except Exception as exc:
                for req in batch:
                    if not req.future.done():
                        req.future.set_exception(exc)
                logger.error("Batch prediction failed in '{}': {}", self._name, exc)

            self._total_batches += 1
            self._total_items += len(batch)
            self._batch_sizes.append(len(batch))
