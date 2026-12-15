"""Closed-loop load generator for the latency matrix.

`concurrency` clients each send one request, wait for the answer, then send the next, until
`requests` have been sent. Concurrency here is the number of requests in flight, which is what
the plan's 1/10/25/50 levels and the p95-at-25 gate describe. Latency is measured per request
from submit to answer, so it includes queueing inside the serving variant.

Requests cycle through `items` in order, so every level sees the same mix of inputs.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from evals.decision_bench.metrics import latency_summary


@dataclass
class LoadResult:
    concurrency: int
    requests: int
    wall_s: float
    latency_ms: dict[str, float]
    throughput_rps: float
    errors: int
    outputs: dict[int, Any] = field(default_factory=dict)  # item index -> last output seen


async def run_load(
    submit: Callable[[Any], Awaitable[Any]],
    items: Sequence[Any],
    concurrency: int,
    requests: int,
    warmup: int = 3,
) -> LoadResult:
    """Send `requests` requests with `concurrency` in flight; warm up with a few unmeasured ones first."""
    if not items:
        raise ValueError("no items to send")
    for i in range(min(warmup, len(items))):
        await submit(items[i])

    latencies: list[float] = []
    outputs: dict[int, Any] = {}
    errors = 0
    next_index = 0

    async def client() -> None:
        nonlocal next_index, errors
        while next_index < requests:
            n = next_index
            next_index += 1
            index = n % len(items)
            start = time.perf_counter()
            try:
                outputs[index] = await submit(items[index])
            except Exception:  # count and keep going: one failure shouldn't stop the run
                errors += 1
                continue
            latencies.append((time.perf_counter() - start) * 1000)

    start = time.perf_counter()
    await asyncio.gather(*(client() for _ in range(concurrency)))
    wall = time.perf_counter() - start
    return LoadResult(
        concurrency=concurrency,
        requests=requests,
        wall_s=wall,
        latency_ms=latency_summary(latencies) if latencies else {},
        throughput_rps=len(latencies) / wall if wall else 0.0,
        errors=errors,
        outputs=outputs,
    )
