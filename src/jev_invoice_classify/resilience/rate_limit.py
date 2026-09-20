"""A monotonic, concurrency-safe request start-rate limiter."""

from __future__ import annotations

import asyncio
import time


class RequestRateLimiter:
    """Space request starts evenly while allowing requests to overlap."""

    def __init__(self, requests_per_second: float) -> None:
        self.interval = 1 / requests_per_second
        self.next_slot = time.monotonic()
        self.lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self.lock:
            now = time.monotonic()
            scheduled = max(now, self.next_slot)
            self.next_slot = scheduled + self.interval
        delay = scheduled - now
        if delay > 0:
            await asyncio.sleep(delay)
