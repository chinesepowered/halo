"""A request pacer for rate-limited APIs: one call through every ``1 / rate`` seconds, in arrival order, with no burst
after a quiet spell, and a pause that holds every caller back."""

import asyncio
import math
import time
from collections.abc import Awaitable, Callable


class Pacer:
    """Lets one call through every ``1 / rate`` seconds, in arrival order, and banks nothing while idle, so a quiet spell
    allows no burst. ``pause`` holds every caller back, a call already waiting included: a rate limit applies to the
    account, not to one request."""

    def __init__(
        self,
        rate: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        if not rate > 0:
            raise ValueError(f"the rate must be positive, got {rate}")
        self.interval = 1.0 / rate
        self._clock = clock
        self._sleep = sleep
        self._next = -math.inf
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    async def wait(self) -> None:
        async with self._loop_lock():
            while (delay := self._next - self._clock()) > 0:
                await self._sleep(delay)
            self._next = self._clock() + self.interval

    def pause(self, seconds: float) -> None:
        self._next = max(self._next, self._clock() + seconds)

    def _loop_lock(self) -> asyncio.Lock:
        """A lock binds to the loop that first waits on it, so each loop gets its own."""
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock, self._lock_loop = asyncio.Lock(), loop
        return self._lock
