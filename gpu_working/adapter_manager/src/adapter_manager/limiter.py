from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from adapter_manager.errors import AdapterManagerError, ErrorCode


class BoundedConcurrency:
    def __init__(self, *, limit: int, queue_limit: int) -> None:
        self._limit = limit
        self._queue_limit = queue_limit
        self._active = 0
        self._waiting = 0
        self._condition = asyncio.Condition()

    async def acquire(self) -> None:
        async with self._condition:
            if self._active >= self._limit:
                if self._waiting >= self._queue_limit:
                    raise AdapterManagerError(
                        ErrorCode.SATURATED,
                        "Adapter Manager request queue is saturated",
                    )
                self._waiting += 1
                try:
                    await self._condition.wait_for(lambda: self._active < self._limit)
                finally:
                    self._waiting -= 1
            self._active += 1

    async def release(self) -> None:
        async with self._condition:
            if self._active <= 0:
                raise RuntimeError("request concurrency counter underflow")
            self._active -= 1
            self._condition.notify(1)

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        await self.acquire()
        try:
            yield
        finally:
            await self.release()

    @property
    def active(self) -> int:
        return self._active

    @property
    def waiting(self) -> int:
        return self._waiting
