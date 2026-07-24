from __future__ import annotations

import asyncio

import pytest

from adapter_manager.errors import AdapterManagerError, ErrorCode
from adapter_manager.limiter import BoundedConcurrency


@pytest.mark.asyncio
async def test_bounded_concurrency_rejects_when_active_and_queue_are_full() -> None:
    limiter = BoundedConcurrency(limit=1, queue_limit=1)
    await limiter.acquire()
    waiter = asyncio.create_task(limiter.acquire())
    for _ in range(100):
        if limiter.waiting == 1:
            break
        await asyncio.sleep(0)
    assert limiter.waiting == 1

    with pytest.raises(AdapterManagerError) as captured:
        await limiter.acquire()

    assert captured.value.code is ErrorCode.SATURATED
    await limiter.release()
    await waiter
    await limiter.release()
    assert limiter.active == 0
    assert limiter.waiting == 0
