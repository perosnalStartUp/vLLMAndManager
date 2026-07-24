from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from adapter_manager.errors import AdapterManagerError, ErrorCode
from adapter_manager.registry import AdapterIdentity, AdapterRegistry, SingleFlight


@pytest.mark.asyncio
async def test_unload_is_blocked_while_adapter_has_in_flight_reference(tmp_path: Path) -> None:
    registry = AdapterRegistry()
    identity = AdapterIdentity("lora-id", "a" * 64, "runtime-name", tmp_path)
    await registry.register_loaded(identity)
    lease = await registry.acquire(identity.runtime_name)

    with pytest.raises(AdapterManagerError) as captured:
        await registry.begin_unload(identity.runtime_name)

    assert captured.value.code is ErrorCode.ADAPTER_IN_USE
    await lease.release()
    assert await registry.begin_unload(identity.runtime_name) == identity


@pytest.mark.asyncio
async def test_runtime_name_collision_uses_full_hash_identity(tmp_path: Path) -> None:
    registry = AdapterRegistry()
    first = AdapterIdentity("lora-id", "a" * 64, "same-name", tmp_path / "one")
    second = AdapterIdentity("lora-id", "a" * 12 + "b" * 52, "same-name", tmp_path / "two")
    await registry.register_loaded(first)

    with pytest.raises(AdapterManagerError) as captured:
        await registry.ensure_name_available(second)

    assert captured.value.code is ErrorCode.ARTIFACT_INCOMPATIBLE


@pytest.mark.asyncio
async def test_single_flight_runs_one_owner_for_concurrent_waiters() -> None:
    single_flight: SingleFlight[int] = SingleFlight()
    calls = 0

    async def operation() -> int:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        return 42

    results = await asyncio.gather(
        *(single_flight.do(("lora", "hash"), operation) for _ in range(12))
    )

    assert results == [42] * 12
    assert calls == 1
