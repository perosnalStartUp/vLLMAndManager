from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from adapter_manager.errors import AdapterManagerError, ErrorCode

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class AdapterIdentity:
    lora_id: str
    artifact_sha256: str
    runtime_name: str
    local_path: Path


@dataclass(frozen=True, slots=True)
class RegistrySnapshot:
    identity: AdapterIdentity
    state: str
    in_flight: int
    last_used: float


@dataclass(slots=True)
class _RegistryEntry:
    identity: AdapterIdentity
    state: str
    in_flight: int
    last_used: float


class AdapterLease:
    def __init__(self, registry: AdapterRegistry, identity: AdapterIdentity) -> None:
        self._registry = registry
        self.identity = identity
        self._released = False

    async def release(self) -> None:
        if not self._released:
            self._released = True
            await self._registry.release(self.identity.runtime_name)

    async def __aenter__(self) -> AdapterIdentity:
        return self.identity

    async def __aexit__(self, *_args: object) -> None:
        await self.release()


class AdapterRegistry:
    def __init__(self) -> None:
        self._entries: dict[str, _RegistryEntry] = {}
        self._lock = asyncio.Lock()

    async def ensure_name_available(self, identity: AdapterIdentity) -> RegistrySnapshot | None:
        async with self._lock:
            entry = self._entries.get(identity.runtime_name)
            if entry is None:
                return None
            if entry.identity.artifact_sha256 != identity.artifact_sha256:
                raise AdapterManagerError(
                    ErrorCode.ARTIFACT_INCOMPATIBLE,
                    "runtime LoRA name collides with a different full artifact hash",
                )
            return self._snapshot(entry)

    async def register_loaded(self, identity: AdapterIdentity) -> None:
        async with self._lock:
            existing = self._entries.get(identity.runtime_name)
            if (
                existing is not None
                and existing.identity.artifact_sha256 != identity.artifact_sha256
            ):
                raise AdapterManagerError(
                    ErrorCode.ARTIFACT_INCOMPATIBLE,
                    "runtime LoRA name collides with a different full artifact hash",
                )
            self._entries[identity.runtime_name] = _RegistryEntry(
                identity=identity,
                state="loaded",
                in_flight=0 if existing is None else existing.in_flight,
                last_used=time.monotonic(),
            )

    async def acquire(self, runtime_name: str) -> AdapterLease:
        async with self._lock:
            entry = self._entries.get(runtime_name)
            if entry is None or entry.state != "loaded":
                raise AdapterManagerError(
                    ErrorCode.ADAPTER_NOT_LOADED,
                    "requested adapter is not loaded on this Version 0 instance",
                )
            entry.in_flight += 1
            entry.last_used = time.monotonic()
            return AdapterLease(self, entry.identity)

    async def release(self, runtime_name: str) -> None:
        async with self._lock:
            entry = self._entries.get(runtime_name)
            if entry is None:
                return
            if entry.in_flight <= 0:
                raise RuntimeError("adapter in-flight reference count underflow")
            entry.in_flight -= 1
            entry.last_used = time.monotonic()

    async def begin_unload(self, runtime_name: str) -> AdapterIdentity | None:
        async with self._lock:
            entry = self._entries.get(runtime_name)
            if entry is None:
                return None
            if entry.in_flight > 0:
                raise AdapterManagerError(
                    ErrorCode.ADAPTER_IN_USE,
                    "adapter has in-flight generation requests",
                )
            if entry.state != "loaded":
                raise AdapterManagerError(
                    ErrorCode.ADAPTER_IN_USE,
                    "adapter state does not permit unload",
                )
            entry.state = "unloading"
            return entry.identity

    async def finish_unload(self, runtime_name: str, *, remove: bool) -> None:
        async with self._lock:
            entry = self._entries.get(runtime_name)
            if entry is None:
                return
            if remove:
                self._entries.pop(runtime_name, None)
            else:
                entry.state = "loaded"

    async def invalidate(self, runtime_name: str) -> None:
        async with self._lock:
            entry = self._entries.get(runtime_name)
            if entry is not None and entry.in_flight == 0:
                self._entries.pop(runtime_name, None)

    async def find_by_artifact(
        self,
        lora_id: str,
        artifact_sha256: str,
    ) -> RegistrySnapshot | None:
        async with self._lock:
            for entry in self._entries.values():
                if (
                    entry.identity.lora_id == lora_id
                    and entry.identity.artifact_sha256 == artifact_sha256
                ):
                    return self._snapshot(entry)
            return None

    async def snapshots(self) -> list[RegistrySnapshot]:
        async with self._lock:
            return [self._snapshot(entry) for entry in self._entries.values()]

    @staticmethod
    def _snapshot(entry: _RegistryEntry) -> RegistrySnapshot:
        return RegistrySnapshot(
            identity=entry.identity,
            state=entry.state,
            in_flight=entry.in_flight,
            last_used=entry.last_used,
        )


class SingleFlight(Generic[T]):
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._futures: dict[tuple[str, ...], asyncio.Future[T]] = {}

    async def do(
        self,
        key: tuple[str, ...],
        operation: Callable[[], Awaitable[T]],
    ) -> T:
        async with self._lock:
            future = self._futures.get(key)
            owner = future is None
            if future is None:
                future = asyncio.get_running_loop().create_future()
                self._futures[key] = future

        if not owner:
            return await asyncio.shield(future)

        try:
            result = await operation()
        except BaseException as error:
            if not future.done():
                future.set_exception(error)
                future.exception()
            raise
        else:
            future.set_result(result)
            return result
        finally:
            async with self._lock:
                if self._futures.get(key) is future:
                    self._futures.pop(key, None)
