"""Typed external boundaries for the local Training worker core."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class ReceivedMessage:
    message_id: str
    receipt_handle: str
    body: bytes


@runtime_checkable
class QueuePort(Protocol):
    def receive_one(self, *, wait_seconds: int) -> ReceivedMessage | None:
        """Long-poll for at most one queue message."""
        ...

    def change_visibility(self, receipt_handle: str, *, timeout_seconds: int) -> None:
        """Renew one receipt's visibility timeout."""
        ...

    def delete(self, receipt_handle: str) -> None:
        """Delete one resolved queue receipt."""
        ...


@runtime_checkable
class InstanceProtectionPort(Protocol):
    def set_protected(self, protected: bool) -> None:
        """Set or clear Training instance scale-in protection."""
        ...


@runtime_checkable
class ObjectStorePort(Protocol):
    def read_bytes(self, uri: str, *, max_bytes: int) -> bytes:
        """Read one bounded exact object."""
        ...

    def write_new_bytes(self, uri: str, payload: bytes) -> None:
        """Create one immutable exact-byte object."""
        ...

    def exists(self, uri: str) -> bool:
        """Return whether an object exists."""
        ...


@runtime_checkable
class CallbackClientPort(Protocol):
    def post(
        self,
        *,
        path: str,
        idempotency_key: str,
        body: bytes,
    ) -> bytes:
        """Post exact callback bytes and return exact acknowledgement bytes."""
        ...


@runtime_checkable
class ControlClientPort(Protocol):
    def get(self, *, job_id: str) -> bytes:
        """Return exact authoritative control response bytes."""
        ...


@runtime_checkable
class ClockPort(Protocol):
    def monotonic(self) -> float:
        """Return monotonic seconds."""
        ...

    def now(self) -> datetime:
        """Return a timezone-aware current timestamp."""
        ...


@runtime_checkable
class IdFactoryPort(Protocol):
    def new_uuid(self) -> str:
        """Return one canonical UUID for an attempt or callback identity."""
        ...


EventField = str | int | float | bool | None


@runtime_checkable
class EventLoggerPort(Protocol):
    def emit(
        self,
        *,
        event: str,
        level: str,
        stage: str,
        job_id: str | None = None,
        attempt_id: str | None = None,
        training_log_prefix: str | None = None,
        fields: Mapping[str, EventField] | None = None,
    ) -> None:
        """Write one content-free structured event to stdout and optional archive."""
        ...

    def flush(self, *, job_id: str, attempt_id: str) -> bool:
        """Try to archive pending events without raising into job correctness."""
        ...


@dataclass(frozen=True, slots=True)
class TrainerOutput:
    adapter_files: Mapping[str, bytes]
    evaluation_summary: Mapping[str, str | int | float | bool | None]


class TrainerInterrupted(RuntimeError):
    """Recoverable trainer interruption with an exact local checkpoint payload."""

    def __init__(self, *, step: int, checkpoint_bytes: bytes) -> None:
        self.step = step
        self.checkpoint_bytes = checkpoint_bytes
        super().__init__("trainer interrupted at a recoverable boundary")


class TrainerFailed(RuntimeError):
    """Non-recoverable trainer failure with no source-content message."""


@dataclass(frozen=True, slots=True)
class TrainerProgress:
    global_step: int
    epoch: float | None = None
    loss: float | None = None
    learning_rate: float | None = None
    grad_norm: float | None = None
    gpu_memory_allocated_bytes: int | None = None
    gpu_memory_reserved_bytes: int | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.global_step, int)
            or isinstance(self.global_step, bool)
            or self.global_step < 0
        ):
            raise ValueError("global_step must be a non-negative integer")
        for label, value in {
            "epoch": self.epoch,
            "loss": self.loss,
            "learning_rate": self.learning_rate,
            "grad_norm": self.grad_norm,
        }.items():
            if value is not None and (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise ValueError(f"{label} must be a finite number when present")
        for label, value in {
            "gpu_memory_allocated_bytes": self.gpu_memory_allocated_bytes,
            "gpu_memory_reserved_bytes": self.gpu_memory_reserved_bytes,
        }.items():
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value < 0
            ):
                raise ValueError(f"{label} must be a non-negative integer when present")


@runtime_checkable
class TrainerPort(Protocol):
    def train(
        self,
        *,
        dataset_bytes: bytes,
        resume_checkpoint: bytes | None,
        safe_point: Callable[[], None],
        progress: Callable[[TrainerProgress], None],
    ) -> TrainerOutput:
        """Run one local trainer and return uncommitted adapter/evaluation bytes."""
        ...
