"""Optimistic job ownership and replay state."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from training_worker.contracts import JobMessage


class StateConflict(RuntimeError):
    """Raised when duplicate work conflicts with the immutable job identity."""


class JobPhase(StrEnum):
    OWNED = "owned"
    RUNNING = "running"
    CHECKPOINTED = "checkpointed"
    PUBLISHED = "published"
    CALLBACK_PENDING = "callback-pending"
    RESOLVED = "resolved"
    EXTERNALLY_RESOLVED = "externally-resolved"
    FAILED = "failed"
    CANCELED = "canceled"


TERMINAL_PHASES = {
    JobPhase.RESOLVED,
    JobPhase.EXTERNALLY_RESOLVED,
    JobPhase.FAILED,
    JobPhase.CANCELED,
}


@dataclass(frozen=True, slots=True)
class ArtifactIdentity:
    uri: str
    version: str
    sha256: str


@dataclass(frozen=True, slots=True)
class JobState:
    job_id: str
    user_id: str
    lora_id: str
    adapter_output_prefix: str
    attempt_id: str
    phase: JobPhase
    revision: int
    lease_valid: bool = True
    checkpoint_manifest_uri: str | None = None
    checkpoint_payload_uri: str | None = None
    checkpoint_sha256: str | None = None
    checkpoint_step: int | None = None
    control_body: bytes | None = None
    artifact: ArtifactIdentity | None = None
    callback_id: str | None = None
    callback_body: bytes | None = None
    callback_acknowledged: bool = False
    terminal_status: str | None = None
    terminal_detail: str | None = None


@runtime_checkable
class JobStateStore(Protocol):
    def acquire(self, job: JobMessage, *, attempt_id: str) -> tuple[JobState, bool]:
        """Return state and whether this call created ownership."""
        ...

    def save(self, state: JobState, *, expected_revision: int) -> JobState:
        """Optimistically persist one state transition."""
        ...

    def get(self, job_id: str) -> JobState | None:
        """Read current state."""
        ...


class InMemoryJobStateStore:
    """Deterministic local fake modeling a future durable conditional store."""

    def __init__(self) -> None:
        self._states: dict[str, JobState] = {}

    def acquire(self, job: JobMessage, *, attempt_id: str) -> tuple[JobState, bool]:
        current = self._states.get(job.job_id)
        if current is not None:
            if (
                current.user_id != job.user_id
                or current.lora_id != job.lora_id
                or current.adapter_output_prefix != job.adapter_output_prefix
            ):
                raise StateConflict("jobId was reused with a conflicting immutable identity")
            return current, False
        state = JobState(
            job_id=job.job_id,
            user_id=job.user_id,
            lora_id=job.lora_id,
            adapter_output_prefix=job.adapter_output_prefix,
            attempt_id=attempt_id,
            phase=JobPhase.OWNED,
            revision=0,
        )
        self._states[job.job_id] = state
        return state, True

    def save(self, state: JobState, *, expected_revision: int) -> JobState:
        current = self._states.get(state.job_id)
        if current is None or current.revision != expected_revision:
            raise StateConflict("job state revision changed")
        updated = replace(state, revision=expected_revision + 1)
        self._states[state.job_id] = updated
        return updated

    def get(self, job_id: str) -> JobState | None:
        return self._states.get(job_id)


def transition(state: JobState, phase: JobPhase, **changes: Any) -> JobState:
    allowed = {
        JobPhase.OWNED: {
            JobPhase.RUNNING,
            JobPhase.EXTERNALLY_RESOLVED,
            JobPhase.FAILED,
            JobPhase.CANCELED,
        },
        JobPhase.RUNNING: {
            JobPhase.CHECKPOINTED,
            JobPhase.PUBLISHED,
            JobPhase.EXTERNALLY_RESOLVED,
            JobPhase.FAILED,
            JobPhase.CANCELED,
        },
        JobPhase.CHECKPOINTED: {
            JobPhase.RUNNING,
            JobPhase.PUBLISHED,
            JobPhase.EXTERNALLY_RESOLVED,
            JobPhase.FAILED,
            JobPhase.CANCELED,
        },
        JobPhase.PUBLISHED: {JobPhase.CALLBACK_PENDING},
        JobPhase.CALLBACK_PENDING: {JobPhase.RESOLVED},
        JobPhase.RESOLVED: set(),
        JobPhase.EXTERNALLY_RESOLVED: set(),
        JobPhase.FAILED: {JobPhase.CALLBACK_PENDING},
        JobPhase.CANCELED: {JobPhase.CALLBACK_PENDING},
    }
    if phase not in allowed[state.phase]:
        raise StateConflict(f"invalid job phase transition {state.phase} -> {phase}")
    return replace(state, phase=phase, **changes)
