from __future__ import annotations

from dataclasses import replace

import pytest

from training_worker.contracts import parse_job_message
from training_worker.state import (
    InMemoryJobStateStore,
    JobPhase,
    StateConflict,
    transition,
)

ATTEMPT_ID = "00000000-0000-4000-8000-000000000007"


def test_job_id_and_output_prefix_acquire_one_owner(job_message_bytes: bytes) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    store = InMemoryJobStateStore()

    first, created = store.acquire(job, attempt_id=ATTEMPT_ID)
    duplicate, duplicate_created = store.acquire(
        job,
        attempt_id="00000000-0000-4000-8000-000000000008",
    )

    assert created
    assert not duplicate_created
    assert duplicate == first
    assert duplicate.attempt_id == ATTEMPT_ID


def test_conflicting_duplicate_identity_is_rejected(job_message_bytes: bytes) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    store = InMemoryJobStateStore()
    store.acquire(job, attempt_id=ATTEMPT_ID)
    conflicting = replace(
        job,
        adapter_output_prefix=(
            f"s3://contract-fixture/adapters/{job.user_id}/00000000-0000-4000-8000-000000000099/"
        ),
    )

    with pytest.raises(StateConflict, match="conflicting immutable identity"):
        store.acquire(conflicting, attempt_id=ATTEMPT_ID)


def test_state_updates_are_optimistic_and_transitions_are_closed(
    job_message_bytes: bytes,
) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    store = InMemoryJobStateStore()
    state, _ = store.acquire(job, attempt_id=ATTEMPT_ID)
    running = store.save(
        transition(state, JobPhase.RUNNING),
        expected_revision=0,
    )

    assert running.revision == 1
    assert running.phase is JobPhase.RUNNING
    with pytest.raises(StateConflict, match="revision changed"):
        store.save(
            transition(state, JobPhase.FAILED),
            expected_revision=0,
        )
    with pytest.raises(StateConflict, match="invalid job phase transition"):
        transition(running, JobPhase.RESOLVED)
