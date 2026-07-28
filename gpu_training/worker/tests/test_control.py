from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import JOB_ID, control_bytes

from training_worker.contracts import parse_job_message
from training_worker.control import ControlCheckError, ControlTracker, parse_control

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
T0_ROOT = REPOSITORY_ROOT / "contracts" / "t0"


@pytest.mark.parametrize("filename", ["continue.json", "cancel.json", "terminal.json"])
def test_frozen_control_fixtures_parse(filename: str, job_message_bytes: bytes) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    snapshot = parse_control(
        (T0_ROOT / "examples" / "control" / filename).read_bytes(),
        job,
    )

    assert snapshot.action == filename.removesuffix(".json")


def test_repeated_revision_requires_exact_bytes(job_message_bytes: bytes) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    tracker = ControlTracker(job)
    first_bytes = control_bytes(revision=1)
    first = tracker.observe(first_bytes)

    assert tracker.observe(first_bytes) is first
    changed = json.loads(first_bytes)
    changed["updatedAt"] = "2026-07-27T20:00:01-04:00"
    with pytest.raises(ControlCheckError, match="changed exact bytes"):
        tracker.observe(json.dumps(changed).encode())


def test_cancel_cannot_revert_and_revision_cannot_move_backward(
    job_message_bytes: bytes,
) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    tracker = ControlTracker(job)
    tracker.observe(control_bytes(revision=1))
    tracker.observe(
        control_bytes(
            revision=2,
            action="cancel",
            cancelReason="user_requested",
            cancelRequestedAt="2026-07-27T19:59:00-04:00",
        )
    )

    with pytest.raises(ControlCheckError, match="cannot revert"):
        tracker.observe(control_bytes(revision=3))
    with pytest.raises(ControlCheckError, match="moved backward"):
        tracker.observe(control_bytes(revision=1))


def test_terminal_identity_is_immutable(job_message_bytes: bytes) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    tracker = ControlTracker(job)
    tracker.observe(
        control_bytes(
            revision=3,
            action="terminal",
            status="canceled",
            terminalEventId="00000000-0000-4000-8000-00000000000b",
        )
    )

    with pytest.raises(ControlCheckError, match="terminal control identity changed"):
        tracker.observe(
            control_bytes(
                revision=4,
                action="terminal",
                status="failed",
                terminalEventId="00000000-0000-4000-8000-00000000000c",
            )
        )


def test_control_errors_do_not_echo_response_content(job_message_bytes: bytes) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    private = b"private-response-content"

    with pytest.raises(ControlCheckError) as captured:
        parse_control(private, job)

    assert "private-response-content" not in str(captured.value)
    assert captured.value.__cause__ is None
    assert job.job_id == JOB_ID
