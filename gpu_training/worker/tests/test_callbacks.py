from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from conftest import (
    JOB_ID,
    LORA_ID,
    USER_ID,
    FakeCallbackClient,
    FakeClock,
)

from training_worker.callbacks import (
    CallbackDispatcher,
    CallbackError,
    CallbackHttpError,
    build_callback,
)
from training_worker.contracts import parse_job_message
from training_worker.state import ArtifactIdentity

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
T0_ROOT = REPOSITORY_ROOT / "contracts" / "t0"
sys.path.insert(0, str(T0_ROOT))
import validate_callback_contracts as frozen_callbacks  # type: ignore[import-not-found]  # noqa: E402

ATTEMPT_ID = "00000000-0000-4000-8000-000000000007"
CALLBACK_ID = "00000000-0000-4000-8000-000000000008"


@pytest.mark.parametrize(
    ("status", "fields"),
    [
        ("running", {"stage": "training"}),
        (
            "succeeded",
            {
                "artifact": ArtifactIdentity(
                    uri=(f"s3://contract-fixture/adapters/{USER_ID}/{JOB_ID}/fixture-artifact-v1/"),
                    version="fixture-artifact-v1",
                    sha256="0" * 64,
                )
            },
        ),
        (
            "failed",
            {
                "error_code": "TRAINING_FAILED",
                "error_message": "Training worker stage failed.",
                "retryable": True,
            },
        ),
        ("canceled", {"cancel_reason": "user_requested"}),
    ],
)
def test_callback_builder_matches_frozen_t0_request_contract(
    job_message_bytes: bytes,
    status: str,
    fields: dict[str, object],
) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    event = build_callback(
        job=job,
        attempt_id=ATTEMPT_ID,
        callback_id=CALLBACK_ID,
        status=status,
        occurred_at=FakeClock().now(),
        **fields,  # type: ignore[arg-type]
    )

    callback = frozen_callbacks.validate_callback_request(
        event.exact_bytes,
        callback_path=job.callback_path,
        idempotency_key=event.callback_id,
        configured_bucket="contract-fixture",
        expected_job_id=JOB_ID,
        expected_user_id=USER_ID,
        expected_lora_id=LORA_ID,
    )

    assert callback["status"] == status


def test_callback_retry_reuses_exact_bytes_and_idempotency_key(
    job_message_bytes: bytes,
) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    event = build_callback(
        job=job,
        attempt_id=ATTEMPT_ID,
        callback_id=CALLBACK_ID,
        status="running",
        stage="validating",
        occurred_at=FakeClock().now(),
    )
    client = FakeCallbackClient(failures=[503, 429])
    delays: list[float] = []

    disposition = CallbackDispatcher(
        client,
        max_attempts=3,
        sleep=delays.append,
    ).send(job=job, event=event)

    assert disposition == "accepted"
    assert len(client.calls) == 3
    assert {call[1] for call in client.calls} == {CALLBACK_ID}
    assert {call[2] for call in client.calls} == {event.exact_bytes}
    assert delays == [1.0, 2.0]


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 409, 422])
def test_nonretryable_callback_http_status_stops_immediately(
    job_message_bytes: bytes,
    status_code: int,
) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    event = build_callback(
        job=job,
        attempt_id=ATTEMPT_ID,
        callback_id=CALLBACK_ID,
        status="running",
        stage="validating",
        occurred_at=FakeClock().now(),
    )
    client = FakeCallbackClient(failures=[status_code, 503])

    with pytest.raises(CallbackHttpError):
        CallbackDispatcher(client, max_attempts=3).send(job=job, event=event)

    assert len(client.calls) == 1


def test_ack_identity_mismatch_and_multiline_error_fail_closed(
    job_message_bytes: bytes,
) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    event = build_callback(
        job=job,
        attempt_id=ATTEMPT_ID,
        callback_id=CALLBACK_ID,
        status="running",
        stage="validating",
        occurred_at=FakeClock().now(),
    )

    class WrongAckClient:
        def post(self, *, path: str, idempotency_key: str, body: bytes) -> bytes:
            del path, idempotency_key, body
            return json.dumps(
                {
                    "schemaVersion": "training-status-ack-v1",
                    "callbackId": "00000000-0000-4000-8000-000000000099",
                    "jobId": JOB_ID,
                    "status": "running",
                    "disposition": "accepted",
                }
            ).encode()

    with pytest.raises(CallbackError, match="does not match"):
        CallbackDispatcher(WrongAckClient(), max_attempts=1).send(job=job, event=event)
    with pytest.raises(CallbackError, match="fields are invalid"):
        build_callback(
            job=job,
            attempt_id=ATTEMPT_ID,
            callback_id=CALLBACK_ID,
            status="failed",
            occurred_at=FakeClock().now(),
            error_code="INTERNAL_ERROR",
            error_message="private line one\nprivate line two",
            retryable=True,
        )
