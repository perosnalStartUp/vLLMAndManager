from __future__ import annotations

import json
from io import BytesIO
from typing import Any

import pytest
from conftest import JOB_BYTES, JOB_ID

from training_worker.aws_state import S3JobStateStore
from training_worker.contracts import parse_job_message
from training_worker.state import (
    JobPhase,
    StateConflict,
    transition,
)


class FakeAwsError(RuntimeError):
    def __init__(self, code: str) -> None:
        self.response = {"Error": {"Code": code}}
        super().__init__("synthetic S3 error")


class ConditionalS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], tuple[bytes, str]] = {}
        self.version = 1
        self.put_calls: list[dict[str, Any]] = []

    def put_object(self, **kwargs: Any) -> dict[str, str]:
        self.put_calls.append(kwargs)
        identity = (kwargs["Bucket"], kwargs["Key"])
        current = self.objects.get(identity)
        if kwargs.get("IfNoneMatch") == "*" and current is not None:
            raise FakeAwsError("PreconditionFailed")
        if "IfMatch" in kwargs and (current is None or current[1] != kwargs["IfMatch"]):
            raise FakeAwsError("PreconditionFailed")
        etag = f'"etag-{self.version}"'
        self.version += 1
        self.objects[identity] = (kwargs["Body"], etag)
        return {"ETag": etag}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        identity = (Bucket, Key)
        if identity not in self.objects:
            raise FakeAwsError("NoSuchKey")
        payload, etag = self.objects[identity]
        return {
            "ContentLength": len(payload),
            "Body": BytesIO(payload),
            "ETag": etag,
        }


def _store(client: ConditionalS3) -> S3JobStateStore:
    return S3JobStateStore(
        client=client,
        bucket="personal-lora-dev",
        kms_key_arn=("arn:aws:kms:us-east-1:123456789012:key/00000000-0000-4000-8000-000000000007"),
    )


def test_state_acquire_is_create_only_kms_encrypted_and_cross_process_replayable() -> None:
    client = ConditionalS3()
    first_store = _store(client)
    job = parse_job_message(JOB_BYTES, "contract-fixture")

    owned, created = first_store.acquire(
        job,
        attempt_id="00000000-0000-4000-8000-000000000007",
    )
    assert created is True
    assert owned.phase is JobPhase.OWNED
    create = client.put_calls[0]
    assert create["IfNoneMatch"] == "*"
    assert create["ServerSideEncryption"] == "aws:kms"

    running = first_store.save(
        transition(
            owned,
            JobPhase.RUNNING,
            control_body=b'{"revision":1}',
        ),
        expected_revision=0,
    )
    assert running.revision == 1

    second_store = _store(client)
    replayed, replay_created = second_store.acquire(
        job,
        attempt_id="00000000-0000-4000-8000-000000000099",
    )
    assert replay_created is False
    assert replayed == running
    assert replayed.attempt_id == "00000000-0000-4000-8000-000000000007"


def test_state_conditional_revision_conflict_fails_closed() -> None:
    client = ConditionalS3()
    job = parse_job_message(JOB_BYTES, "contract-fixture")
    left = _store(client)
    owned, _ = left.acquire(
        job,
        attempt_id="00000000-0000-4000-8000-000000000007",
    )
    right = _store(client)
    stale, _ = right.acquire(
        job,
        attempt_id="00000000-0000-4000-8000-000000000008",
    )

    left.save(
        transition(owned, JobPhase.RUNNING),
        expected_revision=0,
    )
    with pytest.raises(StateConflict, match="conditional write"):
        right.save(
            transition(stale, JobPhase.RUNNING),
            expected_revision=0,
        )


def test_state_round_trips_exact_callback_and_artifact_bytes() -> None:
    client = ConditionalS3()
    job = parse_job_message(JOB_BYTES, "contract-fixture")
    store = _store(client)
    owned, _ = store.acquire(
        job,
        attempt_id="00000000-0000-4000-8000-000000000007",
    )
    running = store.save(
        transition(owned, JobPhase.RUNNING),
        expected_revision=0,
    )
    failed = store.save(
        transition(
            running,
            JobPhase.FAILED,
            terminal_status="failed",
            terminal_detail="INTERNAL_ERROR",
        ),
        expected_revision=1,
    )
    callback = b'{"privateFieldIsNeverLogged":"exact callback bytes"}\n'
    pending = store.save(
        transition(
            failed,
            JobPhase.CALLBACK_PENDING,
            callback_id="00000000-0000-4000-8000-000000000008",
            callback_body=callback,
        ),
        expected_revision=2,
    )

    reloaded = _store(client).get(JOB_ID)

    assert reloaded == pending
    assert reloaded is not None
    assert reloaded.callback_body == callback


def test_state_tamper_or_cross_identity_is_rejected() -> None:
    client = ConditionalS3()
    job = parse_job_message(JOB_BYTES, "contract-fixture")
    store = _store(client)
    store.acquire(
        job,
        attempt_id="00000000-0000-4000-8000-000000000007",
    )
    identity = (
        "personal-lora-dev",
        f"checkpoints/{JOB_ID}/worker_state.json",
    )
    payload, etag = client.objects[identity]
    value = json.loads(payload)
    value["jobId"] = "00000000-0000-4000-8000-000000000099"
    changed = (json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n").encode()
    client.objects[identity] = (changed, etag)

    with pytest.raises(StateConflict, match="key and jobId"):
        _store(client).get(JOB_ID)
