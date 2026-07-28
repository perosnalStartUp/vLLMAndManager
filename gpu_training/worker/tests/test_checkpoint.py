from __future__ import annotations

import json

import pytest
from conftest import JOB_ID, FakeClock, FakeObjectStore

from training_worker.checkpoint import (
    CheckpointError,
    CheckpointIdentity,
    CheckpointManager,
)

ATTEMPT_ID = "00000000-0000-4000-8000-000000000007"
PREFIX = f"s3://contract-fixture/checkpoints/{JOB_ID}/"


def test_checkpoint_payload_is_written_before_commit_manifest_and_reloads() -> None:
    store = FakeObjectStore()
    manager = CheckpointManager(store)
    identity = manager.save(
        prefix=PREFIX,
        job_id=JOB_ID,
        attempt_id=ATTEMPT_ID,
        step=12,
        payload=b"synthetic-checkpoint",
        created_at=FakeClock().now(),
    )

    writes = [uri for operation, uri in store.operations if operation == "write"]
    assert writes == [identity.payload_uri, identity.manifest_uri]
    assert (
        manager.load(
            identity=identity,
            expected_job_id=JOB_ID,
            max_payload_bytes=1_024,
        )
        == b"synthetic-checkpoint"
    )


def test_incomplete_corrupt_and_wrong_profile_checkpoints_fail_closed() -> None:
    store = FakeObjectStore()
    manager = CheckpointManager(store)
    identity = manager.save(
        prefix=PREFIX,
        job_id=JOB_ID,
        attempt_id=ATTEMPT_ID,
        step=12,
        payload=b"synthetic-checkpoint",
        created_at=FakeClock().now(),
    )
    manifest_bytes = store.objects.pop(identity.manifest_uri)

    with pytest.raises(CheckpointError, match="manifest is not committed"):
        manager.load(
            identity=identity,
            expected_job_id=JOB_ID,
            max_payload_bytes=1_024,
        )

    manifest = json.loads(manifest_bytes)
    manifest["profile"] = "wrong-profile"
    store.objects[identity.manifest_uri] = json.dumps(manifest).encode()
    with pytest.raises(CheckpointError, match="identity is incompatible"):
        manager.load(
            identity=identity,
            expected_job_id=JOB_ID,
            max_payload_bytes=1_024,
        )

    store.objects[identity.manifest_uri] = manifest_bytes
    store.objects[identity.payload_uri] = b"corrupt"
    with pytest.raises(CheckpointError, match="checksum mismatch"):
        manager.load(
            identity=identity,
            expected_job_id=JOB_ID,
            max_payload_bytes=1_024,
        )


def test_checkpoint_identity_cannot_substitute_another_job() -> None:
    store = FakeObjectStore()
    manager = CheckpointManager(store)
    identity = manager.save(
        prefix=PREFIX,
        job_id=JOB_ID,
        attempt_id=ATTEMPT_ID,
        step=1,
        payload=b"checkpoint",
        created_at=FakeClock().now(),
    )
    changed = CheckpointIdentity(
        manifest_uri=identity.manifest_uri,
        payload_uri=identity.payload_uri,
        payload_sha256=identity.payload_sha256,
        step=identity.step,
    )

    with pytest.raises(CheckpointError, match="identity is incompatible"):
        manager.load(
            identity=changed,
            expected_job_id="00000000-0000-4000-8000-000000000099",
            max_payload_bytes=1_024,
        )
