"""Immutable checkpoint commit records and resume validation."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

from training_worker.ports import ObjectStorePort

CHECKPOINT_VERSION = "training-checkpoint-v1"
PROFILE = "qwen-7b-qlora-v1"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class CheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be committed or resumed safely."""


@dataclass(frozen=True, slots=True)
class CheckpointIdentity:
    manifest_uri: str
    payload_uri: str
    payload_sha256: str
    step: int


def _json_document(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        raise CheckpointError("checkpoint timestamp must include a timezone")
    return value.isoformat()


class CheckpointManager:
    """Write payload first and an immutable manifest commit record last."""

    def __init__(self, store: ObjectStorePort) -> None:
        self._store = store

    def save(
        self,
        *,
        prefix: str,
        job_id: str,
        attempt_id: str,
        step: int,
        payload: bytes,
        created_at: datetime,
    ) -> CheckpointIdentity:
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise CheckpointError("checkpoint step must be a non-negative integer")
        if not payload:
            raise CheckpointError("checkpoint payload must not be empty")
        child = f"step-{step:012d}"
        payload_uri = f"{prefix}{child}/checkpoint.bin"
        manifest_uri = f"{prefix}{child}/checkpoint_manifest.json"
        payload_sha256 = hashlib.sha256(payload).hexdigest()
        manifest = {
            "schemaVersion": CHECKPOINT_VERSION,
            "jobId": job_id,
            "attemptId": attempt_id,
            "profile": PROFILE,
            "step": step,
            "payloadFile": "checkpoint.bin",
            "payloadSha256": payload_sha256,
            "createdAt": _timestamp(created_at),
        }
        self._store.write_new_bytes(payload_uri, payload)
        self._store.write_new_bytes(manifest_uri, _json_document(manifest))
        return CheckpointIdentity(
            manifest_uri=manifest_uri,
            payload_uri=payload_uri,
            payload_sha256=payload_sha256,
            step=step,
        )

    def load(
        self,
        *,
        identity: CheckpointIdentity,
        expected_job_id: str,
        max_payload_bytes: int,
    ) -> bytes:
        if not self._store.exists(identity.manifest_uri):
            raise CheckpointError("checkpoint manifest is not committed")
        manifest_bytes = self._store.read_bytes(identity.manifest_uri, max_bytes=65_536)
        try:
            value = json.loads(manifest_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise CheckpointError("checkpoint manifest is invalid") from None
        if not isinstance(value, dict):
            raise CheckpointError("checkpoint manifest must be an object")
        manifest = cast(dict[str, Any], value)
        expected_fields = {
            "schemaVersion",
            "jobId",
            "attemptId",
            "profile",
            "step",
            "payloadFile",
            "payloadSha256",
            "createdAt",
        }
        if set(manifest) != expected_fields:
            raise CheckpointError("checkpoint manifest fields differ")
        if (
            manifest["schemaVersion"] != CHECKPOINT_VERSION
            or manifest["jobId"] != expected_job_id
            or manifest["profile"] != PROFILE
            or manifest["step"] != identity.step
            or manifest["payloadFile"] != "checkpoint.bin"
            or manifest["payloadSha256"] != identity.payload_sha256
            or not isinstance(manifest["payloadSha256"], str)
            or SHA256_PATTERN.fullmatch(manifest["payloadSha256"]) is None
        ):
            raise CheckpointError("checkpoint identity is incompatible")
        payload = self._store.read_bytes(
            identity.payload_uri,
            max_bytes=max_payload_bytes,
        )
        if hashlib.sha256(payload).hexdigest() != identity.payload_sha256:
            raise CheckpointError("checkpoint payload checksum mismatch")
        return payload
