"""Durable conditional S3 job state for cross-process replay ownership."""

from __future__ import annotations

import base64
import binascii
import json
from dataclasses import replace
from typing import Any, cast

from training_worker.aws_adapters import AwsAdapterError, _error_code
from training_worker.contracts import JobMessage
from training_worker.state import (
    ArtifactIdentity,
    JobPhase,
    JobState,
    StateConflict,
)

STATE_VERSION = "training-worker-state-v1"
MAX_STATE_BYTES = 262_144
STATE_FIELDS = {
    "schemaVersion",
    "jobId",
    "userId",
    "loraId",
    "adapterOutputPrefix",
    "attemptId",
    "phase",
    "revision",
    "leaseValid",
    "checkpointManifestUri",
    "checkpointPayloadUri",
    "checkpointSha256",
    "checkpointStep",
    "controlBodyBase64",
    "artifact",
    "callbackId",
    "callbackBodyBase64",
    "callbackAcknowledged",
    "terminalStatus",
    "terminalDetail",
}


class _StateNotFound(RuntimeError):
    pass


def _encoded(value: bytes | None) -> str | None:
    return base64.b64encode(value).decode("ascii") if value is not None else None


def _decoded(value: object, label: str) -> bytes | None:
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > MAX_STATE_BYTES * 2:
        raise StateConflict(f"{label} is invalid")
    try:
        return base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        raise StateConflict(f"{label} is invalid") from None


def _serialize(state: JobState) -> bytes:
    artifact: dict[str, str] | None = None
    if state.artifact is not None:
        artifact = {
            "uri": state.artifact.uri,
            "version": state.artifact.version,
            "sha256": state.artifact.sha256,
        }
    value = {
        "schemaVersion": STATE_VERSION,
        "jobId": state.job_id,
        "userId": state.user_id,
        "loraId": state.lora_id,
        "adapterOutputPrefix": state.adapter_output_prefix,
        "attemptId": state.attempt_id,
        "phase": state.phase.value,
        "revision": state.revision,
        "leaseValid": state.lease_valid,
        "checkpointManifestUri": state.checkpoint_manifest_uri,
        "checkpointPayloadUri": state.checkpoint_payload_uri,
        "checkpointSha256": state.checkpoint_sha256,
        "checkpointStep": state.checkpoint_step,
        "controlBodyBase64": _encoded(state.control_body),
        "artifact": artifact,
        "callbackId": state.callback_id,
        "callbackBodyBase64": _encoded(state.callback_body),
        "callbackAcknowledged": state.callback_acknowledged,
        "terminalStatus": state.terminal_status,
        "terminalDetail": state.terminal_detail,
    }
    payload = (json.dumps(value, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
    if len(payload) > MAX_STATE_BYTES:
        raise StateConflict("worker state exceeds its byte limit")
    return payload


def _optional_string(value: object, label: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise StateConflict(f"{label} is invalid")
    return value


def _deserialize(payload: bytes) -> JobState:
    if len(payload) > MAX_STATE_BYTES:
        raise StateConflict("worker state exceeds its byte limit")
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise StateConflict("worker state is invalid") from None
    if not isinstance(value, dict):
        raise StateConflict("worker state must be an object")
    state = cast(dict[str, Any], value)
    if set(state) != STATE_FIELDS or state["schemaVersion"] != STATE_VERSION:
        raise StateConflict("worker state fields or version differ")
    try:
        phase = JobPhase(state["phase"])
    except (TypeError, ValueError):
        raise StateConflict("worker state phase is invalid") from None
    revision = state["revision"]
    checkpoint_step = state["checkpointStep"]
    if (
        not isinstance(revision, int)
        or isinstance(revision, bool)
        or revision < 0
        or (
            checkpoint_step is not None
            and (
                not isinstance(checkpoint_step, int)
                or isinstance(checkpoint_step, bool)
                or checkpoint_step < 0
            )
        )
        or not isinstance(state["leaseValid"], bool)
        or not isinstance(state["callbackAcknowledged"], bool)
    ):
        raise StateConflict("worker state scalar fields are invalid")
    required_strings = [
        "jobId",
        "userId",
        "loraId",
        "adapterOutputPrefix",
        "attemptId",
    ]
    if not all(isinstance(state[field], str) and state[field] for field in required_strings):
        raise StateConflict("worker state identity is invalid")
    artifact_value = state["artifact"]
    artifact: ArtifactIdentity | None = None
    if artifact_value is not None:
        if (
            not isinstance(artifact_value, dict)
            or set(artifact_value) != {"uri", "version", "sha256"}
            or not all(
                isinstance(artifact_value[field], str) and artifact_value[field]
                for field in artifact_value
            )
        ):
            raise StateConflict("worker artifact state is invalid")
        artifact = ArtifactIdentity(
            uri=artifact_value["uri"],
            version=artifact_value["version"],
            sha256=artifact_value["sha256"],
        )
    return JobState(
        job_id=state["jobId"],
        user_id=state["userId"],
        lora_id=state["loraId"],
        adapter_output_prefix=state["adapterOutputPrefix"],
        attempt_id=state["attemptId"],
        phase=phase,
        revision=revision,
        lease_valid=state["leaseValid"],
        checkpoint_manifest_uri=_optional_string(
            state["checkpointManifestUri"],
            "checkpointManifestUri",
        ),
        checkpoint_payload_uri=_optional_string(
            state["checkpointPayloadUri"],
            "checkpointPayloadUri",
        ),
        checkpoint_sha256=_optional_string(
            state["checkpointSha256"],
            "checkpointSha256",
        ),
        checkpoint_step=checkpoint_step,
        control_body=_decoded(state["controlBodyBase64"], "controlBodyBase64"),
        artifact=artifact,
        callback_id=_optional_string(state["callbackId"], "callbackId"),
        callback_body=_decoded(state["callbackBodyBase64"], "callbackBodyBase64"),
        callback_acknowledged=state["callbackAcknowledged"],
        terminal_status=_optional_string(state["terminalStatus"], "terminalStatus"),
        terminal_detail=_optional_string(state["terminalDetail"], "terminalDetail"),
    )


class S3JobStateStore:
    """Use If-None-Match/If-Match to model one durable job ownership record."""

    def __init__(
        self,
        *,
        client: Any,
        bucket: str,
        kms_key_arn: str,
    ) -> None:
        self._client = client
        self._bucket = bucket
        self._kms_key_arn = kms_key_arn
        self._etags: dict[str, str] = {}

    def _key(self, job_id: str) -> str:
        return f"checkpoints/{job_id}/worker_state.json"

    def _put(
        self,
        *,
        key: str,
        payload: bytes,
        if_none_match: str | None = None,
        if_match: str | None = None,
    ) -> str:
        arguments: dict[str, object] = {
            "Bucket": self._bucket,
            "Key": key,
            "Body": payload,
            "ContentLength": len(payload),
            "ServerSideEncryption": "aws:kms",
            "SSEKMSKeyId": self._kms_key_arn,
        }
        if if_none_match is not None:
            arguments["IfNoneMatch"] = if_none_match
        if if_match is not None:
            arguments["IfMatch"] = if_match
        response = self._client.put_object(**arguments)
        etag = response.get("ETag")
        if not isinstance(etag, str) or not etag:
            raise AwsAdapterError("S3 state write returned no ETag")
        return etag

    def _read(self, job_id: str) -> JobState:
        try:
            response = self._client.get_object(
                Bucket=self._bucket,
                Key=self._key(job_id),
            )
            content_length = response.get("ContentLength")
            if (
                not isinstance(content_length, int)
                or isinstance(content_length, bool)
                or not 0 < content_length <= MAX_STATE_BYTES
            ):
                raise StateConflict("worker state object size is invalid")
            payload = response["Body"].read(MAX_STATE_BYTES + 1)
            etag = response.get("ETag")
        except StateConflict:
            raise
        except Exception as error:
            if _error_code(error) in {"404", "NoSuchKey", "NotFound"}:
                raise _StateNotFound from None
            raise AwsAdapterError("S3 state read failed") from None
        if (
            not isinstance(payload, bytes)
            or len(payload) != content_length
            or not isinstance(etag, str)
            or not etag
        ):
            raise StateConflict("worker state object response is invalid")
        state = _deserialize(payload)
        if state.job_id != job_id:
            raise StateConflict("worker state key and jobId differ")
        self._etags[job_id] = etag
        return state

    def acquire(self, job: JobMessage, *, attempt_id: str) -> tuple[JobState, bool]:
        state = JobState(
            job_id=job.job_id,
            user_id=job.user_id,
            lora_id=job.lora_id,
            adapter_output_prefix=job.adapter_output_prefix,
            attempt_id=attempt_id,
            phase=JobPhase.OWNED,
            revision=0,
        )
        try:
            etag = self._put(
                key=self._key(job.job_id),
                payload=_serialize(state),
                if_none_match="*",
            )
        except Exception as error:
            if _error_code(error) not in {
                "PreconditionFailed",
                "ConditionalRequestConflict",
            }:
                if isinstance(error, (AwsAdapterError, StateConflict)):
                    raise
                raise AwsAdapterError("S3 state ownership create failed") from None
            try:
                current = self._read(job.job_id)
            except _StateNotFound:
                raise AwsAdapterError("S3 state disappeared after ownership conflict") from None
            if (
                current.user_id != job.user_id
                or current.lora_id != job.lora_id
                or current.adapter_output_prefix != job.adapter_output_prefix
            ):
                raise StateConflict(
                    "jobId was reused with a conflicting immutable identity"
                ) from None
            return current, False
        self._etags[job.job_id] = etag
        return state, True

    def save(self, state: JobState, *, expected_revision: int) -> JobState:
        if state.revision != expected_revision:
            raise StateConflict("candidate state revision differs")
        etag = self._etags.get(state.job_id)
        if etag is None:
            try:
                current = self._read(state.job_id)
            except _StateNotFound:
                raise StateConflict("job state disappeared") from None
            if current.revision != expected_revision:
                raise StateConflict("job state revision changed")
            etag = self._etags[state.job_id]
        updated = replace(state, revision=expected_revision + 1)
        try:
            new_etag = self._put(
                key=self._key(state.job_id),
                payload=_serialize(updated),
                if_match=etag,
            )
        except Exception as error:
            if _error_code(error) in {
                "PreconditionFailed",
                "ConditionalRequestConflict",
            }:
                raise StateConflict("job state conditional write conflicted") from None
            if isinstance(error, (AwsAdapterError, StateConflict)):
                raise
            raise AwsAdapterError("S3 state conditional write failed") from None
        self._etags[state.job_id] = new_etag
        return updated

    def get(self, job_id: str) -> JobState | None:
        try:
            return self._read(job_id)
        except _StateNotFound:
            return None
