"""Exact-byte T0-03 callback construction, acknowledgement and retry."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

from training_worker.contracts import JobMessage, canonical_uuid
from training_worker.ports import CallbackClientPort
from training_worker.state import ArtifactIdentity

CALLBACK_VERSION = "training-status-callback-v1"
ACK_VERSION = "training-status-ack-v1"
MAX_CALLBACK_BYTES = 65_536
MAX_ACK_BYTES = 16_384
RETRYABLE_HTTP = {408, 425, 429}
ERROR_CODES = {
    "INVALID_JOB",
    "INVALID_DATASET",
    "MODEL_INCOMPATIBLE",
    "OWNERSHIP_LOST",
    "TRAINING_FAILED",
    "EVALUATION_FAILED",
    "ARTIFACT_PUBLICATION_FAILED",
    "CANCEL_CHECK_FAILED",
    "INTERNAL_ERROR",
}
CANCEL_REASONS = {"user_requested", "administrative", "superseded"}


class CallbackError(RuntimeError):
    """Raised when callback delivery cannot be acknowledged safely."""


class CallbackHttpError(CallbackError):
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"callback HTTP status {status_code}")


class CallbackTransportError(CallbackError):
    """Retryable callback transport failure with no response status."""


@dataclass(frozen=True, slots=True)
class CallbackEvent:
    callback_id: str
    status: str
    exact_bytes: bytes


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        raise CallbackError("callback timestamp must include a timezone")
    return value.isoformat()


def _render(value: object) -> bytes:
    payload = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    if len(payload) > MAX_CALLBACK_BYTES:
        raise CallbackError("callback exceeds the byte limit")
    return payload


def build_callback(
    *,
    job: JobMessage,
    attempt_id: str,
    callback_id: str,
    status: str,
    occurred_at: datetime,
    stage: str | None = None,
    artifact: ArtifactIdentity | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
    retryable: bool | None = None,
    cancel_reason: str | None = None,
) -> CallbackEvent:
    canonical_uuid(attempt_id, "attemptId")
    canonical_uuid(callback_id, "callbackId")
    body: dict[str, object] = {
        "schemaVersion": CALLBACK_VERSION,
        "callbackId": callback_id,
        "jobId": job.job_id,
        "userId": job.user_id,
        "loraId": job.lora_id,
        "attemptId": attempt_id,
        "status": status,
        "occurredAt": _timestamp(occurred_at),
    }
    if status == "running":
        if stage not in {"validating", "dataset", "training", "evaluating", "publishing"}:
            raise CallbackError("running callback stage is invalid")
        body["stage"] = stage
    elif status == "succeeded":
        if artifact is None:
            raise CallbackError("successful callback requires an artifact")
        expected_uri = f"{job.adapter_output_prefix}{artifact.version}/"
        if artifact.uri != expected_uri:
            raise CallbackError("successful callback artifact URI is not canonical")
        body.update(
            {
                "adapterS3Uri": artifact.uri,
                "artifactVersion": artifact.version,
                "artifactSha256": artifact.sha256,
            }
        )
    elif status == "failed":
        if (
            error_code not in ERROR_CODES
            or not isinstance(error_message, str)
            or not error_message
            or len(error_message.encode("utf-8")) > 2_048
            or any(ord(character) < 32 for character in error_message)
            or not isinstance(retryable, bool)
        ):
            raise CallbackError("failed callback fields are invalid")
        body.update(
            {
                "errorCode": error_code,
                "errorMessage": error_message,
                "retryable": retryable,
            }
        )
    elif status == "canceled":
        if cancel_reason not in CANCEL_REASONS:
            raise CallbackError("canceled callback reason is invalid")
        body["cancelReason"] = cancel_reason
    else:
        raise CallbackError("callback status is invalid")
    return CallbackEvent(
        callback_id=callback_id,
        status=status,
        exact_bytes=_render(body),
    )


def _parse_ack(payload: bytes, event: CallbackEvent, job: JobMessage) -> str:
    if not isinstance(payload, bytes) or len(payload) > MAX_ACK_BYTES:
        raise CallbackError("callback acknowledgement exceeds the byte limit")
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise CallbackError("callback acknowledgement must be valid UTF-8 JSON") from None
    if not isinstance(value, dict):
        raise CallbackError("callback acknowledgement must be an object")
    ack = cast(dict[str, Any], value)
    if set(ack) != {
        "schemaVersion",
        "callbackId",
        "jobId",
        "status",
        "disposition",
    }:
        raise CallbackError("callback acknowledgement fields differ")
    if (
        ack["schemaVersion"] != ACK_VERSION
        or ack["callbackId"] != event.callback_id
        or ack["jobId"] != job.job_id
        or ack["status"] != event.status
        or ack["disposition"] not in {"accepted", "duplicate"}
    ):
        raise CallbackError("callback acknowledgement does not match the event")
    return cast(str, ack["disposition"])


class CallbackDispatcher:
    def __init__(
        self,
        client: CallbackClientPort,
        *,
        max_attempts: int,
        sleep: Callable[[float], None] = time.sleep,
        initial_backoff_seconds: float = 1.0,
        max_backoff_seconds: float = 30.0,
    ) -> None:
        if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or max_attempts <= 0:
            raise ValueError("max_attempts must be a positive integer")
        if (
            not isinstance(initial_backoff_seconds, (int, float))
            or isinstance(initial_backoff_seconds, bool)
            or initial_backoff_seconds <= 0
            or not isinstance(max_backoff_seconds, (int, float))
            or isinstance(max_backoff_seconds, bool)
            or max_backoff_seconds < initial_backoff_seconds
        ):
            raise ValueError("callback backoff bounds are invalid")
        self._client = client
        self._max_attempts = max_attempts
        self._sleep = sleep
        self._initial_backoff_seconds = float(initial_backoff_seconds)
        self._max_backoff_seconds = float(max_backoff_seconds)

    def send(self, *, job: JobMessage, event: CallbackEvent) -> str:
        for attempt in range(1, self._max_attempts + 1):
            try:
                ack = self._client.post(
                    path=job.callback_path,
                    idempotency_key=event.callback_id,
                    body=event.exact_bytes,
                )
            except CallbackHttpError as error:
                retryable = error.status_code in RETRYABLE_HTTP or error.status_code >= 500
                if retryable and attempt < self._max_attempts:
                    delay = min(
                        self._initial_backoff_seconds * (2 ** (attempt - 1)),
                        self._max_backoff_seconds,
                    )
                    self._sleep(delay)
                    continue
                raise
            except CallbackTransportError:
                if attempt < self._max_attempts:
                    delay = min(
                        self._initial_backoff_seconds * (2 ** (attempt - 1)),
                        self._max_backoff_seconds,
                    )
                    self._sleep(delay)
                    continue
                raise
            return _parse_ack(ack, event, job)
        raise AssertionError("callback retry loop exhausted without returning")
