"""Privacy-bounded stdout events with best-effort immutable S3 JSONL segments."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import TextIO
from urllib.parse import urlparse

from training_worker.contracts import canonical_uuid
from training_worker.ports import (
    ClockPort,
    EventField,
    IdFactoryPort,
    ObjectStorePort,
)

EVENT_SCHEMA_VERSION = "training-event-v1"
SAFE_FIELD_NAMES = {
    "archiveRetry",
    "artifactSha256",
    "artifactVersion",
    "callbackId",
    "callbackStatus",
    "checkpointSha256",
    "checkpointStep",
    "created",
    "datasetVersion",
    "duplicate",
    "epoch",
    "evalLoss",
    "globalStep",
    "gpuMemoryAllocatedBytes",
    "gpuMemoryReservedBytes",
    "gradNorm",
    "learningRate",
    "loss",
    "outcome",
    "peftReloadEvalLoss",
    "reasonCode",
    "recordCount",
    "resumed",
    "retryable",
    "syntheticFixture",
}
SAFE_STRING_VALUE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")


class EventName(StrEnum):
    MESSAGE_INVALID = "message.invalid"
    OWNERSHIP_CONFLICT = "ownership.conflict"
    JOB_OWNED = "job.owned"
    PROTECTION_ENABLED = "protection.enabled"
    PROTECTION_DISABLED = "protection.disabled"
    DUPLICATE_RESOLVED = "job.duplicate_resolved"
    DATASET_VALIDATED = "dataset.validated"
    TRAINING_STARTED = "training.started"
    TRAINING_PROGRESS = "training.progress"
    TRAINING_COMPLETED = "training.completed"
    TRAINING_INTERRUPTED = "training.interrupted"
    CHECKPOINT_COMMITTED = "checkpoint.committed"
    EVALUATION_STARTED = "evaluation.started"
    EVALUATION_PASSED = "evaluation.passed"
    ARTIFACT_PUBLISHED = "artifact.published"
    CALLBACK_ACKNOWLEDGED = "callback.acknowledged"
    MESSAGE_DELETED = "message.deleted"
    JOB_CANCELED = "job.canceled"
    JOB_FAILED = "job.failed"
    JOB_RESOLVED = "job.resolved"
    JOB_RETRYABLE_EXIT = "job.retryable_exit"
    LOG_ARCHIVE_FAILED = "log.archive_failed"
    LOG_ARCHIVE_BUFFER_FULL = "log.archive_buffer_full"


class EventLevel(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class EventStage(StrEnum):
    POLLING = "polling"
    VALIDATING = "validating"
    OWNERSHIP = "ownership"
    DATASET = "dataset"
    TRAINING = "training"
    CHECKPOINT = "checkpoint"
    EVALUATING = "evaluating"
    PUBLISHING = "publishing"
    CALLBACK = "callback"
    RESOLVING = "resolving"


class EventValidationError(ValueError):
    """Raised locally before unsafe or malformed fields can be rendered."""


@dataclass(slots=True)
class _PendingSegment:
    prefix: str
    records: list[bytes]
    size_bytes: int


def _safe_fields(fields: Mapping[str, EventField] | None) -> dict[str, EventField]:
    if fields is None:
        return {}
    result = dict(fields)
    if not set(result) <= SAFE_FIELD_NAMES:
        raise EventValidationError("event field name is not allowlisted")
    for value in result.values():
        if value is None or isinstance(value, bool) or isinstance(value, int):
            continue
        if isinstance(value, float):
            if math.isfinite(value):
                continue
            raise EventValidationError("event numeric field must be finite")
        if isinstance(value, str) and SAFE_STRING_VALUE.fullmatch(value) is not None:
            continue
        raise EventValidationError("event field value is not content-free")
    return result


def _archive_prefix(value: str, *, job_id: str) -> str:
    parsed = urlparse(value)
    if (
        parsed.scheme != "s3"
        or not parsed.netloc
        or parsed.path != f"/training-logs/{job_id}/"
        or parsed.query
        or parsed.fragment
    ):
        raise EventValidationError("training log prefix is not canonical")
    return value


class StructuredEventLogger:
    """Emit stdout immediately and archive bounded immutable segments best-effort."""

    def __init__(
        self,
        *,
        store: ObjectStorePort,
        clock: ClockPort,
        ids: IdFactoryPort,
        stdout: TextIO,
        max_segment_events: int = 32,
        max_segment_bytes: int = 262_144,
        max_buffer_bytes: int = 1_048_576,
    ) -> None:
        for label, value in {
            "max_segment_events": max_segment_events,
            "max_segment_bytes": max_segment_bytes,
            "max_buffer_bytes": max_buffer_bytes,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{label} must be a positive integer")
        if max_segment_bytes > max_buffer_bytes:
            raise ValueError("max_segment_bytes cannot exceed max_buffer_bytes")
        self._store = store
        self._clock = clock
        self._ids = ids
        self._stdout = stdout
        self._max_segment_events = max_segment_events
        self._max_segment_bytes = max_segment_bytes
        self._max_buffer_bytes = max_buffer_bytes
        self._pending: dict[tuple[str, str], _PendingSegment] = {}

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
        try:
            event_name = EventName(event)
            event_level = EventLevel(level)
            event_stage = EventStage(stage)
        except ValueError:
            raise EventValidationError("event identity is not allowlisted") from None
        if (job_id is None) != (attempt_id is None) or (
            training_log_prefix is not None and job_id is None
        ):
            raise EventValidationError("event job context is incomplete")
        if job_id is not None and attempt_id is not None:
            canonical_uuid(job_id, "jobId")
            canonical_uuid(attempt_id, "attemptId")
        event_id = self._ids.new_uuid()
        canonical_uuid(event_id, "eventId")
        timestamp = self._clock.now()
        if timestamp.tzinfo is None:
            raise EventValidationError("event timestamp must include a timezone")
        record: dict[str, object] = {
            "schemaVersion": EVENT_SCHEMA_VERSION,
            "eventId": event_id,
            "event": event_name.value,
            "level": event_level.value,
            "stage": event_stage.value,
            "occurredAt": timestamp.isoformat(),
            "fields": _safe_fields(fields),
        }
        if job_id is not None and attempt_id is not None:
            record["jobId"] = job_id
            record["attemptId"] = attempt_id
        payload = (
            json.dumps(record, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
        ).encode("utf-8")
        self._write_stdout(payload)
        if training_log_prefix is None or job_id is None or attempt_id is None:
            return
        prefix = _archive_prefix(training_log_prefix, job_id=job_id)
        key = (job_id, attempt_id)
        pending = self._pending.setdefault(
            key,
            _PendingSegment(prefix=prefix, records=[], size_bytes=0),
        )
        if pending.prefix != prefix:
            raise EventValidationError("event archive prefix changed for one attempt")
        if pending.size_bytes + len(payload) > self._max_buffer_bytes:
            self._write_internal(
                EventName.LOG_ARCHIVE_BUFFER_FULL,
                job_id=job_id,
                attempt_id=attempt_id,
                stage=event_stage,
                fields={"reasonCode": "BUFFER_LIMIT_REACHED"},
            )
            return
        pending.records.append(payload)
        pending.size_bytes += len(payload)
        if (
            len(pending.records) >= self._max_segment_events
            or pending.size_bytes >= self._max_segment_bytes
        ):
            self.flush(job_id=job_id, attempt_id=attempt_id)

    def flush(self, *, job_id: str, attempt_id: str) -> bool:
        canonical_uuid(job_id, "jobId")
        canonical_uuid(attempt_id, "attemptId")
        key = (job_id, attempt_id)
        pending = self._pending.get(key)
        if pending is None or not pending.records:
            return True
        segment_id = self._ids.new_uuid()
        canonical_uuid(segment_id, "segmentId")
        uri = f"{pending.prefix}{attempt_id}/segment-{segment_id}.jsonl"
        payload = b"".join(pending.records)
        try:
            self._store.write_new_bytes(uri, payload)
        except Exception:
            self._write_internal(
                EventName.LOG_ARCHIVE_FAILED,
                job_id=job_id,
                attempt_id=attempt_id,
                stage=EventStage.RESOLVING,
                fields={
                    "archiveRetry": True,
                    "reasonCode": "S3_WRITE_FAILED",
                },
            )
            return False
        del self._pending[key]
        return True

    def _write_internal(
        self,
        event: EventName,
        *,
        job_id: str,
        attempt_id: str,
        stage: EventStage,
        fields: Mapping[str, EventField],
    ) -> None:
        event_id = self._ids.new_uuid()
        canonical_uuid(event_id, "eventId")
        timestamp = self._clock.now()
        if timestamp.tzinfo is None:
            return
        payload = (
            json.dumps(
                {
                    "schemaVersion": EVENT_SCHEMA_VERSION,
                    "eventId": event_id,
                    "event": event.value,
                    "level": EventLevel.ERROR.value,
                    "stage": stage.value,
                    "occurredAt": timestamp.isoformat(),
                    "jobId": job_id,
                    "attemptId": attempt_id,
                    "fields": _safe_fields(fields),
                },
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
        self._write_stdout(payload)

    def _write_stdout(self, payload: bytes) -> None:
        self._stdout.write(payload.decode("utf-8"))
        self._stdout.flush()
