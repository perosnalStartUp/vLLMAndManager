"""Privacy-bounded structured stdout events for Working runtime telemetry."""

from __future__ import annotations

import json
import math
import re
import sys
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Protocol, TextIO, TypeAlias, runtime_checkable

EventField: TypeAlias = str | int | float | bool | None
EVENT_SCHEMA_VERSION = "working-event-v1"
SAFE_FIELD_NAMES = {
    "artifactSha256",
    "artifactVersion",
    "cacheStatus",
    "completionTokens",
    "durationMs",
    "gpuAvailable",
    "gpuCount",
    "gpuMemoryTotalBytes",
    "gpuMemoryUsedBytes",
    "gpuMemoryUtilizationRatio",
    "loadedLoraCount",
    "outputTokensPerSecond",
    "reasonCode",
    "runtimeLoraName",
    "status",
    "stream",
    "ttftMs",
}
EVENT_NAMES = {
    "adapter.load_completed",
    "adapter.unload_completed",
    "inference.completed",
    "inference.stream_completed",
    "runtime.initialized",
    "runtime.telemetry_unavailable",
}
LEVELS = {"info", "warning", "error"}
SAFE_STRING = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")


class EventValidationError(ValueError):
    """Raised before unsafe application data can enter a structured event."""


@runtime_checkable
class EventLogger(Protocol):
    def emit(
        self,
        *,
        event: str,
        level: str,
        fields: Mapping[str, EventField] | None = None,
    ) -> None: ...


class StructuredEventLogger:
    def __init__(self, stdout: TextIO | None = None) -> None:
        self._stdout = stdout or sys.stdout

    def emit(
        self,
        *,
        event: str,
        level: str,
        fields: Mapping[str, EventField] | None = None,
    ) -> None:
        if event not in EVENT_NAMES or level not in LEVELS:
            raise EventValidationError("event identity is not allowlisted")
        safe_fields = self._safe_fields(fields)
        record = {
            "schemaVersion": EVENT_SCHEMA_VERSION,
            "eventId": str(uuid.uuid4()),
            "event": event,
            "level": level,
            "occurredAt": datetime.now(UTC).isoformat(),
            "fields": safe_fields,
        }
        self._stdout.write(
            json.dumps(record, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
        )
        self._stdout.flush()

    @staticmethod
    def _safe_fields(
        fields: Mapping[str, EventField] | None,
    ) -> dict[str, EventField]:
        result = dict(fields or {})
        if not set(result) <= SAFE_FIELD_NAMES:
            raise EventValidationError("event field name is not allowlisted")
        for value in result.values():
            if value is None or isinstance(value, bool) or isinstance(value, int):
                continue
            if isinstance(value, float):
                if math.isfinite(value):
                    continue
                raise EventValidationError("event numeric field must be finite")
            if isinstance(value, str) and SAFE_STRING.fullmatch(value) is not None:
                continue
            raise EventValidationError("event field value is not content-free")
        return result
