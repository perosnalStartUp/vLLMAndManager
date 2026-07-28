"""Authoritative T0-03 control parsing and monotonic observation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

from training_worker.contracts import JobMessage, canonical_uuid

CONTROL_VERSION = "training-control-v1"
MAX_CONTROL_BYTES = 16_384
MAX_REVISION = 9_223_372_036_854_775_807
PUBLIC_STATUSES = {"queued", "running", "succeeded", "failed", "canceled"}
TERMINAL_STATUSES = {"succeeded", "failed", "canceled"}
CANCEL_REASONS = {"user_requested", "administrative", "superseded"}
COMMON_FIELDS = {
    "schemaVersion",
    "jobId",
    "userId",
    "loraId",
    "revision",
    "action",
    "status",
    "updatedAt",
}
ACTION_FIELDS = {
    "continue": set(),
    "cancel": {"cancelReason", "cancelRequestedAt"},
    "terminal": {"terminalEventId"},
}


class ControlCheckError(RuntimeError):
    """Raised when authoritative control is missing, malformed or regresses."""


@dataclass(frozen=True, slots=True)
class ControlSnapshot:
    revision: int
    action: str
    status: str
    exact_bytes: bytes
    cancel_reason: str | None = None
    terminal_event_id: str | None = None


def _timestamp(value: object, label: str) -> datetime:
    if not isinstance(value, str):
        raise ControlCheckError(f"{label} must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ControlCheckError(f"{label} must be ISO-8601") from None
    if parsed.tzinfo is None:
        raise ControlCheckError(f"{label} must include a timezone")
    return parsed


def parse_control(payload: bytes, job: JobMessage) -> ControlSnapshot:
    if not isinstance(payload, bytes) or len(payload) > MAX_CONTROL_BYTES:
        raise ControlCheckError("control response exceeds the byte limit")
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ControlCheckError("control response must be valid UTF-8 JSON") from None
    if not isinstance(value, dict):
        raise ControlCheckError("control response must be a JSON object")
    control = cast(dict[str, Any], value)
    action = control.get("action")
    if action not in ACTION_FIELDS:
        raise ControlCheckError("control action is invalid")
    expected_fields = COMMON_FIELDS | ACTION_FIELDS[cast(str, action)]
    if set(control) != expected_fields:
        raise ControlCheckError("control fields do not match its action")
    if (
        control["schemaVersion"] != CONTROL_VERSION
        or control["jobId"] != job.job_id
        or control["userId"] != job.user_id
        or control["loraId"] != job.lora_id
    ):
        raise ControlCheckError("control identity does not match the owned job")
    revision = control["revision"]
    if (
        not isinstance(revision, int)
        or isinstance(revision, bool)
        or not 0 <= revision <= MAX_REVISION
    ):
        raise ControlCheckError("control revision is invalid")
    status = control["status"]
    if status not in PUBLIC_STATUSES:
        raise ControlCheckError("control status is invalid")
    updated_at = _timestamp(control["updatedAt"], "control updatedAt")
    cancel_reason: str | None = None
    terminal_event_id: str | None = None
    if action == "continue":
        if status not in {"queued", "running"}:
            raise ControlCheckError("continue control must be queued or running")
    elif action == "cancel":
        if status not in {"queued", "running"}:
            raise ControlCheckError("cancel control must be queued or running")
        cancel_reason_value = control["cancelReason"]
        if cancel_reason_value not in CANCEL_REASONS:
            raise ControlCheckError("cancel reason is invalid")
        cancel_requested_at = _timestamp(
            control["cancelRequestedAt"],
            "control cancelRequestedAt",
        )
        if cancel_requested_at > updated_at:
            raise ControlCheckError("cancel request cannot follow control updatedAt")
        cancel_reason = cast(str, cancel_reason_value)
    else:
        if status not in TERMINAL_STATUSES:
            raise ControlCheckError("terminal control must use a terminal status")
        terminal_event_id = cast(str, control["terminalEventId"])
        canonical_uuid(terminal_event_id, "terminalEventId")
    return ControlSnapshot(
        revision=revision,
        action=cast(str, action),
        status=cast(str, status),
        exact_bytes=payload,
        cancel_reason=cancel_reason,
        terminal_event_id=terminal_event_id,
    )


class ControlTracker:
    """Reject stale, byte-changing, cancel-reversing and terminal-changing reads."""

    def __init__(self, job: JobMessage, *, initial_payload: bytes | None = None) -> None:
        self._job = job
        self._current: ControlSnapshot | None = None
        if initial_payload is not None:
            self._current = parse_control(initial_payload, job)

    @property
    def current(self) -> ControlSnapshot | None:
        return self._current

    def observe(self, payload: bytes) -> ControlSnapshot:
        candidate = parse_control(payload, self._job)
        current = self._current
        if current is not None:
            if candidate.revision < current.revision:
                raise ControlCheckError("control revision moved backward")
            if candidate.revision == current.revision:
                if candidate.exact_bytes != current.exact_bytes:
                    raise ControlCheckError("control revision changed exact bytes")
                return current
            if current.action == "cancel" and candidate.action == "continue":
                raise ControlCheckError("cancel action cannot revert to continue")
            if current.action == "terminal" and (
                candidate.action != "terminal"
                or candidate.status != current.status
                or candidate.terminal_event_id != current.terminal_event_id
            ):
                raise ControlCheckError("terminal control identity changed")
        self._current = candidate
        return candidate
