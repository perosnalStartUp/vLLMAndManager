#!/usr/bin/env python3
"""Validate T0-03 callback, acknowledgement and cancellation contracts."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from validate_contracts import (
    ContractError,
    EXAMPLES,
    parse_s3_uri,
    require,
    require_configured_bucket,
    require_uuid,
)
from validate_dataset_contracts import (
    require_integer,
    require_object,
    require_sha256,
    require_string,
)


ROOT = Path(__file__).resolve().parent
CALLBACK_EXAMPLES = EXAMPLES / "callback"
CONTROL_EXAMPLES = EXAMPLES / "control"
INVALID_CALLBACK_EXAMPLES = EXAMPLES / "invalid" / "callback"
INVALID_CONTROL_EXAMPLES = EXAMPLES / "invalid" / "control"
W0_EXAMPLES = ROOT.parent / "w0" / "examples"
W0_ARTIFACT_MANIFEST = W0_EXAMPLES / "artifact-manifest.json"
W0_READY = W0_EXAMPLES / "READY"
T0_JOB_EXAMPLE = EXAMPLES / "training-job.json"

CALLBACK_VERSION = "training-status-callback-v1"
ACK_VERSION = "training-status-ack-v1"
CONTROL_VERSION = "training-control-v1"
MAX_CALLBACK_BYTES = 65_536
MAX_SMALL_RESPONSE_BYTES = 16_384
MAX_ERROR_MESSAGE_BYTES = 2_048
MAX_REVISION = 9_223_372_036_854_775_807
ARTIFACT_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

CALLBACK_COMMON_FIELDS = {
    "schemaVersion",
    "callbackId",
    "jobId",
    "userId",
    "loraId",
    "attemptId",
    "status",
    "occurredAt",
}
CALLBACK_STATUS_FIELDS = {
    "running": {"stage"},
    "succeeded": {"adapterS3Uri", "artifactVersion", "artifactSha256"},
    "failed": {"errorCode", "errorMessage", "retryable"},
    "canceled": {"cancelReason"},
}
ACK_FIELDS = {"schemaVersion", "callbackId", "jobId", "status", "disposition"}
CONTROL_COMMON_FIELDS = {
    "schemaVersion",
    "jobId",
    "userId",
    "loraId",
    "revision",
    "action",
    "status",
    "updatedAt",
}
CONTROL_ACTION_FIELDS = {
    "continue": set(),
    "cancel": {"cancelReason", "cancelRequestedAt"},
    "terminal": {"terminalEventId"},
}
CALLBACK_STATUSES = set(CALLBACK_STATUS_FIELDS)
TERMINAL_STATUSES = {"succeeded", "failed", "canceled"}
PUBLIC_STATUSES = {"queued", "running"} | TERMINAL_STATUSES
STAGES = {"validating", "dataset", "training", "evaluating", "publishing"}
CANCEL_REASONS = {"user_requested", "administrative", "superseded"}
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
ACK_DISPOSITIONS = {"accepted", "duplicate"}
CALLBACK_TRANSITIONS = {
    "queued": {"running", "failed", "canceled"},
    "running": {"running", "succeeded", "failed", "canceled"},
}
CONTROL_STATUS_TRANSITIONS = {
    "queued": PUBLIC_STATUSES,
    "running": {"running"} | TERMINAL_STATUSES,
    "succeeded": {"succeeded"},
    "failed": {"failed"},
    "canceled": {"canceled"},
}

FIXTURE_JOB_ID = "00000000-0000-4000-8000-000000000001"
FIXTURE_USER_ID = "00000000-0000-4000-8000-000000000002"
FIXTURE_LORA_ID = "00000000-0000-4000-8000-000000000003"
FIXTURE_ATTEMPT_ID = "00000000-0000-4000-8000-000000000007"
RUNNING_CALLBACK_ID = "00000000-0000-4000-8000-000000000008"
SUCCEEDED_CALLBACK_ID = "00000000-0000-4000-8000-000000000009"
FAILED_CALLBACK_ID = "00000000-0000-4000-8000-00000000000a"
CANCELED_CALLBACK_ID = "00000000-0000-4000-8000-00000000000b"
CONFLICTING_CALLBACK_ID = "00000000-0000-4000-8000-00000000000c"
ARTIFACT_VERSION = "v1"
ARTIFACT_SHA256 = "ff18dfa9af21adb69b47ffb16257e6ede843bdd583f8fb31e9be0a313c20babd"


def require_exact_fields(
    value: dict[str, Any],
    expected: set[str],
    label: str,
) -> None:
    actual = set(value)
    require(
        actual == expected,
        f"{label} fields differ: expected {sorted(expected)}, got {sorted(actual)}",
    )


def render_json_document(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def parse_json_bytes(payload: bytes, *, label: str, max_bytes: int) -> dict[str, Any]:
    require(len(payload) <= max_bytes, f"{label} exceeds {max_bytes} UTF-8 bytes")
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ContractError(f"{label} must be valid UTF-8") from error
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ContractError(f"{label} must be valid JSON") from error
    return require_object(value, label)


def require_timestamp(value: Any, label: str) -> datetime:
    timestamp = require_string(value, label)
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as error:
        raise ContractError(f"{label} must be ISO-8601") from error
    require(parsed.tzinfo is not None, f"{label} must include a timezone")
    return parsed


def callback_base(
    *,
    callback_id: str,
    status: str,
    occurred_at: str,
) -> dict[str, Any]:
    return {
        "schemaVersion": CALLBACK_VERSION,
        "callbackId": callback_id,
        "jobId": FIXTURE_JOB_ID,
        "userId": FIXTURE_USER_ID,
        "loraId": FIXTURE_LORA_ID,
        "attemptId": FIXTURE_ATTEMPT_ID,
        "status": status,
        "occurredAt": occurred_at,
    }


def build_fixture_documents() -> dict[str, bytes]:
    running = {
        **callback_base(
            callback_id=RUNNING_CALLBACK_ID,
            status="running",
            occurred_at="2026-07-23T21:45:00-04:00",
        ),
        "stage": "training",
    }
    succeeded = {
        **callback_base(
            callback_id=SUCCEEDED_CALLBACK_ID,
            status="succeeded",
            occurred_at="2026-07-23T21:46:00-04:00",
        ),
        "adapterS3Uri": (
            "s3://contract-fixture/adapters/"
            f"{FIXTURE_USER_ID}/{FIXTURE_JOB_ID}/{ARTIFACT_VERSION}/"
        ),
        "artifactVersion": ARTIFACT_VERSION,
        "artifactSha256": ARTIFACT_SHA256,
    }
    failed = {
        **callback_base(
            callback_id=FAILED_CALLBACK_ID,
            status="failed",
            occurred_at="2026-07-23T21:46:00-04:00",
        ),
        "errorCode": "TRAINING_FAILED",
        "errorMessage": "Synthetic failure; no user content.",
        "retryable": True,
    }
    canceled = {
        **callback_base(
            callback_id=CANCELED_CALLBACK_ID,
            status="canceled",
            occurred_at="2026-07-23T21:46:00-04:00",
        ),
        "cancelReason": "user_requested",
    }
    accepted_ack = {
        "schemaVersion": ACK_VERSION,
        "callbackId": SUCCEEDED_CALLBACK_ID,
        "jobId": FIXTURE_JOB_ID,
        "status": "succeeded",
        "disposition": "accepted",
    }
    duplicate_ack = {
        **accepted_ack,
        "disposition": "duplicate",
    }
    control_continue = {
        "schemaVersion": CONTROL_VERSION,
        "jobId": FIXTURE_JOB_ID,
        "userId": FIXTURE_USER_ID,
        "loraId": FIXTURE_LORA_ID,
        "revision": 1,
        "action": "continue",
        "status": "running",
        "updatedAt": "2026-07-23T21:45:00-04:00",
    }
    control_cancel = {
        "schemaVersion": CONTROL_VERSION,
        "jobId": FIXTURE_JOB_ID,
        "userId": FIXTURE_USER_ID,
        "loraId": FIXTURE_LORA_ID,
        "revision": 2,
        "action": "cancel",
        "status": "running",
        "updatedAt": "2026-07-23T21:45:30-04:00",
        "cancelReason": "user_requested",
        "cancelRequestedAt": "2026-07-23T21:45:20-04:00",
    }
    control_terminal = {
        "schemaVersion": CONTROL_VERSION,
        "jobId": FIXTURE_JOB_ID,
        "userId": FIXTURE_USER_ID,
        "loraId": FIXTURE_LORA_ID,
        "revision": 3,
        "action": "terminal",
        "status": "canceled",
        "updatedAt": "2026-07-23T21:46:00-04:00",
        "terminalEventId": CANCELED_CALLBACK_ID,
    }
    return {
        "callback/running.json": render_json_document(running),
        "callback/succeeded.json": render_json_document(succeeded),
        "callback/failed.json": render_json_document(failed),
        "callback/canceled.json": render_json_document(canceled),
        "callback/accepted-ack.json": render_json_document(accepted_ack),
        "callback/duplicate-ack.json": render_json_document(duplicate_ack),
        "control/continue.json": render_json_document(control_continue),
        "control/cancel.json": render_json_document(control_cancel),
        "control/terminal.json": render_json_document(control_terminal),
    }


def build_invalid_fixture_documents(
    valid_documents: dict[str, bytes],
) -> dict[str, bytes]:
    succeeded = json.loads(valid_documents["callback/succeeded.json"])
    reused_callback_id = {**succeeded, "artifactSha256": "f" * 64}
    wrong_success_prefix = {
        **succeeded,
        "adapterS3Uri": (
            "s3://contract-fixture/adapters/"
            f"{FIXTURE_USER_ID}/00000000-0000-4000-8000-000000000099/"
            f"{ARTIFACT_VERSION}/"
        ),
    }
    conflicting_terminal = {
        **callback_base(
            callback_id=CONFLICTING_CALLBACK_ID,
            status="failed",
            occurred_at="2026-07-23T21:47:00-04:00",
        ),
        "errorCode": "INTERNAL_ERROR",
        "errorMessage": "Synthetic conflicting terminal callback.",
        "retryable": False,
    }
    ambiguous_cancel = {
        "schemaVersion": CONTROL_VERSION,
        "jobId": FIXTURE_JOB_ID,
        "userId": FIXTURE_USER_ID,
        "loraId": FIXTURE_LORA_ID,
        "revision": 2,
        "action": "cancel",
        "status": "running",
        "updatedAt": "2026-07-23T21:45:30-04:00",
    }
    cancel_reversal = {
        "schemaVersion": CONTROL_VERSION,
        "jobId": FIXTURE_JOB_ID,
        "userId": FIXTURE_USER_ID,
        "loraId": FIXTURE_LORA_ID,
        "revision": 3,
        "action": "continue",
        "status": "running",
        "updatedAt": "2026-07-23T21:46:00-04:00",
    }
    return {
        "callback/reused-callback-id.json": render_json_document(reused_callback_id),
        "callback/wrong-success-prefix.json": render_json_document(
            wrong_success_prefix
        ),
        "callback/conflicting-terminal.json": render_json_document(
            conflicting_terminal
        ),
        "control/ambiguous-cancel.json": render_json_document(ambiguous_cancel),
        "control/cancel-reversal.json": render_json_document(cancel_reversal),
    }


def validate_schema_documents() -> None:
    expected = {
        "training-status-callback.schema.json": (
            CALLBACK_VERSION,
            MAX_CALLBACK_BYTES,
        ),
        "training-status-ack.schema.json": (ACK_VERSION, MAX_SMALL_RESPONSE_BYTES),
        "training-control-response.schema.json": (
            CONTROL_VERSION,
            MAX_SMALL_RESPONSE_BYTES,
        ),
    }
    for filename, (version, max_bytes) in expected.items():
        schema = require_object(
            json.loads((ROOT / filename).read_text(encoding="utf-8")),
            filename,
        )
        require(
            schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
            f"{filename} must use JSON Schema 2020-12",
        )
        require(schema.get("type") == "object", f"{filename} root must be object")
        require(
            schema.get("additionalProperties") is False,
            f"{filename} must reject unknown fields",
        )
        properties = require_object(
            schema.get("properties"),
            f"{filename} properties",
        )
        version_schema = require_object(
            properties.get("schemaVersion"),
            f"{filename} schemaVersion",
        )
        require(version_schema.get("const") == version, f"{filename} version changed")
        require(
            schema.get("x-maxUtf8Bytes") == max_bytes,
            f"{filename} byte limit changed",
        )


def validate_openapi_document() -> None:
    document = require_object(
        json.loads(
            (ROOT / "training-control.openapi.json").read_text(encoding="utf-8")
        ),
        "training control OpenAPI",
    )
    require(document.get("openapi") == "3.1.0", "OpenAPI version changed")
    paths = require_object(document.get("paths"), "OpenAPI paths")
    require_exact_fields(
        paths,
        {
            "/api/v1/internal/training-jobs/{jobId}/status",
            "/api/v1/internal/training-jobs/{jobId}",
        },
        "OpenAPI paths",
    )
    callback_path = require_object(
        paths["/api/v1/internal/training-jobs/{jobId}/status"],
        "callback path",
    )
    require_exact_fields(callback_path, {"post"}, "callback path")
    callback_operation = require_object(callback_path["post"], "callback operation")
    parameters_value = callback_operation.get("parameters")
    require(isinstance(parameters_value, list), "callback parameters must be an array")
    parameters = [
        require_object(parameter, "callback parameter")
        for parameter in cast(list[Any], parameters_value)
    ]
    parameter_names = {parameter.get("name") for parameter in parameters}
    require(
        parameter_names == {"jobId", "Idempotency-Key"},
        "callback parameters changed",
    )
    parameters_by_name = {
        cast(str, parameter["name"]): parameter for parameter in parameters
    }
    require(
        parameters_by_name["jobId"].get("in") == "path"
        and parameters_by_name["jobId"].get("required") is True,
        "callback jobId path parameter changed",
    )
    require(
        parameters_by_name["Idempotency-Key"].get("in") == "header"
        and parameters_by_name["Idempotency-Key"].get("required") is True,
        "callback idempotency header changed",
    )
    request_body = require_object(
        callback_operation.get("requestBody"),
        "callback request body",
    )
    require(request_body.get("required") is True, "callback body must be required")
    request_content = require_object(
        request_body.get("content"),
        "callback request content",
    )
    request_json = require_object(
        request_content.get("application/json"),
        "callback JSON request",
    )
    request_schema = require_object(
        request_json.get("schema"),
        "callback request schema",
    )
    require(
        request_schema.get("$ref") == "training-status-callback.schema.json",
        "callback request schema reference changed",
    )
    responses = require_object(
        callback_operation.get("responses"),
        "callback responses",
    )
    require(
        set(responses)
        == {
            "200",
            "400",
            "401",
            "403",
            "404",
            "408",
            "409",
            "425",
            "429",
            "500",
            "502",
            "503",
            "504",
        },
        "callback HTTP responses changed",
    )
    success_response = require_object(responses["200"], "callback 200 response")
    success_content = require_object(
        success_response.get("content"),
        "callback 200 content",
    )
    success_json = require_object(
        success_content.get("application/json"),
        "callback 200 JSON",
    )
    success_schema = require_object(
        success_json.get("schema"),
        "callback acknowledgement schema",
    )
    require(
        success_schema.get("$ref") == "training-status-ack.schema.json",
        "callback acknowledgement schema reference changed",
    )
    control_path = require_object(
        paths["/api/v1/internal/training-jobs/{jobId}"],
        "control path",
    )
    require_exact_fields(control_path, {"get"}, "control path")
    control_operation = require_object(control_path["get"], "control operation")
    control_responses = require_object(
        control_operation.get("responses"),
        "control responses",
    )
    control_success = require_object(control_responses.get("200"), "control 200")
    control_content = require_object(
        control_success.get("content"),
        "control 200 content",
    )
    control_json = require_object(
        control_content.get("application/json"),
        "control 200 JSON",
    )
    control_schema = require_object(
        control_json.get("schema"),
        "control response schema",
    )
    require(
        control_schema.get("$ref") == "training-control-response.schema.json",
        "control response schema reference changed",
    )
    components = require_object(document.get("components"), "OpenAPI components")
    security_schemes = require_object(
        components.get("securitySchemes"),
        "OpenAPI security schemes",
    )
    bearer = require_object(
        security_schemes.get("InternalBearer"),
        "InternalBearer",
    )
    require(
        bearer.get("type") == "http" and bearer.get("scheme") == "bearer",
        "internal bearer security changed",
    )
    retry_policy = require_object(
        document.get("x-callbackRetryPolicy"),
        "callback retry policy",
    )
    require(
        retry_policy.get("retryableHttpStatuses")
        == [408, 425, 429, 500, 502, 503, 504],
        "callback retryable status policy changed",
    )
    require(
        retry_policy.get("nonRetryableHttpStatuses") == [400, 401, 403, 404, 409],
        "callback non-retryable status policy changed",
    )
    require(
        retry_policy.get("sameCallbackIdAndExactBodyOnRetry") is True,
        "callback retry identity policy changed",
    )
    control_policy = require_object(
        document.get("x-controlPolicy"),
        "control policy",
    )
    require(
        control_policy.get("failClosedOnAmbiguousOrUnavailableControl") is True,
        "control must fail closed",
    )
    require(
        control_policy.get("cancelIsMonotonicUntilTerminal") is True,
        "cancellation must be monotonic",
    )


def validate_dependency_fixtures() -> None:
    job = require_object(
        json.loads(T0_JOB_EXAMPLE.read_text(encoding="utf-8")),
        "T0 job fixture",
    )
    for field, expected in (
        ("jobId", FIXTURE_JOB_ID),
        ("userId", FIXTURE_USER_ID),
        ("loraId", FIXTURE_LORA_ID),
    ):
        require(job.get(field) == expected, f"T0 job fixture {field} changed")
    require(
        job.get("callbackPath")
        == f"/api/v1/internal/training-jobs/{FIXTURE_JOB_ID}/status",
        "T0 callback path changed",
    )
    artifact = require_object(
        json.loads(W0_ARTIFACT_MANIFEST.read_text(encoding="utf-8")),
        "W0 artifact manifest",
    )
    ready = require_object(
        json.loads(W0_READY.read_text(encoding="utf-8")),
        "W0 READY",
    )
    for field, expected in (
        ("jobId", FIXTURE_JOB_ID),
        ("userId", FIXTURE_USER_ID),
        ("loraId", FIXTURE_LORA_ID),
        ("artifactVersion", ARTIFACT_VERSION),
    ):
        require(artifact.get(field) == expected, f"W0 artifact {field} changed")
    require(
        ready.get("artifactManifestSha256") == ARTIFACT_SHA256,
        "W0 artifact hash changed",
    )
    require(
        hashlib.sha256(W0_ARTIFACT_MANIFEST.read_bytes()).hexdigest()
        == ARTIFACT_SHA256,
        "W0 artifact bytes do not match the callback hash",
    )
    require(
        ready.get("schemaVersion") == "adapter-ready-v1",
        "W0 READY version changed",
    )
    require(
        ready.get("artifactVersion") == ARTIFACT_VERSION,
        "W0 READY artifactVersion changed",
    )
    require(
        ready.get("artifactManifestFile") == "artifact_manifest.json",
        "W0 READY manifest filename changed",
    )


def validate_callback_payload(
    payload: bytes,
    *,
    configured_bucket: str,
    expected_job_id: str,
    expected_user_id: str,
    expected_lora_id: str,
) -> dict[str, Any]:
    callback = parse_json_bytes(
        payload,
        label="callback",
        max_bytes=MAX_CALLBACK_BYTES,
    )
    status = require_string(callback.get("status"), "callback status")
    require(status in CALLBACK_STATUSES, "callback status is unsupported")
    require_exact_fields(
        callback,
        CALLBACK_COMMON_FIELDS | CALLBACK_STATUS_FIELDS[status],
        f"{status} callback",
    )
    require(
        callback["schemaVersion"] == CALLBACK_VERSION,
        "unsupported callback version",
    )
    require_uuid(callback["callbackId"], "callbackId")
    job_id = require_uuid(callback["jobId"], "callback jobId")
    user_id = require_uuid(callback["userId"], "callback userId")
    lora_id = require_uuid(callback["loraId"], "callback loraId")
    require_uuid(callback["attemptId"], "attemptId")
    require(job_id == expected_job_id, "callback jobId mismatch")
    require(user_id == expected_user_id, "callback userId mismatch")
    require(lora_id == expected_lora_id, "callback loraId mismatch")
    require_timestamp(callback["occurredAt"], "callback occurredAt")

    if status == "running":
        stage = require_string(callback["stage"], "callback stage")
        require(stage in STAGES, "callback stage is unsupported")
    elif status == "succeeded":
        artifact_version = require_string(
            callback["artifactVersion"],
            "artifactVersion",
        )
        require(
            ARTIFACT_VERSION_PATTERN.fullmatch(artifact_version) is not None,
            "invalid artifactVersion",
        )
        bucket = require_configured_bucket(configured_bucket)
        uri_bucket, uri_key = parse_s3_uri(
            callback["adapterS3Uri"],
            "adapterS3Uri",
            trailing_slash=True,
        )
        require(uri_bucket == bucket, "adapterS3Uri bucket is not configured")
        require(
            uri_key
            == f"adapters/{expected_user_id}/{expected_job_id}/{artifact_version}/",
            "adapterS3Uri is outside the callback job prefix",
        )
        require_sha256(callback["artifactSha256"], "artifactSha256")
    elif status == "failed":
        error_code = require_string(callback["errorCode"], "errorCode")
        require(error_code in ERROR_CODES, "errorCode is unsupported")
        error_message = require_string(callback["errorMessage"], "errorMessage")
        require(bool(error_message), "errorMessage must not be empty")
        require(
            len(error_message.encode("utf-8")) <= MAX_ERROR_MESSAGE_BYTES,
            f"errorMessage exceeds {MAX_ERROR_MESSAGE_BYTES} UTF-8 bytes",
        )
        require(
            all(ord(character) >= 32 for character in error_message),
            "errorMessage must be a single printable line",
        )
        require(
            isinstance(callback["retryable"], bool),
            "retryable must be a boolean",
        )
    else:
        cancel_reason = require_string(callback["cancelReason"], "cancelReason")
        require(cancel_reason in CANCEL_REASONS, "cancelReason is unsupported")
    return callback


def validate_callback_request(
    payload: bytes,
    *,
    callback_path: str,
    idempotency_key: str,
    configured_bucket: str,
    expected_job_id: str,
    expected_user_id: str,
    expected_lora_id: str,
) -> dict[str, Any]:
    callback = validate_callback_payload(
        payload,
        configured_bucket=configured_bucket,
        expected_job_id=expected_job_id,
        expected_user_id=expected_user_id,
        expected_lora_id=expected_lora_id,
    )
    require(
        callback_path == f"/api/v1/internal/training-jobs/{expected_job_id}/status",
        "callback path does not match jobId",
    )
    header_callback_id = require_uuid(idempotency_key, "Idempotency-Key")
    require(
        header_callback_id == callback["callbackId"],
        "Idempotency-Key does not match callbackId",
    )
    return callback


def validate_ack(
    payload: bytes,
    *,
    callback: dict[str, Any],
    expected_disposition: str,
) -> dict[str, Any]:
    ack = parse_json_bytes(
        payload,
        label="callback acknowledgement",
        max_bytes=MAX_SMALL_RESPONSE_BYTES,
    )
    require_exact_fields(ack, ACK_FIELDS, "callback acknowledgement")
    require(ack["schemaVersion"] == ACK_VERSION, "unsupported acknowledgement version")
    require_uuid(ack["callbackId"], "ack callbackId")
    require_uuid(ack["jobId"], "ack jobId")
    status = require_string(ack["status"], "ack status")
    disposition = require_string(ack["disposition"], "ack disposition")
    require(status in CALLBACK_STATUSES, "ack status is unsupported")
    require(disposition in ACK_DISPOSITIONS, "ack disposition is unsupported")
    require(disposition == expected_disposition, "ack disposition mismatch")
    for field in ("callbackId", "jobId", "status"):
        require(ack[field] == callback[field], f"ack {field} mismatch")
    return ack


class CallbackLedger:
    """Minimal contract model for Backend callback idempotency and transitions."""

    def __init__(self, *, initial_status: str = "queued") -> None:
        require(initial_status in PUBLIC_STATUSES, "invalid initial public status")
        self._status_by_job: dict[str, str] = {}
        self._payload_by_callback_id: dict[str, bytes] = {}
        self._initial_status = initial_status

    def accept(
        self,
        payload: bytes,
        *,
        callback_path: str,
        idempotency_key: str,
        configured_bucket: str,
        expected_job_id: str,
        expected_user_id: str,
        expected_lora_id: str,
    ) -> tuple[dict[str, Any], str]:
        callback = validate_callback_request(
            payload,
            callback_path=callback_path,
            idempotency_key=idempotency_key,
            configured_bucket=configured_bucket,
            expected_job_id=expected_job_id,
            expected_user_id=expected_user_id,
            expected_lora_id=expected_lora_id,
        )
        callback_id = cast(str, callback["callbackId"])
        existing_payload = self._payload_by_callback_id.get(callback_id)
        if existing_payload is not None:
            require(
                existing_payload == payload,
                "callbackId reused with different payload bytes",
            )
            return callback, "duplicate"

        job_id = cast(str, callback["jobId"])
        current_status = self._status_by_job.get(job_id, self._initial_status)
        allowed = CALLBACK_TRANSITIONS.get(current_status, set())
        next_status = cast(str, callback["status"])
        require(
            next_status in allowed,
            f"invalid callback transition {current_status}->{next_status}",
        )
        self._payload_by_callback_id[callback_id] = payload
        self._status_by_job[job_id] = next_status
        return callback, "accepted"


def validate_control_response(
    payload: bytes,
    *,
    expected_job_id: str,
    expected_user_id: str,
    expected_lora_id: str,
) -> dict[str, Any]:
    control = parse_json_bytes(
        payload,
        label="control response",
        max_bytes=MAX_SMALL_RESPONSE_BYTES,
    )
    action = require_string(control.get("action"), "control action")
    require(action in CONTROL_ACTION_FIELDS, "control action is unsupported")
    require_exact_fields(
        control,
        CONTROL_COMMON_FIELDS | CONTROL_ACTION_FIELDS[action],
        f"{action} control response",
    )
    require(
        control["schemaVersion"] == CONTROL_VERSION,
        "unsupported control version",
    )
    job_id = require_uuid(control["jobId"], "control jobId")
    user_id = require_uuid(control["userId"], "control userId")
    lora_id = require_uuid(control["loraId"], "control loraId")
    require(job_id == expected_job_id, "control jobId mismatch")
    require(user_id == expected_user_id, "control userId mismatch")
    require(lora_id == expected_lora_id, "control loraId mismatch")
    revision = require_integer(control["revision"], "control revision")
    require(0 <= revision <= MAX_REVISION, "control revision is outside the limit")
    status = require_string(control["status"], "control status")
    require(status in PUBLIC_STATUSES, "control status is unsupported")
    updated_at = require_timestamp(control["updatedAt"], "control updatedAt")

    if action == "continue":
        require(
            status in {"queued", "running"},
            "continue action requires queued or running status",
        )
    elif action == "cancel":
        require(
            status in {"queued", "running"},
            "cancel action requires queued or running status",
        )
        cancel_reason = require_string(control["cancelReason"], "cancelReason")
        require(cancel_reason in CANCEL_REASONS, "cancelReason is unsupported")
        requested_at = require_timestamp(
            control["cancelRequestedAt"],
            "cancelRequestedAt",
        )
        require(
            requested_at <= updated_at,
            "cancelRequestedAt cannot be after updatedAt",
        )
    else:
        require(
            status in TERMINAL_STATUSES,
            "terminal action requires a terminal status",
        )
        require_uuid(control["terminalEventId"], "terminalEventId")
    return control


class ControlSnapshotLedger:
    """Minimal contract model for monotonic authoritative control snapshots."""

    def __init__(self) -> None:
        self._last_payload: bytes | None = None
        self._last_revision: int | None = None
        self._last_action: str | None = None
        self._last_status: str | None = None
        self._terminal_event_id: str | None = None

    def observe(
        self,
        payload: bytes,
        *,
        expected_job_id: str,
        expected_user_id: str,
        expected_lora_id: str,
    ) -> tuple[dict[str, Any], str]:
        control = validate_control_response(
            payload,
            expected_job_id=expected_job_id,
            expected_user_id=expected_user_id,
            expected_lora_id=expected_lora_id,
        )
        revision = cast(int, control["revision"])
        action = cast(str, control["action"])
        status = cast(str, control["status"])

        if self._last_revision is not None:
            require(
                revision >= self._last_revision,
                "control revision moved backward",
            )
            if revision == self._last_revision:
                require(
                    payload == self._last_payload,
                    "control revision reused with different payload bytes",
                )
                return control, "duplicate"
            assert self._last_status is not None
            require(
                status in CONTROL_STATUS_TRANSITIONS[self._last_status],
                f"invalid control status transition {self._last_status}->{status}",
            )
            if self._last_action == "cancel":
                require(
                    action != "continue",
                    "cancel action cannot revert to continue",
                )
            if self._last_action == "terminal":
                require(action == "terminal", "terminal control action changed")
                require(status == self._last_status, "terminal control status changed")
                require(
                    control["terminalEventId"] == self._terminal_event_id,
                    "terminal control event changed",
                )

        self._last_payload = payload
        self._last_revision = revision
        self._last_action = action
        self._last_status = status
        if action == "terminal":
            self._terminal_event_id = cast(str, control["terminalEventId"])
        return control, "accepted"


def validate_fixture_reproducibility() -> dict[str, bytes]:
    expected = build_fixture_documents()
    actual_paths = {
        str(path.relative_to(EXAMPLES))
        for root in (CALLBACK_EXAMPLES, CONTROL_EXAMPLES)
        for path in root.iterdir()
        if path.is_file()
    }
    require(actual_paths == set(expected), "T0-03 positive fixture file set changed")
    for relative_path, expected_bytes in expected.items():
        actual_bytes = (EXAMPLES / relative_path).read_bytes()
        require(
            actual_bytes == expected_bytes,
            f"{relative_path} is not reproducible byte-for-byte",
        )
    return expected


def validate_positive_scenarios(documents: dict[str, bytes]) -> None:
    callback_path = f"/api/v1/internal/training-jobs/{FIXTURE_JOB_ID}/status"
    ledger = CallbackLedger()
    running, running_disposition = ledger.accept(
        documents["callback/running.json"],
        callback_path=callback_path,
        idempotency_key=RUNNING_CALLBACK_ID,
        configured_bucket="contract-fixture",
        expected_job_id=FIXTURE_JOB_ID,
        expected_user_id=FIXTURE_USER_ID,
        expected_lora_id=FIXTURE_LORA_ID,
    )
    require(running_disposition == "accepted", "running callback was not accepted")
    _, running_duplicate = ledger.accept(
        documents["callback/running.json"],
        callback_path=callback_path,
        idempotency_key=RUNNING_CALLBACK_ID,
        configured_bucket="contract-fixture",
        expected_job_id=FIXTURE_JOB_ID,
        expected_user_id=FIXTURE_USER_ID,
        expected_lora_id=FIXTURE_LORA_ID,
    )
    require(running_duplicate == "duplicate", "running retry was not idempotent")
    succeeded, succeeded_disposition = ledger.accept(
        documents["callback/succeeded.json"],
        callback_path=callback_path,
        idempotency_key=SUCCEEDED_CALLBACK_ID,
        configured_bucket="contract-fixture",
        expected_job_id=FIXTURE_JOB_ID,
        expected_user_id=FIXTURE_USER_ID,
        expected_lora_id=FIXTURE_LORA_ID,
    )
    require(succeeded_disposition == "accepted", "success callback was not accepted")
    _, succeeded_duplicate = ledger.accept(
        documents["callback/succeeded.json"],
        callback_path=callback_path,
        idempotency_key=SUCCEEDED_CALLBACK_ID,
        configured_bucket="contract-fixture",
        expected_job_id=FIXTURE_JOB_ID,
        expected_user_id=FIXTURE_USER_ID,
        expected_lora_id=FIXTURE_LORA_ID,
    )
    require(succeeded_duplicate == "duplicate", "success retry was not idempotent")
    validate_ack(
        documents["callback/accepted-ack.json"],
        callback=succeeded,
        expected_disposition="accepted",
    )
    validate_ack(
        documents["callback/duplicate-ack.json"],
        callback=succeeded,
        expected_disposition="duplicate",
    )
    require(running["status"] == "running", "running fixture status changed")

    for filename, callback_id in (
        ("failed.json", FAILED_CALLBACK_ID),
        ("canceled.json", CANCELED_CALLBACK_ID),
    ):
        alternate_ledger = CallbackLedger()
        _, disposition = alternate_ledger.accept(
            documents[f"callback/{filename}"],
            callback_path=callback_path,
            idempotency_key=callback_id,
            configured_bucket="contract-fixture",
            expected_job_id=FIXTURE_JOB_ID,
            expected_user_id=FIXTURE_USER_ID,
            expected_lora_id=FIXTURE_LORA_ID,
        )
        require(disposition == "accepted", f"{filename} was not accepted")

    control_ledger = ControlSnapshotLedger()
    for filename in ("continue.json", "cancel.json", "terminal.json"):
        _, disposition = control_ledger.observe(
            documents[f"control/{filename}"],
            expected_job_id=FIXTURE_JOB_ID,
            expected_user_id=FIXTURE_USER_ID,
            expected_lora_id=FIXTURE_LORA_ID,
        )
        require(disposition == "accepted", f"{filename} was not accepted")


def expect_contract_error(expected_error: str, operation: Any) -> None:
    try:
        operation()
    except ContractError as error:
        require(
            str(error) == expected_error,
            f"negative fixture failed for an unexpected reason: {error}",
        )
    else:
        raise ContractError(f"negative fixture must fail: {expected_error}")


def validate_invalid_fixtures(valid_documents: dict[str, bytes]) -> None:
    expected_documents = build_invalid_fixture_documents(valid_documents)
    actual_paths = {
        str(path.relative_to(EXAMPLES / "invalid"))
        for root in (INVALID_CALLBACK_EXAMPLES, INVALID_CONTROL_EXAMPLES)
        for path in root.iterdir()
        if path.is_file()
    }
    require(
        actual_paths == set(expected_documents),
        "T0-03 negative fixture file set changed",
    )
    for relative_path, expected_bytes in expected_documents.items():
        actual_bytes = (EXAMPLES / "invalid" / relative_path).read_bytes()
        require(
            actual_bytes == expected_bytes,
            f"invalid/{relative_path} is not reproducible byte-for-byte",
        )

    callback_path = f"/api/v1/internal/training-jobs/{FIXTURE_JOB_ID}/status"
    expect_contract_error(
        "adapterS3Uri is outside the callback job prefix",
        lambda: validate_callback_request(
            expected_documents["callback/wrong-success-prefix.json"],
            callback_path=callback_path,
            idempotency_key=SUCCEEDED_CALLBACK_ID,
            configured_bucket="contract-fixture",
            expected_job_id=FIXTURE_JOB_ID,
            expected_user_id=FIXTURE_USER_ID,
            expected_lora_id=FIXTURE_LORA_ID,
        ),
    )

    callback_ledger = CallbackLedger()
    callback_ledger.accept(
        valid_documents["callback/running.json"],
        callback_path=callback_path,
        idempotency_key=RUNNING_CALLBACK_ID,
        configured_bucket="contract-fixture",
        expected_job_id=FIXTURE_JOB_ID,
        expected_user_id=FIXTURE_USER_ID,
        expected_lora_id=FIXTURE_LORA_ID,
    )
    callback_ledger.accept(
        valid_documents["callback/succeeded.json"],
        callback_path=callback_path,
        idempotency_key=SUCCEEDED_CALLBACK_ID,
        configured_bucket="contract-fixture",
        expected_job_id=FIXTURE_JOB_ID,
        expected_user_id=FIXTURE_USER_ID,
        expected_lora_id=FIXTURE_LORA_ID,
    )
    expect_contract_error(
        "callbackId reused with different payload bytes",
        lambda: callback_ledger.accept(
            expected_documents["callback/reused-callback-id.json"],
            callback_path=callback_path,
            idempotency_key=SUCCEEDED_CALLBACK_ID,
            configured_bucket="contract-fixture",
            expected_job_id=FIXTURE_JOB_ID,
            expected_user_id=FIXTURE_USER_ID,
            expected_lora_id=FIXTURE_LORA_ID,
        ),
    )
    expect_contract_error(
        "invalid callback transition succeeded->failed",
        lambda: callback_ledger.accept(
            expected_documents["callback/conflicting-terminal.json"],
            callback_path=callback_path,
            idempotency_key=CONFLICTING_CALLBACK_ID,
            configured_bucket="contract-fixture",
            expected_job_id=FIXTURE_JOB_ID,
            expected_user_id=FIXTURE_USER_ID,
            expected_lora_id=FIXTURE_LORA_ID,
        ),
    )
    expect_contract_error(
        (
            "cancel control response fields differ: expected "
            "['action', 'cancelReason', 'cancelRequestedAt', 'jobId', 'loraId', "
            "'revision', 'schemaVersion', 'status', 'updatedAt', 'userId'], got "
            "['action', 'jobId', 'loraId', 'revision', 'schemaVersion', 'status', "
            "'updatedAt', 'userId']"
        ),
        lambda: validate_control_response(
            expected_documents["control/ambiguous-cancel.json"],
            expected_job_id=FIXTURE_JOB_ID,
            expected_user_id=FIXTURE_USER_ID,
            expected_lora_id=FIXTURE_LORA_ID,
        ),
    )
    control_ledger = ControlSnapshotLedger()
    control_ledger.observe(
        valid_documents["control/continue.json"],
        expected_job_id=FIXTURE_JOB_ID,
        expected_user_id=FIXTURE_USER_ID,
        expected_lora_id=FIXTURE_LORA_ID,
    )
    control_ledger.observe(
        valid_documents["control/cancel.json"],
        expected_job_id=FIXTURE_JOB_ID,
        expected_user_id=FIXTURE_USER_ID,
        expected_lora_id=FIXTURE_LORA_ID,
    )
    expect_contract_error(
        "cancel action cannot revert to continue",
        lambda: control_ledger.observe(
            expected_documents["control/cancel-reversal.json"],
            expected_job_id=FIXTURE_JOB_ID,
            expected_user_id=FIXTURE_USER_ID,
            expected_lora_id=FIXTURE_LORA_ID,
        ),
    )


def validate_all() -> None:
    validate_schema_documents()
    validate_openapi_document()
    validate_dependency_fixtures()
    valid_documents = validate_fixture_reproducibility()
    validate_positive_scenarios(valid_documents)
    validate_invalid_fixtures(valid_documents)


def main() -> None:
    validate_all()
    print("T0-03 callback and cancellation contract validation passed")


if __name__ == "__main__":
    main()
