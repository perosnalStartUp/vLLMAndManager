"""Faithful standard-library port of the frozen T0-01 job boundary."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, cast
from urllib.parse import unquote, urlparse
from uuid import UUID

JOB_VERSION = "training-job-v1"
MODEL_ID = "qwen-7b"
MAX_MESSAGE_BYTES = 65_536
MAX_SOURCE_KEYS = 128
MAX_URI_LENGTH = 2_048
MAX_SOURCE_KEY_LENGTH = 1_024
MAX_CALLBACK_PATH_LENGTH = 256
UUID_SEGMENT = (
    r"[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-"
    r"[89ab][0-9a-f]{3}-[0-9a-f]{12}"
)
SOURCE_KEY_PATTERN = re.compile(
    rf"^datasets/(?P<user>{UUID_SEGMENT})/(?P<dataset>{UUID_SEGMENT})/"
    rf"source/(?P<source>{UUID_SEGMENT})/(?P<filename>[^/]+\.md)$"
)
REQUIRED_FIELDS = {
    "schemaVersion",
    "jobId",
    "userId",
    "loraId",
    "modelId",
    "datasetS3Uri",
    "adapterOutputPrefix",
    "trainingLogPrefix",
    "checkpointPrefix",
    "sourceObjectKeys",
    "callbackPath",
}


class JobContractError(ValueError):
    """Raised before a malformed queue message can be owned."""


@dataclass(frozen=True, slots=True)
class JobMessage:
    schema_version: str
    job_id: str
    user_id: str
    lora_id: str
    model_id: str
    dataset_id: str
    dataset_s3_uri: str
    adapter_output_prefix: str
    training_log_prefix: str
    checkpoint_prefix: str
    source_object_keys: tuple[str, ...]
    callback_path: str
    exact_bytes: bytes


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise JobContractError(message)


def canonical_uuid(value: object, label: str) -> str:
    _require(isinstance(value, str), f"{label} must be a UUID string")
    uuid_value = cast(str, value)
    try:
        parsed = UUID(uuid_value)
    except (AttributeError, ValueError):
        raise JobContractError(f"{label} must be a UUID") from None
    _require(str(parsed) == uuid_value, f"{label} must use canonical lowercase UUID form")
    _require(
        parsed.version in {1, 2, 3, 4, 5},
        f"{label} must carry an RFC 4122 version",
    )
    return uuid_value


def validate_bucket_name(value: str) -> str:
    if (
        not isinstance(value, str)
        or re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", value) is None
    ):
        raise ValueError("configured bucket is not a canonical S3 bucket name")
    return value


def _parse_s3_uri(value: object, label: str, *, trailing_slash: bool) -> tuple[str, str]:
    _require(isinstance(value, str), f"{label} must be a string")
    uri = cast(str, value)
    _require(len(uri) <= MAX_URI_LENGTH, f"{label} exceeds {MAX_URI_LENGTH} characters")
    parsed = urlparse(uri)
    _require(parsed.scheme == "s3", f"{label} must use s3://")
    _require(bool(parsed.netloc), f"{label} must include a bucket")
    _require(bool(parsed.path.lstrip("/")), f"{label} must include an object key")
    _require(
        not parsed.params and not parsed.query and not parsed.fragment,
        f"{label} cannot contain URI parameters",
    )
    _require("%" not in parsed.path, f"{label} must not use percent-encoded path segments")
    key = unquote(parsed.path.lstrip("/"))
    _require("\\" not in key, f"{label} must not contain backslashes")
    _require("//" not in key, f"{label} must not contain empty path segments")
    _require(
        all(segment not in {".", ".."} for segment in key.split("/")),
        f"{label} contains path traversal",
    )
    if trailing_slash:
        _require(uri.endswith("/"), f"{label} must end with /")
    else:
        _require(not uri.endswith("/"), f"{label} must name an object, not a prefix")
    return parsed.netloc, key


def _source_keys(
    value: object,
    *,
    user_id: str,
    dataset_id: str,
) -> tuple[str, ...]:
    _require(isinstance(value, list), "sourceObjectKeys must be an array")
    items = cast(list[object], value)
    _require(1 <= len(items) <= MAX_SOURCE_KEYS, "sourceObjectKeys count must be between 1 and 128")
    _require(
        all(isinstance(item, str) for item in items),
        "sourceObjectKeys entries must be strings",
    )
    keys = cast(list[str], items)
    _require(len(keys) == len(set(keys)), "sourceObjectKeys must be unique")
    for key in keys:
        _require(
            1 <= len(key) <= MAX_SOURCE_KEY_LENGTH,
            "sourceObjectKeys entry exceeds 1024 characters",
        )
        _require(
            "\\" not in key and "//" not in key,
            "sourceObjectKeys entry is not canonical",
        )
        _require("%" not in key, "sourceObjectKeys entry must not use percent encoding")
        _require(
            all(segment not in {".", ".."} for segment in key.split("/")),
            "sourceObjectKeys entry contains path traversal",
        )
        match = SOURCE_KEY_PATTERN.fullmatch(key)
        _require(match is not None, "sourceObjectKeys entry is outside the canonical source prefix")
        assert match is not None
        _require(
            match.group("user") == user_id,
            "sourceObjectKeys userId does not match the job",
        )
        _require(
            match.group("dataset") == dataset_id,
            "sourceObjectKeys datasetId does not match datasetS3Uri",
        )
        _require(
            not any(ord(character) < 32 for character in match.group("filename")),
            "sourceObjectKeys filename contains control characters",
        )
    return tuple(keys)


def parse_job_message(payload: bytes, configured_bucket: str) -> JobMessage:
    """Validate raw exact bytes before returning a typed job."""
    bucket = validate_bucket_name(configured_bucket)
    if not isinstance(payload, bytes):
        raise TypeError("queue payload must be bytes")
    _require(len(payload) <= MAX_MESSAGE_BYTES, "message exceeds 65536 UTF-8 bytes")
    try:
        value = json.loads(payload.decode("utf-8"))
    except UnicodeDecodeError:
        raise JobContractError("message must be valid UTF-8") from None
    except json.JSONDecodeError:
        raise JobContractError("message must be valid JSON") from None
    _require(isinstance(value, dict), "message must be a JSON object")
    message = cast(dict[str, Any], value)
    _require(
        set(message) == REQUIRED_FIELDS,
        "message fields differ from the frozen training-job-v1 contract",
    )
    _require(message["schemaVersion"] == JOB_VERSION, "unsupported training job schemaVersion")
    job_id = canonical_uuid(message["jobId"], "jobId")
    user_id = canonical_uuid(message["userId"], "userId")
    lora_id = canonical_uuid(message["loraId"], "loraId")
    _require(message["modelId"] == MODEL_ID, "modelId does not match the frozen W0 model")

    dataset_bucket, dataset_key = _parse_s3_uri(
        message["datasetS3Uri"],
        "datasetS3Uri",
        trailing_slash=False,
    )
    _require(dataset_bucket == bucket, "datasetS3Uri bucket is not configured")
    dataset_match = re.fullmatch(
        rf"datasets/(?P<user>{UUID_SEGMENT})/(?P<dataset>{UUID_SEGMENT})/processed\.jsonl",
        dataset_key,
    )
    _require(
        dataset_match is not None,
        "datasetS3Uri is outside the canonical processed dataset path",
    )
    assert dataset_match is not None
    _require(
        dataset_match.group("user") == user_id,
        "datasetS3Uri userId does not match the job",
    )
    dataset_id = canonical_uuid(dataset_match.group("dataset"), "datasetId")

    expected_prefixes = {
        "adapterOutputPrefix": f"adapters/{user_id}/{job_id}/",
        "trainingLogPrefix": f"training-logs/{job_id}/",
        "checkpointPrefix": f"checkpoints/{job_id}/",
    }
    for field, expected_key in expected_prefixes.items():
        field_bucket, field_key = _parse_s3_uri(
            message[field],
            field,
            trailing_slash=True,
        )
        _require(field_bucket == bucket, f"{field} bucket is not configured")
        _require(field_key == expected_key, f"{field} is outside its canonical job prefix")

    source_object_keys = _source_keys(
        message["sourceObjectKeys"],
        user_id=user_id,
        dataset_id=dataset_id,
    )
    callback_path = message["callbackPath"]
    _require(isinstance(callback_path, str), "callbackPath must be a string")
    callback_path = cast(str, callback_path)
    _require(
        len(callback_path) <= MAX_CALLBACK_PATH_LENGTH,
        "callbackPath exceeds 256 characters",
    )
    _require(
        callback_path == f"/api/v1/internal/training-jobs/{job_id}/status",
        "callbackPath does not match jobId",
    )
    return JobMessage(
        schema_version=JOB_VERSION,
        job_id=job_id,
        user_id=user_id,
        lora_id=lora_id,
        model_id=MODEL_ID,
        dataset_id=dataset_id,
        dataset_s3_uri=cast(str, message["datasetS3Uri"]),
        adapter_output_prefix=cast(str, message["adapterOutputPrefix"]),
        training_log_prefix=cast(str, message["trainingLogPrefix"]),
        checkpoint_prefix=cast(str, message["checkpointPrefix"]),
        source_object_keys=source_object_keys,
        callback_path=callback_path,
        exact_bytes=payload,
    )
