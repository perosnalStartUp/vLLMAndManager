#!/usr/bin/env python3
"""Validate the T0-01 Training SQS job contract without third-party dependencies."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, cast
from urllib.parse import unquote, urlparse
from uuid import UUID


ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples"
W0_MODEL_MANIFEST = ROOT.parent / "w0" / "examples" / "model-manifest.json"
SCHEMA_VERSION = "training-job-v1"
MODEL_ID = "qwen-7b"
MAX_MESSAGE_BYTES = 65_536
MAX_SOURCE_OBJECT_KEYS = 128
MAX_URI_LENGTH = 2_048
MAX_SOURCE_KEY_LENGTH = 1_024
MAX_CALLBACK_PATH_LENGTH = 256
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
UUID_SEGMENT = (
    r"[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-"
    r"[89ab][0-9a-f]{3}-[0-9a-f]{12}"
)
SOURCE_KEY_PATTERN = re.compile(
    rf"^datasets/(?P<user>{UUID_SEGMENT})/(?P<dataset>{UUID_SEGMENT})/"
    rf"source/(?P<source>{UUID_SEGMENT})/(?P<filename>[^/]+\.md)$"
)


class ContractError(ValueError):
    """Raised when a T0 contract invariant is violated."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def load_json_bytes(path: Path) -> bytes:
    return path.read_bytes()


def parse_message_bytes(payload: bytes) -> dict[str, Any]:
    require(len(payload) <= MAX_MESSAGE_BYTES, "message exceeds 65536 UTF-8 bytes")
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ContractError("message must be valid UTF-8") from error
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ContractError("message must be valid JSON") from error
    require(isinstance(value, dict), "message must be a JSON object")
    return cast(dict[str, Any], value)


def load_json(path: Path) -> dict[str, Any]:
    return parse_message_bytes(load_json_bytes(path))


def require_exact_fields(message: dict[str, Any]) -> None:
    actual = set(message)
    require(
        actual == REQUIRED_FIELDS,
        f"message fields differ: expected {sorted(REQUIRED_FIELDS)}, got {sorted(actual)}",
    )


def require_uuid(value: Any, label: str) -> str:
    require(isinstance(value, str), f"{label} must be a UUID string")
    uuid_value = cast(str, value)
    try:
        parsed = UUID(uuid_value)
    except (AttributeError, ValueError) as error:
        raise ContractError(f"{label} must be a UUID") from error
    require(
        str(parsed) == uuid_value, f"{label} must use canonical lowercase UUID form"
    )
    require(
        parsed.version in {1, 2, 3, 4, 5}, f"{label} must carry an RFC 4122 version"
    )
    return uuid_value


def require_configured_bucket(value: str) -> str:
    require(
        isinstance(value, str) and bool(value),
        "configured bucket must be a non-empty string",
    )
    require(len(value) <= 63, "configured bucket is too long")
    require(
        re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", value) is not None,
        "configured bucket is not a canonical S3 bucket name",
    )
    return value


def parse_s3_uri(value: Any, label: str, *, trailing_slash: bool) -> tuple[str, str]:
    require(isinstance(value, str), f"{label} must be a string")
    require(
        len(value) <= MAX_URI_LENGTH, f"{label} exceeds {MAX_URI_LENGTH} characters"
    )
    parsed = urlparse(value)
    require(parsed.scheme == "s3", f"{label} must use s3://")
    require(bool(parsed.netloc), f"{label} must include a bucket")
    require(bool(parsed.path.lstrip("/")), f"{label} must include an object key")
    require(
        not parsed.params and not parsed.query and not parsed.fragment,
        f"{label} cannot contain URI parameters",
    )
    require(
        "%" not in parsed.path, f"{label} must not use percent-encoded path segments"
    )
    key = unquote(parsed.path.lstrip("/"))
    require("\\" not in key, f"{label} must not contain backslashes")
    require("//" not in key, f"{label} must not contain empty path segments")
    require(
        all(segment not in {".", ".."} for segment in key.split("/")),
        f"{label} contains path traversal",
    )
    if trailing_slash:
        require(value.endswith("/"), f"{label} must end with /")
    else:
        require(not value.endswith("/"), f"{label} must name an object, not a prefix")
    return parsed.netloc, key


def validate_schema_document() -> None:
    schema_path = ROOT / "training-job.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    require(isinstance(schema, dict), "training job schema must be a JSON object")
    require(
        schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        "training job schema must use JSON Schema 2020-12",
    )
    require(schema.get("type") == "object", "training job schema root must be object")
    require(
        schema.get("additionalProperties") is False,
        "training job schema must reject unknown fields",
    )
    require(
        set(schema.get("required", [])) == REQUIRED_FIELDS,
        "schema required fields differ",
    )
    require(
        schema.get("properties", {}).get("schemaVersion", {}).get("const")
        == SCHEMA_VERSION,
        "schema version changed",
    )
    require(
        schema.get("properties", {}).get("modelId", {}).get("const") == MODEL_ID,
        "schema modelId changed",
    )
    require(
        schema.get("x-maxUtf8Bytes") == MAX_MESSAGE_BYTES, "schema byte limit changed"
    )
    source_schema = schema.get("properties", {}).get("sourceObjectKeys", {})
    require(
        source_schema.get("minItems") == 1,
        "sourceObjectKeys must require at least one key",
    )
    require(
        source_schema.get("maxItems") == MAX_SOURCE_OBJECT_KEYS,
        "sourceObjectKeys limit changed",
    )
    require(source_schema.get("uniqueItems") is True, "sourceObjectKeys must be unique")


def validate_w0_model_dependency() -> None:
    model = json.loads(W0_MODEL_MANIFEST.read_text(encoding="utf-8"))
    require(isinstance(model, dict), "W0 model manifest must be a JSON object")
    require(
        model.get("modelId") == MODEL_ID,
        "T0 modelId does not match the frozen W0 model",
    )


def validate_source_keys(
    value: Any,
    *,
    expected_user_id: str,
    expected_dataset_id: str,
) -> None:
    require(isinstance(value, list), "sourceObjectKeys must be an array")
    require(
        1 <= len(value) <= MAX_SOURCE_OBJECT_KEYS,
        "sourceObjectKeys count must be between 1 and 128",
    )
    require(
        all(isinstance(key, str) for key in value),
        "sourceObjectKeys entries must be strings",
    )
    require(len(value) == len(set(value)), "sourceObjectKeys must be unique")
    for key in value:
        key = cast(str, key)
        require(
            1 <= len(key) <= MAX_SOURCE_KEY_LENGTH,
            "sourceObjectKeys entry exceeds 1024 characters",
        )
        require(
            "\\" not in key and "//" not in key,
            "sourceObjectKeys entry is not canonical",
        )
        require("%" not in key, "sourceObjectKeys entry must not use percent encoding")
        require(
            all(segment not in {".", ".."} for segment in key.split("/")),
            "sourceObjectKeys entry contains path traversal",
        )
        match = SOURCE_KEY_PATTERN.fullmatch(key)
        require(
            match is not None,
            "sourceObjectKeys entry is outside the canonical source prefix",
        )
        assert match is not None
        require(
            match.group("user") == expected_user_id,
            "sourceObjectKeys userId does not match the job",
        )
        require(
            match.group("dataset") == expected_dataset_id,
            "sourceObjectKeys datasetId does not match datasetS3Uri",
        )
        filename = match.group("filename")
        require(
            not any(ord(character) < 32 for character in filename),
            "sourceObjectKeys filename contains control characters",
        )


def validate_job_message(message: dict[str, Any], configured_bucket: str) -> None:
    require_exact_fields(message)
    require(
        message["schemaVersion"] == SCHEMA_VERSION,
        "unsupported training job schemaVersion",
    )
    job_id = require_uuid(message["jobId"], "jobId")
    user_id = require_uuid(message["userId"], "userId")
    require_uuid(message["loraId"], "loraId")
    require(
        message["modelId"] == MODEL_ID, "modelId does not match the frozen W0 model"
    )
    bucket = require_configured_bucket(configured_bucket)

    dataset_bucket, dataset_key = parse_s3_uri(
        message["datasetS3Uri"],
        "datasetS3Uri",
        trailing_slash=False,
    )
    require(dataset_bucket == bucket, "datasetS3Uri bucket is not configured")
    dataset_match = re.fullmatch(
        rf"datasets/(?P<user>{UUID_SEGMENT})/(?P<dataset>{UUID_SEGMENT})/processed\.jsonl",
        dataset_key,
    )
    require(
        dataset_match is not None,
        "datasetS3Uri is outside the canonical processed dataset path",
    )
    assert dataset_match is not None
    require(
        dataset_match.group("user") == user_id,
        "datasetS3Uri userId does not match the job",
    )
    dataset_id = require_uuid(dataset_match.group("dataset"), "datasetId")

    expected_prefixes = {
        "adapterOutputPrefix": f"adapters/{user_id}/{job_id}/",
        "trainingLogPrefix": f"training-logs/{job_id}/",
        "checkpointPrefix": f"checkpoints/{job_id}/",
    }
    for field, expected_key in expected_prefixes.items():
        field_bucket, field_key = parse_s3_uri(
            message[field], field, trailing_slash=True
        )
        require(field_bucket == bucket, f"{field} bucket is not configured")
        require(
            field_key == expected_key, f"{field} is outside its canonical job prefix"
        )

    validate_source_keys(
        message["sourceObjectKeys"],
        expected_user_id=user_id,
        expected_dataset_id=dataset_id,
    )

    callback_path = message["callbackPath"]
    require(isinstance(callback_path, str), "callbackPath must be a string")
    require(
        len(callback_path) <= MAX_CALLBACK_PATH_LENGTH,
        "callbackPath exceeds 256 characters",
    )
    expected_callback = f"/api/v1/internal/training-jobs/{job_id}/status"
    require(callback_path == expected_callback, "callbackPath does not match jobId")


def validate_message_bytes(payload: bytes, configured_bucket: str) -> dict[str, Any]:
    message = parse_message_bytes(payload)
    validate_job_message(message, configured_bucket)
    return message


def validate_invalid_fixtures() -> None:
    expected_errors = {
        "unknown-version.json": "unsupported training job schemaVersion",
        "wrong-adapter-prefix.json": "adapterOutputPrefix is outside its canonical job prefix",
        "wrong-callback-job.json": "callbackPath does not match jobId",
        "mismatched-source-dataset.json": "sourceObjectKeys datasetId does not match datasetS3Uri",
    }
    invalid_root = EXAMPLES / "invalid"
    actual_names = {path.name for path in invalid_root.glob("*.json")}
    require(actual_names == set(expected_errors), "negative fixture set changed")
    for filename, expected_error in expected_errors.items():
        try:
            validate_message_bytes(
                (invalid_root / filename).read_bytes(), "contract-fixture"
            )
        except ContractError as error:
            require(
                str(error) == expected_error,
                f"{filename} failed for an unexpected reason: {error}",
            )
        else:
            raise ContractError(f"{filename} must be rejected")


def validate_all() -> None:
    validate_schema_document()
    validate_w0_model_dependency()
    validate_message_bytes(
        (EXAMPLES / "training-job.json").read_bytes(), "contract-fixture"
    )
    validate_invalid_fixtures()


def main() -> None:
    validate_all()
    print("T0-01 training job contract validation passed")


if __name__ == "__main__":
    main()
