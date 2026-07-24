#!/usr/bin/env python3
"""Validate T0-02 dataset, lineage, split and manifest contracts."""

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
    MODEL_ID,
    SOURCE_KEY_PATTERN,
    W0_MODEL_MANIFEST,
    parse_s3_uri,
    require,
    require_configured_bucket,
    require_uuid,
)


ROOT = Path(__file__).resolve().parent
DATASET_EXAMPLES = EXAMPLES / "dataset"
INVALID_DATASET_EXAMPLES = EXAMPLES / "invalid" / "dataset"
SOURCE_LINEAGE_VERSION = "source-lineage-v1"
NORMALIZED_RECORD_VERSION = "normalized-record-v1"
PAIRED_RECORD_VERSION = "paired-record-v1"
DATASET_MANIFEST_VERSION = "dataset-manifest-v1"
DATASET_VERSION = "v1"
MAX_SOURCES = 128
MAX_RECORDS = 100_000
MAX_NORMALIZED_LINE_BYTES = 262_144
MAX_PAIRED_LINE_BYTES = 524_288
MAX_MANIFEST_BYTES = 1_048_576
MAX_TEXT_BYTES = 131_072
MAX_LINEAGE_REFERENCES = 64
MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
CHUNK_ID_PATTERN = re.compile(r"^chunk-[0-9a-f]{64}$")
PAIR_ID_PATTERN = re.compile(r"^pair-[0-9a-f]{64}$")

SOURCE_FIELDS = {
    "schemaVersion",
    "datasetId",
    "userId",
    "sourceId",
    "sourceObjectKey",
    "sourceSha256",
}
NORMALIZED_FIELDS = SOURCE_FIELDS | {
    "chunkId",
    "chunkIndex",
    "normalizedText",
    "contentSha256",
    "lineageSha256",
}
PAIRED_FIELDS = {
    "schemaVersion",
    "datasetId",
    "pairId",
    "split",
    "sourceIds",
    "chunkIds",
    "messages",
    "inputSha256",
    "targetSha256",
    "lineageSha256",
}
MANIFEST_FIELDS = {
    "schemaVersion",
    "datasetVersion",
    "datasetId",
    "userId",
    "modelId",
    "tokenizer",
    "sources",
    "sourceLineageSha256",
    "files",
    "splits",
    "createdAt",
}
FILE_FIELDS = {
    "uri",
    "recordSchemaVersion",
    "recordCount",
    "sizeBytes",
    "sha256",
}
SPLIT_FIELDS = {"recordCount", "sourceIds"}
MESSAGE_FIELDS = {"role", "content"}

FIXTURE_USER_ID = "00000000-0000-4000-8000-000000000002"
FIXTURE_DATASET_ID = "00000000-0000-4000-8000-000000000004"
FIXTURE_CREATED_AT = "2026-07-23T21:30:00-04:00"
FIXTURE_SOURCE_INPUTS = (
    {
        "sourceId": "00000000-0000-4000-8000-000000000005",
        "filename": "train.md",
        "sourceBytes": b"[REDACTED_SOURCE_TRAIN]\n",
        "normalizedText": "[REDACTED_NORMALIZED_TRAIN]",
        "split": "train",
        "userText": "[REDACTED_INPUT_TRAIN]",
        "assistantText": "[REDACTED_TARGET_TRAIN]",
    },
    {
        "sourceId": "00000000-0000-4000-8000-000000000006",
        "filename": "eval.md",
        "sourceBytes": b"[REDACTED_SOURCE_EVAL]\n",
        "normalizedText": "[REDACTED_NORMALIZED_EVAL]",
        "split": "eval",
        "userText": "[REDACTED_INPUT_EVAL]",
        "assistantText": "[REDACTED_TARGET_EVAL]",
    },
)


def require_object(value: Any, label: str) -> dict[str, Any]:
    require(isinstance(value, dict), f"{label} must be a JSON object")
    return cast(dict[str, Any], value)


def require_array(value: Any, label: str) -> list[Any]:
    require(isinstance(value, list), f"{label} must be an array")
    return cast(list[Any], value)


def require_string(value: Any, label: str) -> str:
    require(isinstance(value, str), f"{label} must be a string")
    return cast(str, value)


def require_integer(value: Any, label: str) -> int:
    require(
        isinstance(value, int) and not isinstance(value, bool),
        f"{label} must be an integer",
    )
    return cast(int, value)


def require_exact_fields(value: dict[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    require(
        actual == expected,
        f"{label} fields differ: expected {sorted(expected)}, got {sorted(actual)}",
    )


def require_sha256(value: Any, label: str) -> str:
    text = require_string(value, label)
    require(
        SHA256_PATTERN.fullmatch(text) is not None, f"{label} must be lowercase SHA-256"
    )
    return text


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def canonical_json_line(value: Any) -> bytes:
    return canonical_json_bytes(value) + b"\n"


def render_json_document(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def parse_json_document(payload: bytes, label: str, max_bytes: int) -> dict[str, Any]:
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


def parse_canonical_jsonl(
    payload: bytes,
    *,
    label: str,
    max_line_bytes: int,
) -> list[dict[str, Any]]:
    require(bool(payload), f"{label} must not be empty")
    require(payload.endswith(b"\n"), f"{label} must end with LF")
    require(b"\r" not in payload, f"{label} must use LF line endings")
    raw_lines = payload.splitlines(keepends=True)
    require(
        1 <= len(raw_lines) <= MAX_RECORDS,
        f"{label} record count exceeds {MAX_RECORDS}",
    )
    records: list[dict[str, Any]] = []
    for index, raw_line in enumerate(raw_lines):
        require(
            len(raw_line) <= max_line_bytes,
            f"{label} line {index + 1} exceeds {max_line_bytes} UTF-8 bytes",
        )
        require(raw_line != b"\n", f"{label} cannot contain blank lines")
        try:
            value = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ContractError(
                f"{label} line {index + 1} must be canonical UTF-8 JSON"
            ) from error
        record = require_object(value, f"{label} line {index + 1}")
        require(
            raw_line == canonical_json_line(record),
            f"{label} line {index + 1} is not canonical JSONL",
        )
        records.append(record)
    return records


def source_object_key(
    user_id: str, dataset_id: str, source_id: str, filename: str
) -> str:
    return f"datasets/{user_id}/{dataset_id}/source/{source_id}/{filename}"


def make_source_lineage(source_input: dict[str, Any]) -> dict[str, Any]:
    source_id = cast(str, source_input["sourceId"])
    filename = cast(str, source_input["filename"])
    source_bytes = cast(bytes, source_input["sourceBytes"])
    return {
        "schemaVersion": SOURCE_LINEAGE_VERSION,
        "datasetId": FIXTURE_DATASET_ID,
        "userId": FIXTURE_USER_ID,
        "sourceId": source_id,
        "sourceObjectKey": source_object_key(
            FIXTURE_USER_ID,
            FIXTURE_DATASET_ID,
            source_id,
            filename,
        ),
        "sourceSha256": sha256_bytes(source_bytes),
    }


def normalized_lineage_payload(
    *,
    source_id: str,
    source_object_key_value: str,
    source_sha256: str,
    chunk_index: int,
    content_sha256: str,
) -> dict[str, Any]:
    return {
        "chunkIndex": chunk_index,
        "contentSha256": content_sha256,
        "sourceId": source_id,
        "sourceObjectKey": source_object_key_value,
        "sourceSha256": source_sha256,
    }


def make_normalized_record(
    source: dict[str, Any],
    normalized_text: str,
    *,
    chunk_index: int = 0,
) -> dict[str, Any]:
    content_sha256 = sha256_bytes(normalized_text.encode("utf-8"))
    lineage_payload = normalized_lineage_payload(
        source_id=cast(str, source["sourceId"]),
        source_object_key_value=cast(str, source["sourceObjectKey"]),
        source_sha256=cast(str, source["sourceSha256"]),
        chunk_index=chunk_index,
        content_sha256=content_sha256,
    )
    lineage_sha256 = sha256_bytes(canonical_json_bytes(lineage_payload))
    return {
        **source,
        "schemaVersion": NORMALIZED_RECORD_VERSION,
        "chunkId": f"chunk-{lineage_sha256}",
        "chunkIndex": chunk_index,
        "normalizedText": normalized_text,
        "contentSha256": content_sha256,
        "lineageSha256": lineage_sha256,
    }


def pair_lineage_payload(source_ids: list[str], chunk_ids: list[str]) -> dict[str, Any]:
    return {
        "chunkIds": sorted(chunk_ids),
        "sourceIds": sorted(source_ids),
    }


def pair_identity_payload(
    *,
    dataset_id: str,
    source_ids: list[str],
    chunk_ids: list[str],
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    return {
        "chunkIds": sorted(chunk_ids),
        "datasetId": dataset_id,
        "messages": messages,
        "sourceIds": sorted(source_ids),
    }


def make_paired_record(
    normalized_record: dict[str, Any],
    *,
    split: str,
    user_text: str,
    assistant_text: str,
) -> dict[str, Any]:
    source_ids = [cast(str, normalized_record["sourceId"])]
    chunk_ids = [cast(str, normalized_record["chunkId"])]
    messages = [
        {"role": "system", "content": "Rewrite without inventing facts."},
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]
    lineage_sha256 = sha256_bytes(
        canonical_json_bytes(pair_lineage_payload(source_ids, chunk_ids))
    )
    pair_sha256 = sha256_bytes(
        canonical_json_bytes(
            pair_identity_payload(
                dataset_id=FIXTURE_DATASET_ID,
                source_ids=source_ids,
                chunk_ids=chunk_ids,
                messages=messages,
            )
        )
    )
    return {
        "schemaVersion": PAIRED_RECORD_VERSION,
        "datasetId": FIXTURE_DATASET_ID,
        "pairId": f"pair-{pair_sha256}",
        "split": split,
        "sourceIds": source_ids,
        "chunkIds": chunk_ids,
        "messages": messages,
        "inputSha256": sha256_bytes(user_text.encode("utf-8")),
        "targetSha256": sha256_bytes(assistant_text.encode("utf-8")),
        "lineageSha256": lineage_sha256,
    }


def build_fixture_bundle() -> dict[str, bytes]:
    sources = sorted(
        (make_source_lineage(source_input) for source_input in FIXTURE_SOURCE_INPUTS),
        key=lambda value: cast(str, value["sourceId"]),
    )
    source_by_id = {cast(str, source["sourceId"]): source for source in sources}
    normalized_records: list[dict[str, Any]] = []
    paired_records: list[dict[str, Any]] = []
    for source_input in FIXTURE_SOURCE_INPUTS:
        source_id = cast(str, source_input["sourceId"])
        normalized = make_normalized_record(
            source_by_id[source_id],
            cast(str, source_input["normalizedText"]),
        )
        normalized_records.append(normalized)
        paired_records.append(
            make_paired_record(
                normalized,
                split=cast(str, source_input["split"]),
                user_text=cast(str, source_input["userText"]),
                assistant_text=cast(str, source_input["assistantText"]),
            )
        )
    normalized_records.sort(key=lambda value: cast(str, value["chunkId"]))
    paired_records.sort(key=lambda value: cast(str, value["pairId"]))
    raw_bytes = b"".join(canonical_json_line(record) for record in normalized_records)
    processed_bytes = b"".join(canonical_json_line(record) for record in paired_records)
    source_lineage_sha256 = sha256_bytes(canonical_json_line(sources))
    split_records = {
        split: [record for record in paired_records if record["split"] == split]
        for split in ("train", "eval")
    }
    manifest = {
        "schemaVersion": DATASET_MANIFEST_VERSION,
        "datasetVersion": DATASET_VERSION,
        "datasetId": FIXTURE_DATASET_ID,
        "userId": FIXTURE_USER_ID,
        "modelId": MODEL_ID,
        "tokenizer": {
            "repo": MODEL_REPO,
            "revision": MODEL_REVISION,
        },
        "sources": sources,
        "sourceLineageSha256": source_lineage_sha256,
        "files": {
            "raw.jsonl": {
                "uri": (
                    f"s3://contract-fixture/datasets/{FIXTURE_USER_ID}/"
                    f"{FIXTURE_DATASET_ID}/raw.jsonl"
                ),
                "recordSchemaVersion": NORMALIZED_RECORD_VERSION,
                "recordCount": len(normalized_records),
                "sizeBytes": len(raw_bytes),
                "sha256": sha256_bytes(raw_bytes),
            },
            "processed.jsonl": {
                "uri": (
                    f"s3://contract-fixture/datasets/{FIXTURE_USER_ID}/"
                    f"{FIXTURE_DATASET_ID}/processed.jsonl"
                ),
                "recordSchemaVersion": PAIRED_RECORD_VERSION,
                "recordCount": len(paired_records),
                "sizeBytes": len(processed_bytes),
                "sha256": sha256_bytes(processed_bytes),
            },
        },
        "splits": {
            "strategy": "source-disjoint-v1",
            **{
                split: {
                    "recordCount": len(records),
                    "sourceIds": sorted(
                        {
                            source_id
                            for record in records
                            for source_id in cast(list[str], record["sourceIds"])
                        }
                    ),
                }
                for split, records in split_records.items()
            },
        },
        "createdAt": FIXTURE_CREATED_AT,
    }
    return {
        "raw.jsonl": raw_bytes,
        "processed.jsonl": processed_bytes,
        "dataset_manifest.json": render_json_document(manifest),
    }


def validate_schema_documents() -> None:
    expected = {
        "source-lineage.schema.json": (SOURCE_LINEAGE_VERSION, None, None),
        "normalized-record.schema.json": (
            NORMALIZED_RECORD_VERSION,
            "x-maxCanonicalLineBytes",
            MAX_NORMALIZED_LINE_BYTES,
        ),
        "paired-record.schema.json": (
            PAIRED_RECORD_VERSION,
            "x-maxCanonicalLineBytes",
            MAX_PAIRED_LINE_BYTES,
        ),
        "dataset-manifest.schema.json": (
            DATASET_MANIFEST_VERSION,
            "x-maxUtf8Bytes",
            MAX_MANIFEST_BYTES,
        ),
    }
    for filename, (version, limit_key, limit_value) in expected.items():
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
        properties = require_object(schema.get("properties"), f"{filename} properties")
        version_schema = require_object(
            properties.get("schemaVersion"),
            f"{filename} schemaVersion",
        )
        require(version_schema.get("const") == version, f"{filename} version changed")
        if limit_key is not None:
            require(
                schema.get(limit_key) == limit_value, f"{filename} safety limit changed"
            )
    manifest_schema = require_object(
        json.loads((ROOT / "dataset-manifest.schema.json").read_text(encoding="utf-8")),
        "dataset manifest schema",
    )
    require(
        manifest_schema.get("x-maxRecordsPerFile") == MAX_RECORDS,
        "dataset record limit changed",
    )


def validate_w0_dependency() -> None:
    model = require_object(
        json.loads(W0_MODEL_MANIFEST.read_text(encoding="utf-8")),
        "W0 model manifest",
    )
    require(model.get("modelId") == MODEL_ID, "dataset modelId does not match W0")
    require(
        model.get("modelRepo") == MODEL_REPO, "dataset model repo does not match W0"
    )
    require(
        model.get("tokenizerRepo") == MODEL_REPO,
        "dataset tokenizer repo does not match W0",
    )
    require(
        model.get("tokenizerRevision") == MODEL_REVISION,
        "dataset tokenizer revision does not match W0",
    )


def validate_source_lineage(
    source: dict[str, Any],
    *,
    expected_user_id: str,
    expected_dataset_id: str,
) -> str:
    require_exact_fields(source, SOURCE_FIELDS, "source lineage")
    require(
        source["schemaVersion"] == SOURCE_LINEAGE_VERSION,
        "unsupported source lineage version",
    )
    require_uuid(source["datasetId"], "source datasetId")
    require(source["datasetId"] == expected_dataset_id, "source datasetId mismatch")
    require_uuid(source["userId"], "source userId")
    require(source["userId"] == expected_user_id, "source userId mismatch")
    source_id = require_uuid(source["sourceId"], "sourceId")
    source_key = require_string(source["sourceObjectKey"], "sourceObjectKey")
    require(len(source_key) <= 1_024, "sourceObjectKey exceeds 1024 characters")
    match = SOURCE_KEY_PATTERN.fullmatch(source_key)
    require(match is not None, "sourceObjectKey is outside the canonical source prefix")
    assert match is not None
    require(match.group("user") == expected_user_id, "sourceObjectKey userId mismatch")
    require(
        match.group("dataset") == expected_dataset_id,
        "sourceObjectKey datasetId mismatch",
    )
    require(match.group("source") == source_id, "sourceObjectKey sourceId mismatch")
    require_sha256(source["sourceSha256"], "sourceSha256")
    return source_id


def validate_normalized_record(
    record: dict[str, Any],
    *,
    source_by_id: dict[str, dict[str, Any]],
    expected_user_id: str,
    expected_dataset_id: str,
) -> tuple[str, str, int]:
    require_exact_fields(record, NORMALIZED_FIELDS, "normalized record")
    require(
        record["schemaVersion"] == NORMALIZED_RECORD_VERSION,
        "unsupported normalized record version",
    )
    source_id = require_uuid(record["sourceId"], "normalized sourceId")
    require(source_id in source_by_id, "normalized record references unknown sourceId")
    source = source_by_id[source_id]
    for field in ("datasetId", "userId", "sourceObjectKey", "sourceSha256"):
        require(
            record[field] == source[field],
            f"normalized {field} does not match source lineage",
        )
    require(record["datasetId"] == expected_dataset_id, "normalized datasetId mismatch")
    require(record["userId"] == expected_user_id, "normalized userId mismatch")
    chunk_index = require_integer(record["chunkIndex"], "chunkIndex")
    require(0 <= chunk_index < MAX_RECORDS, "chunkIndex is outside the contract limit")
    normalized_text = require_string(record["normalizedText"], "normalizedText")
    require(bool(normalized_text), "normalizedText must not be empty")
    require(
        len(normalized_text.encode("utf-8")) <= MAX_TEXT_BYTES,
        f"normalizedText exceeds {MAX_TEXT_BYTES} UTF-8 bytes",
    )
    content_sha256 = sha256_bytes(normalized_text.encode("utf-8"))
    require(
        record["contentSha256"] == content_sha256, "normalized contentSha256 mismatch"
    )
    lineage_payload = normalized_lineage_payload(
        source_id=source_id,
        source_object_key_value=cast(str, source["sourceObjectKey"]),
        source_sha256=cast(str, source["sourceSha256"]),
        chunk_index=chunk_index,
        content_sha256=content_sha256,
    )
    lineage_sha256 = sha256_bytes(canonical_json_bytes(lineage_payload))
    require(
        record["lineageSha256"] == lineage_sha256, "normalized lineageSha256 mismatch"
    )
    expected_chunk_id = f"chunk-{lineage_sha256}"
    chunk_id = require_string(record["chunkId"], "chunkId")
    require(CHUNK_ID_PATTERN.fullmatch(chunk_id) is not None, "invalid chunkId")
    require(chunk_id == expected_chunk_id, "chunkId does not match normalized lineage")
    return chunk_id, source_id, chunk_index


def validate_string_id_array(
    value: Any,
    *,
    label: str,
    pattern: re.Pattern[str] | None = None,
    uuid_values: bool = False,
) -> list[str]:
    items = require_array(value, label)
    require(
        1 <= len(items) <= MAX_LINEAGE_REFERENCES,
        f"{label} count must be between 1 and 64",
    )
    require(
        all(isinstance(item, str) for item in items), f"{label} entries must be strings"
    )
    strings = cast(list[str], items)
    require(strings == sorted(strings), f"{label} must be sorted")
    require(len(strings) == len(set(strings)), f"{label} must be unique")
    for item in strings:
        if uuid_values:
            require_uuid(item, label)
        if pattern is not None:
            require(
                pattern.fullmatch(item) is not None,
                f"{label} contains an invalid identifier",
            )
    return strings


def validate_messages(value: Any) -> list[dict[str, str]]:
    messages_raw = require_array(value, "messages")
    require(
        len(messages_raw) == 3,
        "messages must contain system, user and assistant exactly",
    )
    messages: list[dict[str, str]] = []
    expected_roles = ("system", "user", "assistant")
    for index, expected_role in enumerate(expected_roles):
        message = require_object(messages_raw[index], f"messages[{index}]")
        require_exact_fields(message, MESSAGE_FIELDS, f"messages[{index}]")
        require(
            message["role"] == expected_role,
            f"messages[{index}] role must be {expected_role}",
        )
        content = require_string(message["content"], f"messages[{index}].content")
        require(bool(content), f"messages[{index}].content must not be empty")
        require(
            len(content.encode("utf-8")) <= MAX_TEXT_BYTES,
            f"messages[{index}].content exceeds {MAX_TEXT_BYTES} UTF-8 bytes",
        )
        messages.append({"role": expected_role, "content": content})
    return messages


def validate_paired_record(
    record: dict[str, Any],
    *,
    chunk_to_source: dict[str, str],
    source_by_id: dict[str, dict[str, Any]],
    expected_dataset_id: str,
) -> tuple[str, str, list[str]]:
    require_exact_fields(record, PAIRED_FIELDS, "paired record")
    require(
        record["schemaVersion"] == PAIRED_RECORD_VERSION,
        "unsupported paired record version",
    )
    require_uuid(record["datasetId"], "paired datasetId")
    require(record["datasetId"] == expected_dataset_id, "paired datasetId mismatch")
    split = require_string(record["split"], "split")
    require(split in {"train", "eval"}, "split must be train or eval")
    source_ids = validate_string_id_array(
        record["sourceIds"],
        label="sourceIds",
        uuid_values=True,
    )
    chunk_ids = validate_string_id_array(
        record["chunkIds"],
        label="chunkIds",
        pattern=CHUNK_ID_PATTERN,
    )
    require(
        all(source_id in source_by_id for source_id in source_ids),
        "pair references unknown sourceId",
    )
    require(
        all(chunk_id in chunk_to_source for chunk_id in chunk_ids),
        "pair references unknown chunkId",
    )
    referenced_sources = sorted({chunk_to_source[chunk_id] for chunk_id in chunk_ids})
    require(
        referenced_sources == source_ids, "pair sourceIds do not match chunk lineage"
    )
    messages = validate_messages(record["messages"])
    input_sha256 = sha256_bytes(messages[1]["content"].encode("utf-8"))
    target_sha256 = sha256_bytes(messages[2]["content"].encode("utf-8"))
    require(record["inputSha256"] == input_sha256, "pair inputSha256 mismatch")
    require(record["targetSha256"] == target_sha256, "pair targetSha256 mismatch")
    lineage_sha256 = sha256_bytes(
        canonical_json_bytes(pair_lineage_payload(source_ids, chunk_ids))
    )
    require(record["lineageSha256"] == lineage_sha256, "pair lineageSha256 mismatch")
    pair_sha256 = sha256_bytes(
        canonical_json_bytes(
            pair_identity_payload(
                dataset_id=expected_dataset_id,
                source_ids=source_ids,
                chunk_ids=chunk_ids,
                messages=messages,
            )
        )
    )
    pair_id = require_string(record["pairId"], "pairId")
    require(PAIR_ID_PATTERN.fullmatch(pair_id) is not None, "invalid pairId")
    require(pair_id == f"pair-{pair_sha256}", "pairId does not match pair content")
    return pair_id, split, source_ids


def validate_file_descriptor(
    descriptor_value: Any,
    *,
    label: str,
    expected_uri: str,
    expected_schema_version: str,
    expected_bytes: bytes,
    expected_record_count: int,
    configured_bucket: str,
) -> None:
    descriptor = require_object(descriptor_value, label)
    require_exact_fields(descriptor, FILE_FIELDS, label)
    uri = require_string(descriptor["uri"], f"{label}.uri")
    uri_bucket, _ = parse_s3_uri(uri, f"{label}.uri", trailing_slash=False)
    require(uri_bucket == configured_bucket, f"{label}.uri bucket is not configured")
    require(uri == expected_uri, f"{label}.uri is not canonical")
    require(
        descriptor["recordSchemaVersion"] == expected_schema_version,
        f"{label}.recordSchemaVersion mismatch",
    )
    record_count = require_integer(descriptor["recordCount"], f"{label}.recordCount")
    require(record_count == expected_record_count, f"{label}.recordCount mismatch")
    size_bytes = require_integer(descriptor["sizeBytes"], f"{label}.sizeBytes")
    require(size_bytes == len(expected_bytes), f"{label}.sizeBytes mismatch")
    require(
        descriptor["sha256"] == sha256_bytes(expected_bytes), f"{label}.sha256 mismatch"
    )


def validate_split(
    split_value: Any,
    *,
    label: str,
    expected_record_count: int,
    expected_source_ids: set[str] | None = None,
) -> set[str]:
    split = require_object(split_value, label)
    require_exact_fields(split, SPLIT_FIELDS, label)
    record_count = require_integer(split["recordCount"], f"{label}.recordCount")
    require(record_count == expected_record_count, f"{label}.recordCount mismatch")
    source_ids_raw = require_array(split["sourceIds"], f"{label}.sourceIds")
    require(bool(source_ids_raw), f"{label}.sourceIds must not be empty")
    require(
        len(source_ids_raw) <= MAX_SOURCES, f"{label}.sourceIds exceeds {MAX_SOURCES}"
    )
    require(
        all(isinstance(value, str) for value in source_ids_raw),
        f"{label}.sourceIds must be strings",
    )
    source_ids = cast(list[str], source_ids_raw)
    require(source_ids == sorted(source_ids), f"{label}.sourceIds must be sorted")
    require(
        len(source_ids) == len(set(source_ids)), f"{label}.sourceIds must be unique"
    )
    for source_id in source_ids:
        require_uuid(source_id, f"{label}.sourceId")
    source_set = set(source_ids)
    if expected_source_ids is not None:
        require(source_set == expected_source_ids, f"{label}.sourceIds mismatch")
    return source_set


def validate_dataset_bundle(
    *,
    raw_bytes: bytes,
    processed_bytes: bytes,
    manifest_bytes: bytes,
    configured_bucket: str,
) -> None:
    bucket = require_configured_bucket(configured_bucket)
    raw_records = parse_canonical_jsonl(
        raw_bytes,
        label="raw.jsonl",
        max_line_bytes=MAX_NORMALIZED_LINE_BYTES,
    )
    paired_records = parse_canonical_jsonl(
        processed_bytes,
        label="processed.jsonl",
        max_line_bytes=MAX_PAIRED_LINE_BYTES,
    )
    manifest = parse_json_document(
        manifest_bytes,
        "dataset_manifest.json",
        MAX_MANIFEST_BYTES,
    )
    require_exact_fields(manifest, MANIFEST_FIELDS, "dataset manifest")
    require(
        manifest["schemaVersion"] == DATASET_MANIFEST_VERSION,
        "unsupported dataset manifest version",
    )
    dataset_version = require_string(manifest["datasetVersion"], "datasetVersion")
    require(
        VERSION_PATTERN.fullmatch(dataset_version) is not None, "invalid datasetVersion"
    )
    dataset_id = require_uuid(manifest["datasetId"], "manifest datasetId")
    user_id = require_uuid(manifest["userId"], "manifest userId")
    require(manifest["modelId"] == MODEL_ID, "manifest modelId does not match W0")
    tokenizer = require_object(manifest["tokenizer"], "manifest tokenizer")
    require_exact_fields(tokenizer, {"repo", "revision"}, "manifest tokenizer")
    require(
        tokenizer["repo"] == MODEL_REPO, "manifest tokenizer repo does not match W0"
    )
    require(
        tokenizer["revision"] == MODEL_REVISION,
        "manifest tokenizer revision does not match W0",
    )
    sources_raw = require_array(manifest["sources"], "manifest sources")
    require(
        1 <= len(sources_raw) <= MAX_SOURCES,
        "manifest source count is outside the contract limit",
    )
    sources = [require_object(source, "manifest source") for source in sources_raw]
    source_ids = [
        validate_source_lineage(
            source,
            expected_user_id=user_id,
            expected_dataset_id=dataset_id,
        )
        for source in sources
    ]
    require(
        source_ids == sorted(source_ids), "manifest sources must be sorted by sourceId"
    )
    require(
        len(source_ids) == len(set(source_ids)), "manifest sourceIds must be unique"
    )
    source_by_id = dict(zip(source_ids, sources, strict=True))
    expected_source_lineage_sha256 = sha256_bytes(canonical_json_line(sources))
    require(
        manifest["sourceLineageSha256"] == expected_source_lineage_sha256,
        "manifest sourceLineageSha256 mismatch",
    )

    chunk_to_source: dict[str, str] = {}
    chunk_indexes: dict[str, list[int]] = {source_id: [] for source_id in source_ids}
    chunk_ids_in_order: list[str] = []
    for record in raw_records:
        chunk_id, source_id, chunk_index = validate_normalized_record(
            record,
            source_by_id=source_by_id,
            expected_user_id=user_id,
            expected_dataset_id=dataset_id,
        )
        require(chunk_id not in chunk_to_source, "raw.jsonl chunkIds must be unique")
        chunk_to_source[chunk_id] = source_id
        chunk_indexes[source_id].append(chunk_index)
        chunk_ids_in_order.append(chunk_id)
    require(
        chunk_ids_in_order == sorted(chunk_ids_in_order),
        "raw.jsonl must be sorted by chunkId",
    )
    for source_id, indexes in chunk_indexes.items():
        if indexes:
            require(
                sorted(indexes) == list(range(len(indexes))),
                f"raw.jsonl chunkIndex sequence is not contiguous for source {source_id}",
            )

    pair_ids_in_order: list[str] = []
    split_record_counts = {"train": 0, "eval": 0}
    split_source_ids: dict[str, set[str]] = {"train": set(), "eval": set()}
    for record in paired_records:
        pair_id, split, record_source_ids = validate_paired_record(
            record,
            chunk_to_source=chunk_to_source,
            source_by_id=source_by_id,
            expected_dataset_id=dataset_id,
        )
        require(
            pair_id not in pair_ids_in_order, "processed.jsonl pairIds must be unique"
        )
        pair_ids_in_order.append(pair_id)
        split_record_counts[split] += 1
        split_source_ids[split].update(record_source_ids)
    require(
        pair_ids_in_order == sorted(pair_ids_in_order),
        "processed.jsonl must be sorted by pairId",
    )
    require(split_record_counts["train"] > 0, "train split must not be empty")
    require(split_record_counts["eval"] > 0, "eval split must not be empty")
    require(
        split_source_ids["train"].isdisjoint(split_source_ids["eval"]),
        "train and eval source sets overlap",
    )

    files = require_object(manifest["files"], "manifest files")
    require_exact_fields(files, {"raw.jsonl", "processed.jsonl"}, "manifest files")
    dataset_prefix = f"s3://{bucket}/datasets/{user_id}/{dataset_id}/"
    validate_file_descriptor(
        files["raw.jsonl"],
        label="raw.jsonl descriptor",
        expected_uri=f"{dataset_prefix}raw.jsonl",
        expected_schema_version=NORMALIZED_RECORD_VERSION,
        expected_bytes=raw_bytes,
        expected_record_count=len(raw_records),
        configured_bucket=bucket,
    )
    validate_file_descriptor(
        files["processed.jsonl"],
        label="processed.jsonl descriptor",
        expected_uri=f"{dataset_prefix}processed.jsonl",
        expected_schema_version=PAIRED_RECORD_VERSION,
        expected_bytes=processed_bytes,
        expected_record_count=len(paired_records),
        configured_bucket=bucket,
    )

    splits = require_object(manifest["splits"], "manifest splits")
    require_exact_fields(splits, {"strategy", "train", "eval"}, "manifest splits")
    require(splits["strategy"] == "source-disjoint-v1", "unsupported split strategy")
    manifest_train_sources = validate_split(
        splits["train"],
        label="train split",
        expected_record_count=split_record_counts["train"],
    )
    manifest_eval_sources = validate_split(
        splits["eval"],
        label="eval split",
        expected_record_count=split_record_counts["eval"],
    )
    require(
        manifest_train_sources.isdisjoint(manifest_eval_sources),
        "train and eval source sets overlap",
    )
    require(
        manifest_train_sources == split_source_ids["train"],
        "train split.sourceIds mismatch",
    )
    require(
        manifest_eval_sources == split_source_ids["eval"],
        "eval split.sourceIds mismatch",
    )
    created_at = require_string(manifest["createdAt"], "manifest createdAt")
    try:
        parsed_timestamp = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except ValueError as error:
        raise ContractError("manifest createdAt must be ISO-8601") from error
    require(
        parsed_timestamp.tzinfo is not None,
        "manifest createdAt must include a timezone",
    )


def validate_fixture_reproducibility() -> dict[str, bytes]:
    expected_bundle = build_fixture_bundle()
    actual_names = {path.name for path in DATASET_EXAMPLES.iterdir() if path.is_file()}
    require(
        actual_names == set(expected_bundle), "T0-02 positive fixture file set changed"
    )
    for filename, expected_bytes in expected_bundle.items():
        actual_bytes = (DATASET_EXAMPLES / filename).read_bytes()
        require(
            actual_bytes == expected_bytes,
            f"{filename} is not reproducible byte-for-byte",
        )
    return expected_bundle


def validate_invalid_dataset_fixtures(valid_bundle: dict[str, bytes]) -> None:
    cases = {
        "overlapping-splits.json": "train and eval source sets overlap",
        "wrong-processed-sha.json": "processed.jsonl descriptor.sha256 mismatch",
        "tampered-normalized.jsonl": "normalized contentSha256 mismatch",
    }
    actual_names = {
        path.name for path in INVALID_DATASET_EXAMPLES.iterdir() if path.is_file()
    }
    require(actual_names == set(cases), "T0-02 negative fixture file set changed")
    for filename, expected_error in cases.items():
        raw_bytes = valid_bundle["raw.jsonl"]
        processed_bytes = valid_bundle["processed.jsonl"]
        manifest_bytes = valid_bundle["dataset_manifest.json"]
        invalid_bytes = (INVALID_DATASET_EXAMPLES / filename).read_bytes()
        if filename.endswith(".jsonl"):
            raw_bytes = invalid_bytes
        else:
            manifest_bytes = invalid_bytes
        try:
            validate_dataset_bundle(
                raw_bytes=raw_bytes,
                processed_bytes=processed_bytes,
                manifest_bytes=manifest_bytes,
                configured_bucket="contract-fixture",
            )
        except ContractError as error:
            require(
                str(error) == expected_error,
                f"{filename} failed for an unexpected reason: {error}",
            )
        else:
            raise ContractError(f"{filename} must be rejected")


def validate_all() -> None:
    validate_schema_documents()
    validate_w0_dependency()
    fixture_bundle = validate_fixture_reproducibility()
    validate_dataset_bundle(
        raw_bytes=fixture_bundle["raw.jsonl"],
        processed_bytes=fixture_bundle["processed.jsonl"],
        manifest_bytes=fixture_bundle["dataset_manifest.json"],
        configured_bucket="contract-fixture",
    )
    validate_invalid_dataset_fixtures(fixture_bundle)


def main() -> None:
    validate_all()
    print("T0-02 dataset and lineage contract validation passed")


if __name__ == "__main__":
    main()
