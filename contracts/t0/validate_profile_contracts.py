#!/usr/bin/env python3
"""Validate the frozen T0-04 Training profile without third-party dependencies."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, NoReturn, cast

from validate_contracts import (
    ContractError,
    EXAMPLES,
    MODEL_ID,
    W0_MODEL_MANIFEST,
    require,
)
from validate_dataset_contracts import MAX_RECORDS


ROOT = Path(__file__).resolve().parent
PROFILE_SCHEMA = ROOT / "training-profile.schema.json"
W0_ARTIFACT_SCHEMA = ROOT.parent / "w0" / "artifact-manifest.schema.json"
PROFILE_SCHEMA_VERSION = "training-profile-v1"
PROFILE_ID = "qwen-7b-qlora-v1"
MAX_PROFILE_BYTES = 65_536
MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
CHAT_TEMPLATE_SHA256 = (
    "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"
)
ARTIFACT_SCHEMA_VERSION = "adapter-manifest-v1"
WEIGHTS_FORMAT = "safetensors"
LORA_RANK = 8
MAX_SEQUENCE_TOKENS = 2_048
MAX_TOTAL_RECORDS = 10_000
MAX_TOKENS_PER_JOB = MAX_SEQUENCE_TOKENS * MAX_TOTAL_RECORDS

EXPECTED_PROFILE: dict[str, Any] = {
    "schemaVersion": PROFILE_SCHEMA_VERSION,
    "profileId": PROFILE_ID,
    "verification": {
        "status": "unverified-candidate",
        "assumptionLabel": "[ASSUMPTION]",
        "requiredGates": [
            "real-gpu-training-smoke",
            "peft-reload",
            "working-vllm-load",
            "quality-evaluation",
        ],
    },
    "model": {
        "modelId": MODEL_ID,
        "repo": MODEL_REPO,
        "revision": MODEL_REVISION,
    },
    "tokenizer": {
        "repo": MODEL_REPO,
        "revision": MODEL_REVISION,
        "chatTemplateSha256": CHAT_TEMPLATE_SHA256,
    },
    "artifactCompatibility": {
        "artifactSchemaVersion": ARTIFACT_SCHEMA_VERSION,
        "weightsFormat": WEIGHTS_FORMAT,
        "workingModelId": MODEL_ID,
        "requiredWorkingLoraRank": LORA_RANK,
    },
    "method": "qlora",
    "quantization": {
        "loadIn4Bit": True,
        "quantType": "nf4",
        "useDoubleQuant": True,
        "computeDtype": "bfloat16",
    },
    "lora": {
        "rank": LORA_RANK,
        "alpha": 16,
        "dropout": 0.05,
        "targetModules": [
            "down_proj",
            "gate_proj",
            "k_proj",
            "o_proj",
            "q_proj",
            "up_proj",
            "v_proj",
        ],
    },
    "optimization": {
        "seed": 42,
        "epochs": 1,
        "learningRate": 0.0002,
        "weightDecay": 0.0,
        "warmupRatio": 0.03,
        "scheduler": "cosine",
        "optimizer": "paged_adamw_8bit",
        "perDeviceTrainBatchSize": 1,
        "gradientAccumulationSteps": 16,
        "gradientCheckpointing": True,
        "maxGradNorm": 1.0,
    },
    "dataLimits": {
        "assistantOnlyLoss": True,
        "packing": False,
        "maxSequenceTokens": MAX_SEQUENCE_TOKENS,
        "minTrainRecords": 1,
        "minEvalRecords": 1,
        "maxTrainRecords": MAX_TOTAL_RECORDS - 1,
        "maxEvalRecords": MAX_TOTAL_RECORDS - 1,
        "maxTotalRecords": MAX_TOTAL_RECORDS,
        "maxTokensPerJob": MAX_TOKENS_PER_JOB,
    },
    "evaluation": {
        "strategy": "epoch",
        "requireFiniteMetrics": True,
        "requirePeftReload": True,
        "requireWorkingLoadSmoke": True,
    },
}

PROFILE_FIELDS = set(EXPECTED_PROFILE)
SECTION_NAMES = (
    "verification",
    "model",
    "tokenizer",
    "artifactCompatibility",
    "quantization",
    "lora",
    "optimization",
    "dataLimits",
    "evaluation",
)


def build_profile() -> dict[str, Any]:
    """Return a detached copy of the one frozen profile."""
    return copy.deepcopy(EXPECTED_PROFILE)


def render_json_document(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _reject_json_constant(value: str) -> NoReturn:
    raise ContractError(f"profile must not contain non-finite JSON number {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in result, f"profile contains duplicate key {key}")
        result[key] = value
    return result


def require_object(value: Any, label: str) -> dict[str, Any]:
    require(isinstance(value, dict), f"{label} must be a JSON object")
    return cast(dict[str, Any], value)


def parse_profile_bytes(payload: bytes) -> dict[str, Any]:
    require(
        len(payload) <= MAX_PROFILE_BYTES,
        f"profile exceeds {MAX_PROFILE_BYTES} UTF-8 bytes",
    )
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ContractError("profile must be valid UTF-8") from error
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as error:
        raise ContractError("profile must be valid JSON") from error
    return require_object(value, "profile")


def require_exact_fields(
    value: dict[str, Any],
    expected_fields: set[str],
    label: str,
) -> None:
    actual_fields = set(value)
    require(
        actual_fields == expected_fields,
        f"{label} fields differ: expected {sorted(expected_fields)}, "
        f"got {sorted(actual_fields)}",
    )


def validate_exact_section(
    profile: dict[str, Any],
    section_name: str,
) -> dict[str, Any]:
    expected = require_object(EXPECTED_PROFILE[section_name], section_name)
    actual = require_object(profile.get(section_name), section_name)
    require_exact_fields(actual, set(expected), section_name)
    for field, expected_value in expected.items():
        require(
            actual[field] == expected_value,
            f"{section_name}.{field} changed from frozen profile",
        )
    return actual


def validate_profile(
    profile: dict[str, Any],
    *,
    working_max_lora_rank: int,
) -> None:
    require_exact_fields(profile, PROFILE_FIELDS, "profile")
    require(
        profile.get("schemaVersion") == PROFILE_SCHEMA_VERSION,
        "schemaVersion changed from frozen profile",
    )
    require(
        profile.get("profileId") == PROFILE_ID,
        "profileId changed from frozen profile",
    )
    require(
        profile.get("method") == "qlora",
        "method changed from frozen profile",
    )
    sections = {
        section_name: validate_exact_section(profile, section_name)
        for section_name in SECTION_NAMES
    }

    require(
        isinstance(working_max_lora_rank, int)
        and not isinstance(working_max_lora_rank, bool)
        and working_max_lora_rank > 0,
        "working_max_lora_rank must be a positive integer",
    )
    lora = sections["lora"]
    compatibility = sections["artifactCompatibility"]
    data_limits = sections["dataLimits"]
    rank = cast(int, lora["rank"])
    require(
        compatibility["requiredWorkingLoraRank"] == rank,
        "required Working LoRA rank does not match profile rank",
    )
    require(
        rank <= working_max_lora_rank,
        "profile LoRA rank exceeds configured Working maximum",
    )
    max_records = cast(int, data_limits["maxTotalRecords"])
    max_sequence_tokens = cast(int, data_limits["maxSequenceTokens"])
    require(
        max_records <= MAX_RECORDS,
        "profile record limit exceeds the T0-02 parser maximum",
    )
    require(
        data_limits["maxTokensPerJob"] == max_records * max_sequence_tokens,
        "maxTokensPerJob must equal maxTotalRecords * maxSequenceTokens",
    )


def validate_profile_bytes(
    payload: bytes,
    *,
    working_max_lora_rank: int,
) -> dict[str, Any]:
    profile = parse_profile_bytes(payload)
    validate_profile(profile, working_max_lora_rank=working_max_lora_rank)
    return profile


def build_artifact_training(profile: dict[str, Any]) -> dict[str, Any]:
    validate_profile(profile, working_max_lora_rank=LORA_RANK)
    quantization = require_object(profile["quantization"], "quantization")
    optimization = require_object(profile["optimization"], "optimization")
    data_limits = require_object(profile["dataLimits"], "dataLimits")
    return {
        "profile": profile["profileId"],
        "method": profile["method"],
        "lora": copy.deepcopy(profile["lora"]),
        "hyperparameters": {
            "profileSchemaVersion": profile["schemaVersion"],
            "loadIn4Bit": quantization["loadIn4Bit"],
            "quantType": quantization["quantType"],
            "useDoubleQuant": quantization["useDoubleQuant"],
            "computeDtype": quantization["computeDtype"],
            "seed": optimization["seed"],
            "epochs": optimization["epochs"],
            "learningRate": optimization["learningRate"],
            "weightDecay": optimization["weightDecay"],
            "warmupRatio": optimization["warmupRatio"],
            "scheduler": optimization["scheduler"],
            "optimizer": optimization["optimizer"],
            "perDeviceTrainBatchSize": optimization["perDeviceTrainBatchSize"],
            "gradientAccumulationSteps": optimization["gradientAccumulationSteps"],
            "gradientCheckpointing": optimization["gradientCheckpointing"],
            "maxGradNorm": optimization["maxGradNorm"],
            "assistantOnlyLoss": data_limits["assistantOnlyLoss"],
            "packing": data_limits["packing"],
            "maxSequenceTokens": data_limits["maxSequenceTokens"],
            "maxTotalRecords": data_limits["maxTotalRecords"],
            "maxTokensPerJob": data_limits["maxTokensPerJob"],
        },
    }


def validate_artifact_training(
    profile: dict[str, Any],
    artifact_training: dict[str, Any],
) -> None:
    expected = build_artifact_training(profile)
    require_exact_fields(artifact_training, set(expected), "artifact training")
    for field, expected_value in expected.items():
        require(
            artifact_training[field] == expected_value,
            f"artifact training.{field} does not match frozen profile",
        )


def build_fixture_documents() -> dict[str, bytes]:
    profile = build_profile()
    return {
        "profile/training-profile.json": render_json_document(profile),
        "profile/artifact-training.json": render_json_document(
            build_artifact_training(profile)
        ),
        "invalid/profile/floating-model-revision.json": render_json_document(
            {
                "baseProfile": PROFILE_ID,
                "mutation": {
                    "path": ["model", "revision"],
                    "value": "main",
                },
            }
        ),
        "invalid/profile/unsupported-method.json": render_json_document(
            {
                "baseProfile": PROFILE_ID,
                "mutation": {
                    "path": ["method"],
                    "value": "bf16-lora",
                },
            }
        ),
        "invalid/profile/unapproved-pair-generation.json": render_json_document(
            {
                "baseProfile": PROFILE_ID,
                "mutation": {
                    "path": ["pairGeneration"],
                    "value": {"method": "closed-source-synthesis"},
                },
            }
        ),
        "invalid/profile/oversized-sequence.json": render_json_document(
            {
                "baseProfile": PROFILE_ID,
                "mutation": {
                    "path": ["dataLimits", "maxSequenceTokens"],
                    "value": 4096,
                },
            }
        ),
    }


def validate_schema_document() -> None:
    schema = json.loads(PROFILE_SCHEMA.read_text(encoding="utf-8"))
    schema_object = require_object(schema, "training profile schema")
    require(
        schema_object.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
        "training profile schema must use JSON Schema 2020-12",
    )
    require(
        schema_object.get("type") == "object",
        "training profile schema root must be object",
    )
    require(
        schema_object.get("additionalProperties") is False,
        "training profile schema must reject unknown fields",
    )
    require(
        set(cast(list[str], schema_object.get("required"))) == PROFILE_FIELDS,
        "training profile schema required fields differ",
    )
    properties = require_object(schema_object.get("properties"), "schema properties")
    require(
        properties.get("schemaVersion", {}).get("const") == PROFILE_SCHEMA_VERSION,
        "training profile schema version changed",
    )
    require(
        properties.get("profileId", {}).get("const") == PROFILE_ID,
        "training profile ID changed",
    )
    require(
        properties.get("method", {}).get("const") == "qlora",
        "training profile method must be frozen to qlora",
    )
    require(
        "pairGeneration" not in properties,
        "pair-generation method cannot be added without explicit approval",
    )
    require(
        schema_object.get("x-maxUtf8Bytes") == MAX_PROFILE_BYTES,
        "training profile byte limit changed",
    )
    require(
        schema_object.get("x-privacyApprovalRequiredForPairGeneration") is True,
        "training profile must retain the pair-generation approval gate",
    )


def validate_w0_dependencies() -> None:
    model_manifest = json.loads(W0_MODEL_MANIFEST.read_text(encoding="utf-8"))
    model = require_object(model_manifest, "W0 model manifest")
    require(model.get("modelId") == MODEL_ID, "profile modelId differs from W0")
    require(model.get("modelRepo") == MODEL_REPO, "profile model repo differs from W0")
    require(
        model.get("modelRevision") == MODEL_REVISION,
        "profile model revision differs from W0",
    )
    require(
        model.get("tokenizerRepo") == MODEL_REPO,
        "profile tokenizer repo differs from W0",
    )
    require(
        model.get("tokenizerRevision") == MODEL_REVISION,
        "profile tokenizer revision differs from W0",
    )
    chat_template = require_object(model.get("chatTemplate"), "W0 chatTemplate")
    require(
        chat_template.get("sha256") == CHAT_TEMPLATE_SHA256,
        "profile chat-template hash differs from W0",
    )
    require(
        model.get("weightsFormat") == WEIGHTS_FORMAT,
        "profile weights format differs from W0",
    )

    artifact_schema = json.loads(W0_ARTIFACT_SCHEMA.read_text(encoding="utf-8"))
    artifact = require_object(artifact_schema, "W0 artifact schema")
    artifact_properties = require_object(
        artifact.get("properties"), "W0 artifact properties"
    )
    training = require_object(
        artifact_properties.get("training"), "W0 artifact training schema"
    )
    training_properties = require_object(
        training.get("properties"), "W0 artifact training properties"
    )
    method = require_object(training_properties.get("method"), "artifact method")
    require("qlora" in method.get("enum", []), "W0 artifact schema rejects qlora")
    require(
        set(training.get("required", []))
        == {"profile", "method", "lora", "hyperparameters"},
        "W0 artifact training fields changed",
    )


def validate_fixture_reproducibility() -> None:
    expected = build_fixture_documents()
    for relative_path, expected_bytes in expected.items():
        actual_path = EXAMPLES / relative_path
        require(actual_path.is_file(), f"missing fixture {relative_path}")
        require(
            actual_path.read_bytes() == expected_bytes,
            f"fixture bytes differ from generator: {relative_path}",
        )


def validate_negative_fixtures() -> None:
    expected_errors = {
        "floating-model-revision.json": "model.revision changed",
        "unsupported-method.json": "method changed",
        "unapproved-pair-generation.json": "profile fields differ",
        "oversized-sequence.json": "dataLimits.maxSequenceTokens changed",
    }
    for filename, expected_error in expected_errors.items():
        vector_value = json.loads(
            (EXAMPLES / "invalid" / "profile" / filename).read_text(encoding="utf-8")
        )
        vector = require_object(vector_value, filename)
        require_exact_fields(vector, {"baseProfile", "mutation"}, filename)
        require(
            vector["baseProfile"] == PROFILE_ID,
            f"{filename} names unknown base profile",
        )
        mutation = require_object(vector["mutation"], f"{filename} mutation")
        require_exact_fields(mutation, {"path", "value"}, f"{filename} mutation")
        path = mutation["path"]
        require(
            isinstance(path, list)
            and bool(path)
            and all(isinstance(segment, str) and segment for segment in path),
            f"{filename} mutation path must be a non-empty string array",
        )
        mutated = build_profile()
        parent: dict[str, Any] = mutated
        for segment in cast(list[str], path)[:-1]:
            parent = require_object(
                parent.get(segment),
                f"{filename} mutation path segment {segment}",
            )
        parent[cast(list[str], path)[-1]] = mutation["value"]
        payload = render_json_document(mutated)
        try:
            validate_profile_bytes(payload, working_max_lora_rank=LORA_RANK)
        except ContractError as error:
            require(
                expected_error in str(error),
                f"{filename} failed for unexpected reason: {error}",
            )
        else:
            raise ContractError(f"invalid fixture was accepted: {filename}")


def validate_all() -> None:
    validate_schema_document()
    validate_w0_dependencies()
    validate_fixture_reproducibility()
    profile = validate_profile_bytes(
        (EXAMPLES / "profile" / "training-profile.json").read_bytes(),
        working_max_lora_rank=LORA_RANK,
    )
    artifact_training = json.loads(
        (EXAMPLES / "profile" / "artifact-training.json").read_text(encoding="utf-8")
    )
    validate_artifact_training(
        profile,
        require_object(artifact_training, "artifact training"),
    )
    validate_negative_fixtures()


if __name__ == "__main__":
    validate_all()
    print("T0-04 training-profile contract validation passed")
