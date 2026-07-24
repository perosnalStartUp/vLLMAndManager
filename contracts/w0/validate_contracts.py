#!/usr/bin/env python3
"""Validate the frozen W0 contract package without third-party dependencies."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import UUID


ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples"
MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
CHAT_TEMPLATE_SHA256 = "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"
MODEL_ID = "qwen-7b"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
AMI_PATTERN = re.compile(r"^ami-[0-9a-f]{17}$")
ARTIFACT_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
REQUIRED_ARTIFACT_FILES = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "eval_metrics.json",
}
REQUIRED_API_PATHS = {
    "/v1/load_lora_adapter",
    "/v1/unload_lora_adapter",
    "/v1/chat/completions",
    "/health/live",
    "/health/ready",
    "/metrics",
}
REQUIRED_ERROR_CODES = {
    "ADAPTER_SOURCE_FORBIDDEN",
    "ADAPTER_NOT_READY",
    "ADAPTER_NOT_LOADED",
    "ADAPTER_IN_USE",
    "ARTIFACT_INCOMPATIBLE",
    "ARTIFACT_CORRUPT",
    "ADAPTER_LOAD_FAILED",
    "SATURATED",
    "VLLM_UNAVAILABLE",
}


class ContractError(ValueError):
    """Raised when a W0 contract invariant is violated."""


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"{path} must contain a JSON object")
    return value


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def require_exact_keys(value: dict[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    require(actual == expected, f"{label} keys differ: expected {sorted(expected)}, got {sorted(actual)}")


def require_sha256(value: Any, label: str) -> None:
    require(
        isinstance(value, str) and SHA256_PATTERN.fullmatch(value) is not None,
        f"{label} must be lowercase SHA-256",
    )


def require_uuid(value: Any, label: str) -> None:
    require(isinstance(value, str), f"{label} must be a UUID string")
    try:
        parsed = UUID(value)
    except (ValueError, AttributeError) as error:
        raise ContractError(f"{label} must be a UUID") from error
    require(str(parsed) == value, f"{label} must use canonical lowercase UUID form")
    require(parsed.version in {1, 2, 3, 4, 5}, f"{label} must carry an RFC 4122 version")


def require_timestamp(value: Any, label: str) -> None:
    require(isinstance(value, str), f"{label} must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ContractError(f"{label} must be an ISO-8601 timestamp") from error
    require(parsed.tzinfo is not None, f"{label} must include a timezone")


def require_s3_uri(value: Any, label: str, trailing_slash: bool = False) -> None:
    require(isinstance(value, str), f"{label} must be a string")
    parsed = urlparse(value)
    require(parsed.scheme == "s3", f"{label} must use s3://")
    require(bool(parsed.netloc) and bool(parsed.path.lstrip("/")), f"{label} must include bucket and key")
    require(not parsed.params and not parsed.query and not parsed.fragment, f"{label} cannot include URI parameters")
    if trailing_slash:
        require(value.endswith("/"), f"{label} must end with /")


def validate_schema_documents() -> None:
    for name in (
        "model-manifest.schema.json",
        "artifact-manifest.schema.json",
        "ready-marker.schema.json",
    ):
        schema = load_json(ROOT / name)
        require(
            schema.get("$schema") == "https://json-schema.org/draft/2020-12/schema",
            f"{name} must use JSON Schema 2020-12",
        )
        require(isinstance(schema.get("$id"), str), f"{name} must have an absolute $id")
        require(schema.get("type") == "object", f"{name} root type must be object")
        require(schema.get("additionalProperties") is False, f"{name} must reject unknown root fields")


def validate_model_manifest(model: dict[str, Any]) -> None:
    require_exact_keys(
        model,
        {
            "schemaVersion",
            "modelId",
            "modelRepo",
            "modelRevision",
            "tokenizerRepo",
            "tokenizerRevision",
            "chatTemplate",
            "weightsFormat",
            "license",
            "selectedAt",
        },
        "model manifest",
    )
    require(model["schemaVersion"] == "model-manifest-v1", "unexpected model schemaVersion")
    require(model["modelId"] == MODEL_ID, "unexpected modelId")
    require(model["modelRepo"] == MODEL_REPO, "unexpected model repository")
    require(model["modelRevision"] == MODEL_REVISION, "model revision is not the frozen commit")
    require(model["tokenizerRepo"] == MODEL_REPO, "tokenizer repository must match the model repository")
    require(model["tokenizerRevision"] == MODEL_REVISION, "tokenizer revision must match the frozen model commit")
    require(
        COMMIT_PATTERN.fullmatch(model["modelRevision"]) is not None,
        "model revision must be a 40-character commit",
    )
    template = model["chatTemplate"]
    require(isinstance(template, dict), "chatTemplate must be an object")
    require_exact_keys(template, {"sourceFile", "jsonPointer", "canonicalization", "sha256"}, "chatTemplate")
    require(template["sourceFile"] == "tokenizer_config.json", "chat template source file changed")
    require(template["jsonPointer"] == "/chat_template", "chat template JSON pointer changed")
    require(template["canonicalization"] == "utf8-json-decoded-string", "chat template canonicalization changed")
    require(template["sha256"] == CHAT_TEMPLATE_SHA256, "chat template hash changed")
    require(model["weightsFormat"] == "safetensors", "weights format must be safetensors")
    require(model["license"] == "apache-2.0", "model license changed")
    require_timestamp(model["selectedAt"], "model selectedAt")


def validate_artifact_manifest(artifact: dict[str, Any], model: dict[str, Any]) -> None:
    require_exact_keys(
        artifact,
        {
            "schemaVersion",
            "artifactVersion",
            "jobId",
            "userId",
            "loraId",
            "modelId",
            "baseModel",
            "tokenizer",
            "dataset",
            "provenance",
            "dependencies",
            "training",
            "evaluation",
            "files",
            "createdAt",
        },
        "artifact manifest",
    )
    require(artifact["schemaVersion"] == "adapter-manifest-v1", "unexpected artifact schemaVersion")
    require(
        isinstance(artifact["artifactVersion"], str)
        and ARTIFACT_VERSION_PATTERN.fullmatch(artifact["artifactVersion"]) is not None,
        "invalid artifactVersion",
    )
    for field in ("jobId", "userId", "loraId"):
        require_uuid(artifact[field], field)
    require(artifact["modelId"] == model["modelId"], "artifact modelId does not match model manifest")
    require(
        artifact["baseModel"] == {
            "repo": model["modelRepo"],
            "revision": model["modelRevision"],
        },
        "artifact base model does not match model manifest",
    )
    require(
        artifact["tokenizer"] == {
            "repo": model["tokenizerRepo"],
            "revision": model["tokenizerRevision"],
            "chatTemplateSha256": model["chatTemplate"]["sha256"],
        },
        "artifact tokenizer does not match model manifest",
    )
    dataset = artifact["dataset"]
    require_exact_keys(dataset, {"uri", "sha256"}, "dataset")
    require_s3_uri(dataset["uri"], "dataset uri")
    require_sha256(dataset["sha256"], "dataset sha256")

    provenance = artifact["provenance"]
    require_exact_keys(provenance, {"trainingCodeCommit", "containerImageDigest", "amiId"}, "provenance")
    require(COMMIT_PATTERN.fullmatch(provenance["trainingCodeCommit"]) is not None, "invalid training code commit")
    require(
        isinstance(provenance["containerImageDigest"], str)
        and provenance["containerImageDigest"].startswith("sha256:")
        and SHA256_PATTERN.fullmatch(provenance["containerImageDigest"][7:]) is not None,
        "invalid container image digest",
    )
    require(AMI_PATTERN.fullmatch(provenance["amiId"]) is not None, "invalid AMI ID")

    dependencies = artifact["dependencies"]
    require(isinstance(dependencies, dict), "dependencies must be an object")
    require({"torch", "transformers", "trl", "peft"} <= set(dependencies), "required dependency versions are missing")
    require(
        all(isinstance(value, str) and value for value in dependencies.values()),
        "dependency versions must be non-empty",
    )

    training = artifact["training"]
    require_exact_keys(training, {"profile", "method", "lora", "hyperparameters"}, "training")
    require(isinstance(training["profile"], str) and training["profile"], "training profile is required")
    require(training["method"] in {"qlora", "bf16-lora"}, "unsupported training method")
    lora = training["lora"]
    require_exact_keys(lora, {"rank", "alpha", "dropout", "targetModules"}, "LoRA settings")
    require(
        isinstance(lora["rank"], int)
        and not isinstance(lora["rank"], bool)
        and lora["rank"] > 0,
        "LoRA rank must be positive",
    )
    require(isinstance(lora["alpha"], (int, float)) and lora["alpha"] > 0, "LoRA alpha must be positive")
    require(isinstance(lora["dropout"], (int, float)) and 0 <= lora["dropout"] <= 1, "LoRA dropout must be in [0, 1]")
    require(
        isinstance(lora["targetModules"], list)
        and lora["targetModules"]
        and len(lora["targetModules"]) == len(set(lora["targetModules"]))
        and all(isinstance(item, str) and item for item in lora["targetModules"]),
        "LoRA target modules must be unique non-empty strings",
    )
    require(
        isinstance(training["hyperparameters"], dict) and training["hyperparameters"],
        "training hyperparameters are required",
    )

    evaluation = artifact["evaluation"]
    require_exact_keys(evaluation, {"status", "metricsFile", "summary"}, "evaluation")
    require(evaluation["status"] == "passed", "only passed artifacts can be published")
    require(evaluation["metricsFile"] == "eval_metrics.json", "evaluation metrics filename changed")
    require(isinstance(evaluation["summary"], dict), "evaluation summary must be an object")

    files = artifact["files"]
    require(isinstance(files, dict) and set(files) == REQUIRED_ARTIFACT_FILES, "artifact file allowlist changed")
    for filename, descriptor in files.items():
        require_exact_keys(descriptor, {"sizeBytes", "sha256"}, f"file descriptor {filename}")
        require(
            isinstance(descriptor["sizeBytes"], int)
            and not isinstance(descriptor["sizeBytes"], bool)
            and descriptor["sizeBytes"] > 0,
            f"{filename} size must be positive",
        )
        require_sha256(descriptor["sha256"], f"{filename} sha256")
    require_timestamp(artifact["createdAt"], "artifact createdAt")


def validate_ready_marker(
    ready: dict[str, Any],
    artifact: dict[str, Any],
    artifact_bytes: bytes,
) -> None:
    require_exact_keys(
        ready,
        {
            "schemaVersion",
            "artifactVersion",
            "artifactManifestFile",
            "artifactManifestSha256",
            "createdAt",
        },
        "READY marker",
    )
    require(ready["schemaVersion"] == "adapter-ready-v1", "unexpected READY schemaVersion")
    require(ready["artifactVersion"] == artifact["artifactVersion"], "READY artifactVersion mismatch")
    require(ready["artifactManifestFile"] == "artifact_manifest.json", "READY manifest filename changed")
    require_sha256(ready["artifactManifestSha256"], "READY artifact manifest sha256")
    actual = hashlib.sha256(artifact_bytes).hexdigest()
    require(ready["artifactManifestSha256"] == actual, "READY does not hash the exact artifact manifest bytes")
    require_timestamp(ready["createdAt"], "READY createdAt")


def runtime_lora_name(lora_id: str, artifact_sha256: str) -> str:
    require_uuid(lora_id, "runtime loraId")
    require_sha256(artifact_sha256, "runtime artifact sha256")
    return f"lora-{lora_id}-{artifact_sha256[:12]}"


def validate_load_request(
    request: dict[str, Any],
    artifact: dict[str, Any],
    ready: dict[str, Any],
    allowed_s3_prefix: str,
) -> None:
    require_exact_keys(
        request,
        {
            "lora_name",
            "lora_path",
            "loraId",
            "artifactVersion",
            "artifactSha256",
            "modelId",
        },
        "load request",
    )
    require_s3_uri(request["lora_path"], "lora_path", trailing_slash=True)
    require_s3_uri(allowed_s3_prefix, "allowed S3 prefix", trailing_slash=True)
    expected_path = (
        f"{allowed_s3_prefix}{artifact['userId']}/{artifact['jobId']}/"
        f"{artifact['artifactVersion']}/"
    )
    require(request["lora_path"] == expected_path, "lora_path is outside the canonical configured prefix")
    require(request["loraId"] == artifact["loraId"], "load loraId does not match artifact")
    require(request["artifactVersion"] == artifact["artifactVersion"], "load artifactVersion mismatch")
    require(request["artifactSha256"] == ready["artifactManifestSha256"], "load artifactSha256 mismatch")
    require(request["modelId"] == artifact["modelId"], "load modelId mismatch")
    expected_name = runtime_lora_name(artifact["loraId"], ready["artifactManifestSha256"])
    require(request["lora_name"] == expected_name, "lora_name is not the required machine identifier")


def validate_chat_request(request: dict[str, Any], load_request: dict[str, Any]) -> None:
    require(request.get("model") == load_request["lora_name"], "chat model must be the loaded machine adapter name")
    messages = request.get("messages")
    require(isinstance(messages, list) and messages, "chat messages must be a non-empty array")
    for message in messages:
        require(isinstance(message, dict), "each chat message must be an object")
        require(message.get("role") in {"system", "user", "assistant", "tool"}, "invalid chat role")
        require(isinstance(message.get("content"), str), "W0 chat content must be a string")


def validate_openapi(openapi: dict[str, Any]) -> None:
    require(openapi.get("openapi") == "3.1.0", "Working API must use OpenAPI 3.1.0")
    paths = openapi.get("paths")
    require(isinstance(paths, dict) and set(paths) == REQUIRED_API_PATHS, "Working API path set changed")
    components = openapi.get("components")
    require(isinstance(components, dict), "OpenAPI components are required")
    security = components.get("securitySchemes", {})
    require(security.get("bearerAuth", {}).get("scheme") == "bearer", "bearer auth scheme is missing")
    schemas = components.get("schemas", {})
    error_codes = set(schemas.get("ErrorCode", {}).get("enum", []))
    require(REQUIRED_ERROR_CODES <= error_codes, "required explicit error codes are missing")
    chat_description = paths["/v1/chat/completions"]["post"].get("description", "")
    require("never use the base model" in chat_description, "chat contract must prohibit base-model fallback")


def validate_all() -> None:
    validate_schema_documents()
    model = load_json(EXAMPLES / "model-manifest.json")
    artifact_path = EXAMPLES / "artifact-manifest.json"
    artifact_bytes = artifact_path.read_bytes()
    artifact = json.loads(artifact_bytes)
    ready = load_json(EXAMPLES / "READY")
    load_request = load_json(EXAMPLES / "load-lora-request.json")
    chat_request = load_json(EXAMPLES / "chat-completion-request.json")
    openapi = load_json(ROOT / "working-api.openapi.json")

    validate_model_manifest(model)
    validate_artifact_manifest(artifact, model)
    validate_ready_marker(ready, artifact, artifact_bytes)
    validate_load_request(load_request, artifact, ready, "s3://contract-fixture/adapters/")
    validate_chat_request(chat_request, load_request)
    validate_openapi(openapi)


def main() -> None:
    validate_all()
    print("W0 contract validation passed")


if __name__ == "__main__":
    main()
