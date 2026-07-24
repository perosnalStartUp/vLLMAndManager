from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from jsonschema import Draft202012Validator, FormatChecker, ValidationError

from adapter_manager.api_models import LoadLoraRequest
from adapter_manager.errors import AdapterManagerError, ErrorCode

MODEL_ID = "qwen-7b"
MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION: Literal["a09a35458c702b33eeacc393d103063234e8bc28"] = (
    "a09a35458c702b33eeacc393d103063234e8bc28"
)
CHAT_TEMPLATE_SHA256: Literal[
    "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"
] = "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"
REQUIRED_ARTIFACT_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "eval_metrics.json",
)


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON value is forbidden: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key is forbidden: {key}")
        result[key] = value
    return result


def strict_json_object(data: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            data,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise AdapterManagerError(
            ErrorCode.ARTIFACT_CORRUPT,
            f"{label} is not strict UTF-8 JSON",
        ) from error
    if not isinstance(value, dict):
        raise AdapterManagerError(
            ErrorCode.ARTIFACT_CORRUPT,
            f"{label} must contain a JSON object",
        )
    return value


def runtime_lora_name(lora_id: str, artifact_sha256: str) -> str:
    return f"lora-{lora_id}-{artifact_sha256[:12]}"


@dataclass(frozen=True, slots=True)
class ValidatedPublication:
    ready: dict[str, Any]
    manifest: dict[str, Any]
    manifest_bytes: bytes
    artifact_sha256: str
    user_id: str
    job_id: str
    lora_id: str
    artifact_version: str
    runtime_lora_name: str
    files: dict[str, dict[str, Any]]
    total_file_bytes: int


class ContractValidator:
    def __init__(self, contract_root: Path) -> None:
        self.contract_root = contract_root
        self._format_checker = FormatChecker()
        self._model_validator = self._load_validator("model-manifest.schema.json")
        self._artifact_validator = self._load_validator("artifact-manifest.schema.json")
        self._ready_validator = self._load_validator("ready-marker.schema.json")

    @classmethod
    def from_repository(cls) -> ContractValidator:
        for candidate in Path(__file__).resolve().parents:
            contract_root = candidate / "contracts" / "w0"
            if contract_root.is_dir():
                return cls(contract_root)
        raise RuntimeError("cannot locate the repository W0 contract package")

    def validate_model_manifest(self, data: bytes) -> dict[str, Any]:
        model = strict_json_object(data, "model manifest")
        self._validate_schema(self._model_validator, model, "model manifest")
        expected = {
            "modelId": MODEL_ID,
            "modelRepo": MODEL_REPO,
            "modelRevision": MODEL_REVISION,
            "tokenizerRepo": MODEL_REPO,
            "tokenizerRevision": MODEL_REVISION,
            "weightsFormat": "safetensors",
        }
        for field, expected_value in expected.items():
            if model.get(field) != expected_value:
                raise AdapterManagerError(
                    ErrorCode.ARTIFACT_INCOMPATIBLE,
                    f"model manifest {field} does not match the frozen W0 model",
                )
        chat_template = model.get("chatTemplate")
        if (
            not isinstance(chat_template, dict)
            or chat_template.get("canonicalization") != "utf8-json-decoded-string"
            or chat_template.get("sha256") != CHAT_TEMPLATE_SHA256
        ):
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_INCOMPATIBLE,
                "model manifest chat template does not match the frozen W0 model",
            )
        return model

    def validate_publication(
        self,
        request: LoadLoraRequest,
        ready_bytes: bytes,
        manifest_bytes: bytes,
        model: dict[str, Any],
        *,
        max_lora_rank: int,
        max_artifact_bytes: int,
    ) -> ValidatedPublication:
        ready = strict_json_object(ready_bytes, "READY")
        manifest = strict_json_object(manifest_bytes, "artifact manifest")
        self._validate_schema(self._ready_validator, ready, "READY")
        self._validate_schema(self._artifact_validator, manifest, "artifact manifest")

        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
        if ready["artifactManifestSha256"] != manifest_sha:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_CORRUPT,
                "READY does not hash the exact artifact manifest bytes",
            )
        if ready["artifactManifestSha256"] != request.artifactSha256:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_CORRUPT,
                "requested artifactSha256 does not match READY",
            )
        if (
            ready["artifactVersion"] != request.artifactVersion
            or manifest["artifactVersion"] != request.artifactVersion
        ):
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_INCOMPATIBLE,
                "artifactVersion does not match the request",
            )
        if manifest["loraId"] != request.loraId:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_INCOMPATIBLE,
                "artifact loraId does not match the request",
            )
        if manifest["modelId"] != request.modelId:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_INCOMPATIBLE,
                "artifact modelId does not match the request",
            )

        expected_name = runtime_lora_name(request.loraId, manifest_sha)
        if request.lora_name != expected_name:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_INCOMPATIBLE,
                "lora_name is not derived from loraId and the full artifact identity",
            )

        if manifest["baseModel"] != {
            "repo": model["modelRepo"],
            "revision": model["modelRevision"],
        }:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_INCOMPATIBLE,
                "artifact base model does not match the Working deployment",
            )
        if manifest["tokenizer"] != {
            "repo": model["tokenizerRepo"],
            "revision": model["tokenizerRevision"],
            "chatTemplateSha256": model["chatTemplate"]["sha256"],
        }:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_INCOMPATIBLE,
                "artifact tokenizer does not match the Working deployment",
            )

        rank = manifest["training"]["lora"]["rank"]
        if rank > max_lora_rank:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_INCOMPATIBLE,
                "artifact LoRA rank exceeds the configured Working runtime maximum",
            )

        files = manifest["files"]
        if set(files) != set(REQUIRED_ARTIFACT_FILES):
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_CORRUPT,
                "artifact file allowlist differs from the frozen W0 contract",
            )
        total_file_bytes = sum(descriptor["sizeBytes"] for descriptor in files.values())
        if total_file_bytes > max_artifact_bytes:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_CORRUPT,
                "artifact exceeds the configured byte limit",
            )

        return ValidatedPublication(
            ready=ready,
            manifest=manifest,
            manifest_bytes=manifest_bytes,
            artifact_sha256=manifest_sha,
            user_id=manifest["userId"],
            job_id=manifest["jobId"],
            lora_id=manifest["loraId"],
            artifact_version=manifest["artifactVersion"],
            runtime_lora_name=expected_name,
            files=files,
            total_file_bytes=total_file_bytes,
        )

    def _load_validator(self, filename: str) -> Draft202012Validator:
        path = self.contract_root / filename
        try:
            schema = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"cannot load frozen W0 schema: {path}") from error
        Draft202012Validator.check_schema(schema)
        return Draft202012Validator(schema, format_checker=self._format_checker)

    @staticmethod
    def _validate_schema(
        validator: Draft202012Validator,
        value: dict[str, Any],
        label: str,
    ) -> None:
        try:
            validator.validate(value)
        except ValidationError as error:
            path = ".".join(str(item) for item in error.absolute_path)
            location = f" at {path}" if path else ""
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_CORRUPT,
                f"{label} violates the frozen W0 schema{location}",
            ) from error
