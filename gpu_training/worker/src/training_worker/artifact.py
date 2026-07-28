"""W0-compatible immutable adapter publication with READY written last."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

from training_worker.contracts import JobMessage
from training_worker.ports import ObjectStorePort, TrainerOutput
from training_worker.state import ArtifactIdentity

MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
CHAT_TEMPLATE_SHA256 = "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"
ARTIFACT_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
DIGEST_PATTERN = re.compile(r"^sha256:[0-9a-f]{64}$")
AMI_PATTERN = re.compile(r"^ami-[0-9a-f]{17}$")
REQUIRED_FILES = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "eval_metrics.json",
}


class ArtifactPublicationError(RuntimeError):
    """Raised before a success callback can reference an artifact."""


@dataclass(frozen=True, slots=True)
class ArtifactProvenance:
    training_code_commit: str
    container_image_digest: str
    ami_id: str

    def __post_init__(self) -> None:
        if (
            COMMIT_PATTERN.fullmatch(self.training_code_commit) is None
            or DIGEST_PATTERN.fullmatch(self.container_image_digest) is None
            or AMI_PATTERN.fullmatch(self.ami_id) is None
        ):
            raise ArtifactPublicationError("artifact provenance identity is invalid")


@dataclass(frozen=True, slots=True)
class ArtifactBuild:
    artifact_version: str
    dataset_sha256: str
    provenance: ArtifactProvenance
    dependencies: Mapping[str, str]
    training: Mapping[str, object]
    created_at: datetime

    def __post_init__(self) -> None:
        if ARTIFACT_VERSION_PATTERN.fullmatch(self.artifact_version) is None:
            raise ArtifactPublicationError("artifactVersion is invalid")
        if re.fullmatch(r"[0-9a-f]{64}", self.dataset_sha256) is None:
            raise ArtifactPublicationError("dataset SHA-256 is invalid")
        if self.created_at.tzinfo is None:
            raise ArtifactPublicationError("artifact timestamp must include a timezone")
        if not {"torch", "transformers", "trl", "peft"} <= set(self.dependencies) or any(
            not isinstance(value, str) or not value for value in self.dependencies.values()
        ):
            raise ArtifactPublicationError("artifact dependency versions are incomplete")


def _json_document(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _parse_json_object(payload: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ArtifactPublicationError(f"{label} must be valid UTF-8 JSON") from None
    if not isinstance(value, dict):
        raise ArtifactPublicationError(f"{label} must be a JSON object")
    return cast(dict[str, Any], value)


def _validate_adapter_config(payload: bytes) -> None:
    config = _parse_json_object(payload, "adapter_config.json")
    if (
        config.get("base_model_name_or_path") != MODEL_REPO
        or config.get("r") != 8
        or config.get("lora_alpha") != 16
        or config.get("lora_dropout") != 0.05
        or config.get("inference_mode") is not True
        or config.get("peft_type") != "LORA"
    ):
        raise ArtifactPublicationError("adapter_config.json does not match the frozen profile")
    target_modules = config.get("target_modules")
    if not isinstance(target_modules, list) or sorted(target_modules) != [
        "down_proj",
        "gate_proj",
        "k_proj",
        "o_proj",
        "q_proj",
        "up_proj",
        "v_proj",
    ]:
        raise ArtifactPublicationError("adapter target modules do not match the frozen profile")


def _validate_safetensors(payload: bytes) -> None:
    if len(payload) < 13:
        raise ArtifactPublicationError("adapter safetensors payload is truncated")
    header_size = int.from_bytes(payload[:8], "little")
    if header_size <= 2 or header_size > len(payload) - 8:
        raise ArtifactPublicationError("adapter safetensors header size is invalid")
    try:
        value = json.loads(payload[8 : 8 + header_size].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ArtifactPublicationError("adapter safetensors header is invalid") from None
    if not isinstance(value, dict):
        raise ArtifactPublicationError("adapter safetensors header must be an object")
    tensors = {
        name: descriptor
        for name, descriptor in cast(dict[str, object], value).items()
        if name != "__metadata__"
    }
    if not tensors:
        raise ArtifactPublicationError("adapter safetensors must contain at least one tensor")
    data_size = len(payload) - 8 - header_size
    for descriptor in tensors.values():
        if not isinstance(descriptor, dict):
            raise ArtifactPublicationError("adapter safetensors tensor descriptor is invalid")
        offsets = cast(dict[str, object], descriptor).get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(item, int) and not isinstance(item, bool) for item in offsets)
        ):
            raise ArtifactPublicationError("adapter safetensors data offsets are invalid")
        start, end = cast(list[int], offsets)
        if not 0 <= start < end <= data_size:
            raise ArtifactPublicationError("adapter safetensors data offsets are out of range")


def _validate_metrics(payload: bytes) -> dict[str, Any]:
    metrics = _parse_json_object(payload, "eval_metrics.json")
    if not metrics:
        raise ArtifactPublicationError("eval_metrics.json must not be empty")
    for value in metrics.values():
        if isinstance(value, float) and not math.isfinite(value):
            raise ArtifactPublicationError("evaluation metrics must be finite")
    return metrics


def _validate_training(value: Mapping[str, object]) -> dict[str, object]:
    training = dict(value)
    if set(training) != {"profile", "method", "lora", "hyperparameters"}:
        raise ArtifactPublicationError("artifact training projection fields differ")
    if training["profile"] != "qwen-7b-qlora-v1" or training["method"] != "qlora":
        raise ArtifactPublicationError("artifact training profile is incompatible")
    return training


def _validate_output(output: TrainerOutput) -> dict[str, bytes]:
    files = dict(output.adapter_files)
    if set(files) != REQUIRED_FILES:
        raise ArtifactPublicationError("trainer output file allowlist differs")
    if any(not isinstance(payload, bytes) or not payload for payload in files.values()):
        raise ArtifactPublicationError("trainer output files must contain exact non-empty bytes")
    _validate_adapter_config(files["adapter_config.json"])
    _validate_safetensors(files["adapter_model.safetensors"])
    metrics = _validate_metrics(files["eval_metrics.json"])
    if dict(output.evaluation_summary) != metrics:
        raise ArtifactPublicationError("evaluation summary does not match eval_metrics.json")
    return files


class ArtifactPublisher:
    def __init__(self, store: ObjectStorePort) -> None:
        self._store = store

    def publish(
        self,
        *,
        job: JobMessage,
        output: TrainerOutput,
        build: ArtifactBuild,
        commit_guard: Callable[[], None] | None = None,
    ) -> ArtifactIdentity:
        files = _validate_output(output)
        training = _validate_training(build.training)
        prefix = f"{job.adapter_output_prefix}{build.artifact_version}/"
        manifest_uri = f"{prefix}artifact_manifest.json"
        ready_uri = f"{prefix}READY"
        if self._store.exists(ready_uri):
            return self._load_existing(
                job=job,
                build=build,
                prefix=prefix,
            )
        if any(
            self._store.exists(f"{prefix}{filename}")
            for filename in REQUIRED_FILES | {"artifact_manifest.json"}
        ):
            raise ArtifactPublicationError(
                "artifact prefix is incomplete and cannot be overwritten"
            )

        file_descriptors = {
            filename: {
                "sizeBytes": len(payload),
                "sha256": _sha256(payload),
            }
            for filename, payload in sorted(files.items())
        }
        manifest = {
            "schemaVersion": "adapter-manifest-v1",
            "artifactVersion": build.artifact_version,
            "jobId": job.job_id,
            "userId": job.user_id,
            "loraId": job.lora_id,
            "modelId": job.model_id,
            "baseModel": {"repo": MODEL_REPO, "revision": MODEL_REVISION},
            "tokenizer": {
                "repo": MODEL_REPO,
                "revision": MODEL_REVISION,
                "chatTemplateSha256": CHAT_TEMPLATE_SHA256,
            },
            "dataset": {
                "uri": job.dataset_s3_uri,
                "sha256": build.dataset_sha256,
            },
            "provenance": {
                "trainingCodeCommit": build.provenance.training_code_commit,
                "containerImageDigest": build.provenance.container_image_digest,
                "amiId": build.provenance.ami_id,
            },
            "dependencies": dict(sorted(build.dependencies.items())),
            "training": training,
            "evaluation": {
                "status": "passed",
                "metricsFile": "eval_metrics.json",
                "summary": dict(output.evaluation_summary),
            },
            "files": file_descriptors,
            "createdAt": build.created_at.isoformat(),
        }
        manifest_bytes = _json_document(manifest)
        manifest_sha256 = _sha256(manifest_bytes)
        ready_bytes = _json_document(
            {
                "schemaVersion": "adapter-ready-v1",
                "artifactVersion": build.artifact_version,
                "artifactManifestFile": "artifact_manifest.json",
                "artifactManifestSha256": manifest_sha256,
                "createdAt": build.created_at.isoformat(),
            }
        )
        for filename in sorted(files):
            self._store.write_new_bytes(f"{prefix}{filename}", files[filename])
        self._store.write_new_bytes(manifest_uri, manifest_bytes)
        if commit_guard is not None:
            commit_guard()
        self._store.write_new_bytes(ready_uri, ready_bytes)
        identity = ArtifactIdentity(
            uri=prefix,
            version=build.artifact_version,
            sha256=manifest_sha256,
        )
        self._verify(identity=identity, files=files)
        return identity

    def _load_existing(
        self,
        *,
        job: JobMessage,
        build: ArtifactBuild,
        prefix: str,
    ) -> ArtifactIdentity:
        ready = _parse_json_object(
            self._store.read_bytes(f"{prefix}READY", max_bytes=65_536),
            "READY",
        )
        manifest_bytes = self._store.read_bytes(
            f"{prefix}artifact_manifest.json",
            max_bytes=1_048_576,
        )
        manifest = _parse_json_object(manifest_bytes, "artifact_manifest.json")
        manifest_sha256 = _sha256(manifest_bytes)
        if (
            set(ready)
            != {
                "schemaVersion",
                "artifactVersion",
                "artifactManifestFile",
                "artifactManifestSha256",
                "createdAt",
            }
            or ready["schemaVersion"] != "adapter-ready-v1"
            or ready["artifactVersion"] != build.artifact_version
            or ready["artifactManifestFile"] != "artifact_manifest.json"
            or ready["artifactManifestSha256"] != manifest_sha256
            or manifest.get("jobId") != job.job_id
            or manifest.get("userId") != job.user_id
            or manifest.get("loraId") != job.lora_id
            or manifest.get("artifactVersion") != build.artifact_version
        ):
            raise ArtifactPublicationError("existing artifact identity conflicts with the job")
        identity = ArtifactIdentity(
            uri=prefix,
            version=build.artifact_version,
            sha256=manifest_sha256,
        )
        files = {
            filename: self._store.read_bytes(f"{prefix}{filename}", max_bytes=2**31)
            for filename in REQUIRED_FILES
        }
        _validate_output(
            TrainerOutput(
                adapter_files=files,
                evaluation_summary=cast(
                    dict[str, str | int | float | bool | None],
                    cast(dict[str, Any], manifest["evaluation"])["summary"],
                ),
            )
        )
        self._verify(identity=identity, files=files)
        return identity

    def _verify(self, *, identity: ArtifactIdentity, files: Mapping[str, bytes]) -> None:
        manifest_bytes = self._store.read_bytes(
            f"{identity.uri}artifact_manifest.json",
            max_bytes=1_048_576,
        )
        if _sha256(manifest_bytes) != identity.sha256:
            raise ArtifactPublicationError("published manifest checksum mismatch")
        manifest = _parse_json_object(manifest_bytes, "artifact_manifest.json")
        descriptors = manifest.get("files")
        if not isinstance(descriptors, dict) or set(descriptors) != REQUIRED_FILES:
            raise ArtifactPublicationError("published artifact file allowlist differs")
        for filename, payload in files.items():
            stored = self._store.read_bytes(f"{identity.uri}{filename}", max_bytes=2**31)
            descriptor = cast(dict[str, Any], descriptors[filename])
            if (
                stored != payload
                or descriptor.get("sizeBytes") != len(stored)
                or descriptor.get("sha256") != _sha256(stored)
            ):
                raise ArtifactPublicationError("published artifact file checksum mismatch")
        ready = _parse_json_object(
            self._store.read_bytes(f"{identity.uri}READY", max_bytes=65_536),
            "READY",
        )
        if ready.get("artifactManifestSha256") != identity.sha256:
            raise ArtifactPublicationError("READY does not hash exact manifest bytes")
