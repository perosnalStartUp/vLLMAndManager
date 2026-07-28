from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import struct
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from adapter_manager.api_models import LoadLoraRequest
from adapter_manager.config import Settings
from adapter_manager.contracts import runtime_lora_name
from adapter_manager.events import EventField
from adapter_manager.source import DownloadResult, SourceNotFound, SourceTooLarge
from adapter_manager.telemetry import GpuMemorySnapshot
from adapter_manager.vllm import RuntimeReply, RuntimeStream


def _find_repository_root() -> Path:
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "contracts" / "w0").is_dir():
            return candidate
    raise RuntimeError("cannot locate the repository W0 contract package")


REPOSITORY_ROOT = _find_repository_root()
W0_EXAMPLES = REPOSITORY_ROOT / "contracts" / "w0" / "examples"


@dataclass(frozen=True, slots=True)
class PublishedFixture:
    prefix: str
    request: LoadLoraRequest
    objects: dict[str, bytes]
    manifest: dict[str, Any]
    ready: dict[str, Any]


class FakeArtifactSource:
    def __init__(self, objects: dict[str, bytes], *, delay_seconds: float = 0) -> None:
        self.objects = dict(objects)
        self.delay_seconds = delay_seconds
        self.read_counts: dict[str, int] = {}
        self.download_counts: dict[str, int] = {}

    async def read_bytes(self, uri: str, *, max_bytes: int) -> bytes:
        self.read_counts[uri] = self.read_counts.get(uri, 0) + 1
        if self.delay_seconds:
            await asyncio.sleep(self.delay_seconds)
        try:
            value = self.objects[uri]
        except KeyError as error:
            raise SourceNotFound(uri) from error
        if len(value) > max_bytes:
            raise SourceTooLarge(uri)
        return value

    async def download(self, uri: str, destination: Path, *, max_bytes: int) -> DownloadResult:
        self.download_counts[uri] = self.download_counts.get(uri, 0) + 1
        if self.delay_seconds:
            await asyncio.sleep(self.delay_seconds)
        try:
            value = self.objects[uri]
        except KeyError as error:
            raise SourceNotFound(uri) from error
        if len(value) > max_bytes:
            raise SourceTooLarge(uri)
        destination.write_bytes(value)
        destination.chmod(0o600)
        return DownloadResult(
            size_bytes=len(value),
            sha256=hashlib.sha256(value).hexdigest(),
        )


class FakeRuntimeStream:
    def __init__(self, chunks: list[bytes], *, content_type: str = "text/event-stream") -> None:
        self._chunks = chunks
        self._content_type = content_type
        self.closed = False

    @property
    def content_type(self) -> str:
        return self._content_type

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            await asyncio.sleep(0)
            yield chunk

    async def close(self) -> None:
        self.closed = True


class FakeVllm:
    def __init__(self) -> None:
        self.models = {"qwen-7b"}
        self.load_calls: list[tuple[str, str]] = []
        self.unload_calls: list[str] = []
        self.chat_calls: list[dict[str, Any]] = []
        self.closed = False
        self.response_model_override: str | None = None
        self.load_delay_seconds = 0.0

    async def list_models(self) -> set[str]:
        return set(self.models)

    async def load_adapter(self, runtime_name: str, local_path: str) -> None:
        if self.load_delay_seconds:
            await asyncio.sleep(self.load_delay_seconds)
        self.load_calls.append((runtime_name, local_path))
        self.models.add(runtime_name)

    async def unload_adapter(self, runtime_name: str) -> bool:
        self.unload_calls.append(runtime_name)
        existed = runtime_name in self.models
        self.models.discard(runtime_name)
        return existed

    async def chat(self, payload: dict[str, Any]) -> RuntimeReply:
        self.chat_calls.append(copy.deepcopy(payload))
        model = self.response_model_override or payload["model"]
        body = {
            "id": "fixture-response",
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"completion_tokens": 2, "prompt_tokens": 3, "total_tokens": 5},
        }
        return RuntimeReply(
            status_code=200,
            content=json.dumps(body).encode(),
            content_type="application/json",
        )

    async def stream_chat(self, payload: dict[str, Any]) -> RuntimeStream:
        self.chat_calls.append(copy.deepcopy(payload))
        model = payload["model"]
        return FakeRuntimeStream(
            [
                (
                    "data: "
                    + json.dumps(
                        {
                            "model": model,
                            "choices": [{"delta": {"content": "ok"}}],
                        }
                    )
                    + "\n\n"
                ).encode(),
                (
                    "data: "
                    + json.dumps(
                        {
                            "model": model,
                            "choices": [],
                            "usage": {
                                "completion_tokens": 2,
                                "prompt_tokens": 3,
                                "total_tokens": 5,
                            },
                        }
                    )
                    + "\n\n"
                ).encode(),
                b"data: [DONE]\n\n",
            ]
        )

    async def close(self) -> None:
        self.closed = True

    def restart(self) -> None:
        self.models = {"qwen-7b"}


class FakeEventLogger:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []
        self.fail = False

    def emit(
        self,
        *,
        event: str,
        level: str,
        fields: Mapping[str, EventField] | None = None,
    ) -> None:
        if self.fail:
            raise RuntimeError("synthetic event logger failure")
        self.events.append(
            {
                "event": event,
                "level": level,
                "fields": dict(fields or {}),
            }
        )


class FakeGpuTelemetry:
    def __init__(self, snapshot: GpuMemorySnapshot | None = None) -> None:
        self.snapshot = snapshot or GpuMemorySnapshot(
            gpu_count=1,
            used_bytes=10 * 1_048_576,
            total_bytes=24 * 1_048_576,
        )
        self.calls = 0

    async def sample(self) -> GpuMemorySnapshot | None:
        self.calls += 1
        return self.snapshot


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        aws_region="us-east-1",
        adapter_s3_bucket="contract-fixture",
        adapter_s3_prefix="adapters/",
        model_manifest_s3_uri="s3://contract-fixture/models/model-manifest.json",
        vllm_internal_base_url="http://vllm.internal:8000",
        auth_mode="private-http-no-secret",
        working_api_key_secret_id=None,
        w0_contract_root=REPOSITORY_ROOT / "contracts" / "w0",
        cache_root=tmp_path / "cache",
        max_lora_rank=16,
        max_manifest_bytes=1024 * 1024,
        max_artifact_bytes=2 * 1024 * 1024,
        max_cache_bytes=4 * 1024 * 1024,
        max_output_tokens=1024,
        request_concurrency=8,
        request_queue_limit=8,
        load_concurrency=2,
        download_timeout_seconds=5,
        vllm_timeout_seconds=5,
        disk_fatal_free_bytes=1,
    )


@pytest.fixture
def model_manifest_bytes() -> bytes:
    return (W0_EXAMPLES / "model-manifest.json").read_bytes()


@pytest.fixture
def published_fixture() -> PublishedFixture:
    return build_published_fixture()


def build_published_fixture(
    *,
    user_id: str = "00000000-0000-4000-8000-000000000002",
    job_id: str = "00000000-0000-4000-8000-000000000001",
    lora_id: str = "00000000-0000-4000-8000-000000000003",
    artifact_version: str = "v1",
    rank: int = 8,
    eval_padding_bytes: int = 0,
) -> PublishedFixture:
    manifest = json.loads((W0_EXAMPLES / "artifact-manifest.json").read_bytes())
    manifest["userId"] = user_id
    manifest["jobId"] = job_id
    manifest["loraId"] = lora_id
    manifest["artifactVersion"] = artifact_version
    manifest["training"]["lora"]["rank"] = rank

    adapter_config = json.dumps(
        {
            "base_model_name_or_path": manifest["baseModel"]["repo"],
            "lora_alpha": manifest["training"]["lora"]["alpha"],
            "lora_dropout": manifest["training"]["lora"]["dropout"],
            "peft_type": "LORA",
            "r": rank,
            "target_modules": manifest["training"]["lora"]["targetModules"],
            "task_type": "CAUSAL_LM",
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    adapter_model = minimal_safetensors()
    eval_metrics = json.dumps(
        {
            "evalLoss": 0.5,
            "finite": True,
            "padding": "x" * eval_padding_bytes,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    payload_files = {
        "adapter_config.json": adapter_config,
        "adapter_model.safetensors": adapter_model,
        "eval_metrics.json": eval_metrics,
    }
    for filename, value in payload_files.items():
        manifest["files"][filename] = {
            "sizeBytes": len(value),
            "sha256": hashlib.sha256(value).hexdigest(),
        }

    manifest_bytes = json.dumps(
        manifest,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    artifact_sha = hashlib.sha256(manifest_bytes).hexdigest()
    ready = {
        "schemaVersion": "adapter-ready-v1",
        "artifactVersion": artifact_version,
        "artifactManifestFile": "artifact_manifest.json",
        "artifactManifestSha256": artifact_sha,
        "createdAt": "2026-07-23T18:28:55-04:00",
    }
    ready_bytes = json.dumps(ready, separators=(",", ":"), sort_keys=True).encode()
    prefix = f"s3://contract-fixture/adapters/{user_id}/{job_id}/{artifact_version}/"
    objects = {
        prefix + "READY": ready_bytes,
        prefix + "artifact_manifest.json": manifest_bytes,
        **{prefix + filename: value for filename, value in payload_files.items()},
    }
    request = LoadLoraRequest(
        lora_name=runtime_lora_name(lora_id, artifact_sha),
        lora_path=prefix,
        loraId=lora_id,
        artifactVersion=artifact_version,
        artifactSha256=artifact_sha,
        modelId="qwen-7b",
    )
    return PublishedFixture(
        prefix=prefix,
        request=request,
        objects=objects,
        manifest=manifest,
        ready=ready,
    )


def minimal_safetensors() -> bytes:
    header = json.dumps(
        {
            "adapter.weight": {
                "dtype": "F16",
                "shape": [1],
                "data_offsets": [0, 2],
            }
        },
        separators=(",", ":"),
    ).encode()
    padding = b" " * ((8 - len(header) % 8) % 8)
    padded_header = header + padding
    return struct.pack("<Q", len(padded_header)) + padded_header + b"\x00\x00"
