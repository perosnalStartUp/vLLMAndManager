from __future__ import annotations

import io
import json

import pytest
from conftest import (
    FakeArtifactSource,
    FakeEventLogger,
    FakeGpuTelemetry,
    FakeVllm,
    PublishedFixture,
)
from fastapi.testclient import TestClient

from adapter_manager.app import create_app
from adapter_manager.config import Settings
from adapter_manager.events import EventValidationError, StructuredEventLogger
from adapter_manager.telemetry import MIB_BYTES, NvidiaSmiGpuTelemetry


def test_working_logs_loaded_count_gpu_memory_and_output_speed(
    settings: Settings,
    model_manifest_bytes: bytes,
    published_fixture: PublishedFixture,
) -> None:
    source = FakeArtifactSource(
        {
            settings.model_manifest_s3_uri: model_manifest_bytes,
            **published_fixture.objects,
        }
    )
    events = FakeEventLogger()
    gpu = FakeGpuTelemetry()
    app = create_app(
        settings,
        source=source,
        vllm=FakeVllm(),
        events=events,
        gpu_telemetry=gpu,
    )

    with TestClient(app) as client:
        loaded = client.post(
            "/v1/load_lora_adapter",
            json=published_fixture.request.model_dump(),
        )
        assert loaded.status_code == 200
        chat = client.post(
            "/v1/chat/completions",
            json={
                "model": published_fixture.request.lora_name,
                "messages": [{"role": "user", "content": "private fixture prompt"}],
            },
        )
        assert chat.status_code == 200
        unloaded = client.post(
            "/v1/unload_lora_adapter",
            json={"lora_name": published_fixture.request.lora_name},
        )
        assert unloaded.status_code == 200
        metrics = client.get("/metrics").text

    by_name = {str(event["event"]): event for event in events.events}
    load_fields = by_name["adapter.load_completed"]["fields"]
    assert isinstance(load_fields, dict)
    assert load_fields["loadedLoraCount"] == 1
    assert load_fields["gpuMemoryUsedBytes"] == 10 * MIB_BYTES
    inference_fields = by_name["inference.completed"]["fields"]
    assert isinstance(inference_fields, dict)
    assert inference_fields["completionTokens"] == 2
    assert inference_fields["outputTokensPerSecond"] > 0
    unload_fields = by_name["adapter.unload_completed"]["fields"]
    assert isinstance(unload_fields, dict)
    assert unload_fields["loadedLoraCount"] == 0
    assert "private fixture prompt" not in json.dumps(events.events)
    assert "adapter_manager_loaded_loras 0" in metrics
    assert "adapter_manager_completion_tokens_total 2" in metrics
    assert f"adapter_manager_gpu_memory_used_bytes {10 * MIB_BYTES}" in metrics


def test_event_output_rejects_prompt_or_response_fields() -> None:
    stdout = io.StringIO()
    logger = StructuredEventLogger(stdout)

    logger.emit(
        event="inference.completed",
        level="info",
        fields={
            "completionTokens": 4,
            "durationMs": 250.0,
            "outputTokensPerSecond": 16.0,
        },
    )

    record = json.loads(stdout.getvalue())
    assert record["schemaVersion"] == "working-event-v1"
    with pytest.raises(EventValidationError, match="field name"):
        logger.emit(
            event="inference.completed",
            level="info",
            fields={"prompt": "private text"},
        )
    with pytest.raises(EventValidationError, match="content-free"):
        logger.emit(
            event="runtime.initialized",
            level="error",
            fields={"reasonCode": "private text with spaces"},
        )


def test_nvidia_smi_parser_aggregates_multiple_gpu_memory_rows() -> None:
    snapshot = NvidiaSmiGpuTelemetry.parse_csv(b"1024, 24576\n2048, 24576\n")

    assert snapshot is not None
    assert snapshot.gpu_count == 2
    assert snapshot.used_bytes == 3_072 * MIB_BYTES
    assert snapshot.total_bytes == 49_152 * MIB_BYTES
    assert NvidiaSmiGpuTelemetry.parse_csv(b"not-a-number") is None


def test_observability_failure_does_not_fail_adapter_load(
    settings: Settings,
    model_manifest_bytes: bytes,
    published_fixture: PublishedFixture,
) -> None:
    source = FakeArtifactSource(
        {
            settings.model_manifest_s3_uri: model_manifest_bytes,
            **published_fixture.objects,
        }
    )
    events = FakeEventLogger()
    events.fail = True
    app = create_app(
        settings,
        source=source,
        vllm=FakeVllm(),
        events=events,
        gpu_telemetry=FakeGpuTelemetry(),
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/load_lora_adapter",
            json=published_fixture.request.model_dump(),
        )

    assert response.status_code == 200
