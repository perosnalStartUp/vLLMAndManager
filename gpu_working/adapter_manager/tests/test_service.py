from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import (
    FakeArtifactSource,
    FakeEventLogger,
    FakeGpuTelemetry,
    FakeVllm,
    PublishedFixture,
    build_published_fixture,
)

from adapter_manager.api_models import ChatCompletionRequest, UnloadLoraRequest
from adapter_manager.auth import AuthPolicy
from adapter_manager.cache import CacheManager
from adapter_manager.config import Settings
from adapter_manager.contracts import ContractValidator
from adapter_manager.errors import AdapterManagerError, ErrorCode
from adapter_manager.metrics import Metrics
from adapter_manager.secrets import StaticSecretResolver
from adapter_manager.service import AdapterManager


def build_manager(
    settings: Settings,
    source: FakeArtifactSource,
    vllm: FakeVllm,
) -> AdapterManager:
    return AdapterManager(
        settings=settings,
        source=source,
        cache=CacheManager(settings.cache_root),
        validator=ContractValidator.from_repository(),
        vllm=vllm,
        auth=AuthPolicy(settings, StaticSecretResolver("unused")),
        metrics=Metrics(),
        events=FakeEventLogger(),
        gpu_telemetry=FakeGpuTelemetry(),
    )


@pytest.mark.asyncio
async def test_concurrent_loads_download_and_load_once(
    settings: Settings,
    model_manifest_bytes: bytes,
    published_fixture: PublishedFixture,
) -> None:
    objects = {
        settings.model_manifest_s3_uri: model_manifest_bytes,
        **published_fixture.objects,
    }
    source = FakeArtifactSource(objects, delay_seconds=0.002)
    vllm = FakeVllm()
    manager = build_manager(settings, source, vllm)
    await manager.initialize()

    responses = await asyncio.gather(
        *(manager.load_adapter(published_fixture.request) for _ in range(10))
    )

    assert all(response.status == "loaded" for response in responses)
    assert len(vllm.load_calls) == 1
    assert all(count == 1 for count in source.download_counts.values())


@pytest.mark.asyncio
async def test_conflicting_publication_descriptor_cannot_share_single_flight_success(
    settings: Settings,
    model_manifest_bytes: bytes,
    published_fixture: PublishedFixture,
) -> None:
    source = FakeArtifactSource(
        {
            settings.model_manifest_s3_uri: model_manifest_bytes,
            **published_fixture.objects,
        },
        delay_seconds=0.002,
    )
    vllm = FakeVllm()
    manager = build_manager(settings, source, vllm)
    await manager.initialize()
    conflicting = published_fixture.request.model_copy(
        update={"artifactVersion": "conflicting-version"}
    )

    valid_result, invalid_result = await asyncio.gather(
        manager.load_adapter(published_fixture.request),
        manager.load_adapter(conflicting),
        return_exceptions=True,
    )

    assert not isinstance(valid_result, BaseException)
    assert isinstance(invalid_result, AdapterManagerError)
    assert invalid_result.code is ErrorCode.ARTIFACT_INCOMPATIBLE
    assert len(vllm.load_calls) == 1


@pytest.mark.asyncio
async def test_restart_between_load_and_chat_is_explicit_no_fallback(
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
    vllm = FakeVllm()
    manager = build_manager(settings, source, vllm)
    await manager.initialize()
    await manager.load_adapter(published_fixture.request)
    vllm.restart()
    request = ChatCompletionRequest(
        model=published_fixture.request.lora_name,
        messages=[{"role": "user", "content": "fixture"}],
    )

    with pytest.raises(AdapterManagerError) as captured:
        await manager.chat(request)

    assert captured.value.code is ErrorCode.ADAPTER_NOT_LOADED
    assert vllm.chat_calls == []
    assert "qwen-7b" in vllm.models
    assert manager.metrics.loaded_loras == 0


@pytest.mark.asyncio
async def test_manager_restart_clears_untracked_runtime_adapters(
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
    vllm = FakeVllm()
    first_manager = build_manager(settings, source, vllm)
    await first_manager.initialize()
    await first_manager.load_adapter(published_fixture.request)
    assert published_fixture.request.lora_name in vllm.models

    restarted_manager = build_manager(settings, source, vllm)
    await restarted_manager.initialize()

    assert published_fixture.request.lora_name not in vllm.models
    with pytest.raises(AdapterManagerError) as captured:
        await restarted_manager.chat(
            ChatCompletionRequest(
                model=published_fixture.request.lora_name,
                messages=[{"role": "user", "content": "fixture"}],
            )
        )
    assert captured.value.code is ErrorCode.ADAPTER_NOT_LOADED


@pytest.mark.asyncio
async def test_unload_rejects_in_flight_and_succeeds_after_release(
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
    vllm = FakeVllm()
    manager = build_manager(settings, source, vllm)
    await manager.initialize()
    await manager.load_adapter(published_fixture.request)
    lease = await manager.registry.acquire(published_fixture.request.lora_name)
    unload = UnloadLoraRequest(lora_name=published_fixture.request.lora_name)

    with pytest.raises(AdapterManagerError) as captured:
        await manager.unload_adapter(unload)
    assert captured.value.code is ErrorCode.ADAPTER_IN_USE

    await lease.release()
    response = await manager.unload_adapter(unload)
    assert response.status == "unloaded"


@pytest.mark.asyncio
async def test_stream_holds_and_releases_in_flight_lease(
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
    vllm = FakeVllm()
    manager = build_manager(settings, source, vllm)
    await manager.initialize()
    await manager.load_adapter(published_fixture.request)
    request = ChatCompletionRequest(
        model=published_fixture.request.lora_name,
        messages=[{"role": "user", "content": "fixture"}],
        stream=True,
    )

    stream = await manager.stream_chat(request)
    before = await manager.registry.snapshots()
    chunks = [chunk async for chunk in stream]
    after = await manager.registry.snapshots()

    assert before[0].in_flight == 1
    assert b"".join(chunks).endswith(b"data: [DONE]\n\n")
    assert after[0].in_flight == 0
    assert manager.request_limiter.active == 0
    events = manager.events
    assert isinstance(events, FakeEventLogger)
    stream_events = [
        event for event in events.events if event["event"] == "inference.stream_completed"
    ]
    assert len(stream_events) == 1
    fields = stream_events[0]["fields"]
    assert isinstance(fields, dict)
    assert fields["completionTokens"] == 2
    assert fields["outputTokensPerSecond"] > 0


@pytest.mark.asyncio
async def test_base_model_response_is_rejected(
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
    vllm = FakeVllm()
    manager = build_manager(settings, source, vllm)
    await manager.initialize()
    await manager.load_adapter(published_fixture.request)
    vllm.response_model_override = "qwen-7b"
    request = ChatCompletionRequest(
        model=published_fixture.request.lora_name,
        messages=[{"role": "user", "content": "fixture"}],
    )

    with pytest.raises(AdapterManagerError) as captured:
        await manager.chat(request)

    assert captured.value.code is ErrorCode.VLLM_UNAVAILABLE


@pytest.mark.asyncio
async def test_two_adapters_remain_isolated_under_concurrent_chat(
    settings: Settings,
    model_manifest_bytes: bytes,
    published_fixture: PublishedFixture,
) -> None:
    second = build_published_fixture(
        user_id="00000000-0000-4000-8000-000000000022",
        job_id="00000000-0000-4000-8000-000000000021",
        lora_id="00000000-0000-4000-8000-000000000023",
    )
    source = FakeArtifactSource(
        {
            settings.model_manifest_s3_uri: model_manifest_bytes,
            **published_fixture.objects,
            **second.objects,
        }
    )
    vllm = FakeVllm()
    manager = build_manager(settings, source, vllm)
    await manager.initialize()
    await asyncio.gather(
        manager.load_adapter(published_fixture.request),
        manager.load_adapter(second.request),
    )
    first_chat = ChatCompletionRequest(
        model=published_fixture.request.lora_name,
        messages=[{"role": "user", "content": "first"}],
    )
    second_chat = ChatCompletionRequest(
        model=second.request.lora_name,
        messages=[{"role": "user", "content": "second"}],
    )

    first_reply, second_reply = await asyncio.gather(
        manager.chat(first_chat),
        manager.chat(second_chat),
    )

    assert published_fixture.request.lora_name.encode() in first_reply.content
    assert second.request.lora_name.encode() in second_reply.content
    assert {call["model"] for call in vllm.chat_calls} == {
        published_fixture.request.lora_name,
        second.request.lora_name,
    }


@pytest.mark.asyncio
async def test_cache_eviction_does_not_remove_in_flight_adapter(
    settings: Settings,
    model_manifest_bytes: bytes,
    published_fixture: PublishedFixture,
    tmp_path: Path,
) -> None:
    first = build_published_fixture(eval_padding_bytes=5_000)
    second = build_published_fixture(
        user_id="00000000-0000-4000-8000-000000000012",
        job_id="00000000-0000-4000-8000-000000000011",
        lora_id="00000000-0000-4000-8000-000000000013",
        eval_padding_bytes=5_000,
    )
    constrained_settings = replace(
        settings,
        cache_root=tmp_path / "small-cache",
        max_manifest_bytes=1_700,
        max_artifact_bytes=5_300,
        max_cache_bytes=8_700,
    )
    source = FakeArtifactSource(
        {
            constrained_settings.model_manifest_s3_uri: model_manifest_bytes,
            **first.objects,
            **second.objects,
        }
    )
    vllm = FakeVllm()
    manager = build_manager(constrained_settings, source, vllm)
    await manager.initialize()
    await manager.load_adapter(first.request)
    first_path = manager.cache.entry_path(
        first.request.loraId,
        first.request.artifactSha256,
    )
    lease = await manager.registry.acquire(first.request.lora_name)

    await manager.load_adapter(second.request)

    assert first_path.exists()
    assert first.request.lora_name in vllm.models
    await lease.release()

    third = build_published_fixture(
        user_id="00000000-0000-4000-8000-000000000032",
        job_id="00000000-0000-4000-8000-000000000031",
        lora_id="00000000-0000-4000-8000-000000000033",
        eval_padding_bytes=5_000,
    )
    source.objects.update(third.objects)
    await manager.load_adapter(third.request)

    assert not first_path.exists()
    assert first.request.lora_name not in vllm.models
