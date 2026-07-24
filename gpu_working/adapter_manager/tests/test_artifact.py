from __future__ import annotations

import copy
import hashlib
import json

import pytest
from conftest import FakeArtifactSource, PublishedFixture, build_published_fixture

from adapter_manager.api_models import LoadLoraRequest
from adapter_manager.artifact import ArtifactMaterializer
from adapter_manager.cache import CacheManager
from adapter_manager.config import Settings
from adapter_manager.contracts import ContractValidator, runtime_lora_name
from adapter_manager.errors import AdapterManagerError, ErrorCode


def test_model_manifest_write_recovers_from_a_stale_temporary_file(
    settings: Settings,
) -> None:
    cache = CacheManager(settings.cache_root)
    cache.initialize()
    temporary = cache.model_root / ".model-manifest.json.tmp"
    temporary.write_bytes(b"crash residue")

    cache.write_model_manifest(b'{"modelId":"fixture"}')

    assert (cache.model_root / "model-manifest.json").read_bytes() == b'{"modelId":"fixture"}'
    assert not temporary.exists()


@pytest.mark.asyncio
async def test_materializes_and_reuses_an_atomic_cache_entry(
    settings: Settings,
    model_manifest_bytes: bytes,
    published_fixture: PublishedFixture,
) -> None:
    source = FakeArtifactSource(published_fixture.objects)
    cache = CacheManager(settings.cache_root)
    cache.initialize()
    validator = ContractValidator.from_repository()
    model = validator.validate_model_manifest(model_manifest_bytes)
    materializer = ArtifactMaterializer(settings, source, cache, validator)

    first = await materializer.materialize(published_fixture.request, model)
    second = await materializer.materialize(published_fixture.request, model)

    assert first.cache_status == "downloaded"
    assert second.cache_status == "hit"
    assert {path.name for path in first.local_path.iterdir()} == {
        "READY",
        "artifact_manifest.json",
        "adapter_config.json",
        "adapter_model.safetensors",
        "eval_metrics.json",
    }
    assert not any(cache.staging_root.iterdir())
    assert all(count == 1 for count in source.download_counts.values())


@pytest.mark.asyncio
async def test_rejects_noncanonical_or_unconfigured_source_prefix(
    settings: Settings,
    model_manifest_bytes: bytes,
    published_fixture: PublishedFixture,
) -> None:
    source = FakeArtifactSource(published_fixture.objects)
    cache = CacheManager(settings.cache_root)
    cache.initialize()
    validator = ContractValidator.from_repository()
    model = validator.validate_model_manifest(model_manifest_bytes)
    materializer = ArtifactMaterializer(settings, source, cache, validator)
    request = published_fixture.request.model_copy(
        update={"lora_path": published_fixture.prefix.replace("contract-fixture", "other-bucket")}
    )

    with pytest.raises(AdapterManagerError) as captured:
        await materializer.materialize(request, model)

    assert captured.value.code is ErrorCode.ADAPTER_SOURCE_FORBIDDEN
    assert source.read_counts == {}


@pytest.mark.asyncio
async def test_rejects_rank_above_runtime_maximum(
    settings: Settings,
    model_manifest_bytes: bytes,
) -> None:
    fixture = build_published_fixture(rank=17)
    source = FakeArtifactSource(fixture.objects)
    cache = CacheManager(settings.cache_root)
    cache.initialize()
    validator = ContractValidator.from_repository()
    model = validator.validate_model_manifest(model_manifest_bytes)
    materializer = ArtifactMaterializer(settings, source, cache, validator)

    with pytest.raises(AdapterManagerError) as captured:
        await materializer.materialize(fixture.request, model)

    assert captured.value.code is ErrorCode.ARTIFACT_INCOMPATIBLE
    assert source.download_counts == {}


@pytest.mark.asyncio
async def test_rejects_ready_manifest_hash_mismatch_without_downloading_payload(
    settings: Settings,
    model_manifest_bytes: bytes,
    published_fixture: PublishedFixture,
) -> None:
    objects = dict(published_fixture.objects)
    ready = copy.deepcopy(published_fixture.ready)
    ready["artifactManifestSha256"] = "f" * 64
    objects[published_fixture.prefix + "READY"] = json.dumps(ready).encode()
    source = FakeArtifactSource(objects)
    cache = CacheManager(settings.cache_root)
    cache.initialize()
    validator = ContractValidator.from_repository()
    model = validator.validate_model_manifest(model_manifest_bytes)
    materializer = ArtifactMaterializer(settings, source, cache, validator)

    with pytest.raises(AdapterManagerError) as captured:
        await materializer.materialize(published_fixture.request, model)

    assert captured.value.code is ErrorCode.ARTIFACT_CORRUPT
    assert source.download_counts == {}


@pytest.mark.asyncio
async def test_rejects_non_safetensors_payload_and_cleans_staging(
    settings: Settings,
    model_manifest_bytes: bytes,
    published_fixture: PublishedFixture,
) -> None:
    objects = dict(published_fixture.objects)
    invalid_model = b"not-a-safetensors-file"
    manifest = copy.deepcopy(published_fixture.manifest)
    manifest["files"]["adapter_model.safetensors"] = {
        "sizeBytes": len(invalid_model),
        "sha256": hashlib.sha256(invalid_model).hexdigest(),
    }
    manifest_bytes = json.dumps(manifest, separators=(",", ":"), sort_keys=True).encode()
    artifact_sha = hashlib.sha256(manifest_bytes).hexdigest()
    ready = copy.deepcopy(published_fixture.ready)
    ready["artifactManifestSha256"] = artifact_sha
    objects[published_fixture.prefix + "artifact_manifest.json"] = manifest_bytes
    objects[published_fixture.prefix + "READY"] = json.dumps(
        ready, separators=(",", ":"), sort_keys=True
    ).encode()
    objects[published_fixture.prefix + "adapter_model.safetensors"] = invalid_model
    request = LoadLoraRequest(
        **{
            **published_fixture.request.model_dump(),
            "artifactSha256": artifact_sha,
            "lora_name": runtime_lora_name(published_fixture.request.loraId, artifact_sha),
        }
    )
    source = FakeArtifactSource(objects)
    cache = CacheManager(settings.cache_root)
    cache.initialize()
    validator = ContractValidator.from_repository()
    model = validator.validate_model_manifest(model_manifest_bytes)
    materializer = ArtifactMaterializer(settings, source, cache, validator)

    with pytest.raises(AdapterManagerError) as captured:
        await materializer.materialize(request, model)

    assert captured.value.code is ErrorCode.ARTIFACT_CORRUPT
    assert not any(cache.staging_root.iterdir())
    assert not cache.entry_path(request.loraId, request.artifactSha256).exists()


@pytest.mark.asyncio
async def test_corrupt_cache_entry_is_removed_and_rebuilt(
    settings: Settings,
    model_manifest_bytes: bytes,
    published_fixture: PublishedFixture,
) -> None:
    source = FakeArtifactSource(published_fixture.objects)
    cache = CacheManager(settings.cache_root)
    cache.initialize()
    validator = ContractValidator.from_repository()
    model = validator.validate_model_manifest(model_manifest_bytes)
    materializer = ArtifactMaterializer(settings, source, cache, validator)
    first = await materializer.materialize(published_fixture.request, model)
    (first.local_path / "eval_metrics.json").write_text("corrupt", encoding="utf-8")

    rebuilt = await materializer.materialize(published_fixture.request, model)

    assert rebuilt.cache_status == "downloaded"
    assert all(count == 2 for count in source.download_counts.values())
