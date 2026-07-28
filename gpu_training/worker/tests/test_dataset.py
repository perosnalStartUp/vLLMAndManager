from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import USER_ID, FakeObjectStore

from training_worker.contracts import parse_job_message
from training_worker.dataset import (
    DatasetLoader,
    DatasetReadLimits,
    DatasetValidationError,
    FrozenT0DatasetValidator,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
T0_ROOT = REPOSITORY_ROOT / "contracts" / "t0"
TINY_ROOT = REPOSITORY_ROOT / "gpu_training" / "dataset_builder" / "fixtures" / "tiny"
sys.path.insert(0, str(T0_ROOT))


def _loader(
    store: FakeObjectStore,
    *,
    bucket: str,
    allow_synthetic_fixture: bool = False,
) -> DatasetLoader:
    return DatasetLoader(
        store=store,
        validator=FrozenT0DatasetValidator(),
        configured_bucket=bucket,
        limits=DatasetReadLimits(
            max_raw_bytes=2_000_000,
            max_processed_bytes=4_000_000,
        ),
        allow_synthetic_fixture=allow_synthetic_fixture,
    )


def test_loader_accepts_exact_t0_bundle_and_returns_exact_processed_bytes(
    job_message_bytes: bytes,
    object_store_with_dataset: FakeObjectStore,
) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")

    dataset = _loader(object_store_with_dataset, bucket="contract-fixture").load(job)

    assert dataset.dataset_version == "v1"
    assert dataset.record_count == 2
    assert dataset.processed_bytes == object_store_with_dataset.objects[job.dataset_s3_uri]
    assert len(dataset.processed_sha256) == 64
    assert dataset.synthetic_fixture is False


def test_tampered_bundle_fails_without_exposing_source_content(
    job_message_bytes: bytes,
    object_store_with_dataset: FakeObjectStore,
) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    private_marker = b"private-raw-source-marker"
    object_store_with_dataset.objects[job.dataset_s3_uri] += private_marker

    with pytest.raises(DatasetValidationError) as error:
        _loader(object_store_with_dataset, bucket="contract-fixture").load(job)

    assert private_marker.decode() not in str(error.value)
    assert error.value.__cause__ is None


def test_synthetic_fixture_requires_explicit_local_opt_in(
    job_message_bytes: bytes,
) -> None:
    original = parse_job_message(job_message_bytes, "contract-fixture")
    prefix = f"s3://dataset-fixture/datasets/{USER_ID}/00000000-0000-4000-8000-000000000004/"
    job = replace(original, dataset_s3_uri=f"{prefix}processed.jsonl")
    store = FakeObjectStore(
        {
            f"{prefix}raw.jsonl": (TINY_ROOT / "raw.jsonl").read_bytes(),
            f"{prefix}processed.jsonl": (TINY_ROOT / "processed.jsonl").read_bytes(),
            f"{prefix}dataset_manifest.json": (TINY_ROOT / "dataset_manifest.json").read_bytes(),
        }
    )

    with pytest.raises(DatasetValidationError, match="disabled"):
        _loader(store, bucket="dataset-fixture").load(job)

    accepted = _loader(
        store,
        bucket="dataset-fixture",
        allow_synthetic_fixture=True,
    ).load(job)
    assert accepted.synthetic_fixture is True
    assert accepted.dataset_version == "fixture-v1"


def test_dataset_read_limits_are_applied_before_validation(
    job_message_bytes: bytes,
    object_store_with_dataset: FakeObjectStore,
) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    loader = DatasetLoader(
        store=object_store_with_dataset,
        validator=FrozenT0DatasetValidator(),
        configured_bucket="contract-fixture",
        limits=DatasetReadLimits(max_raw_bytes=1, max_processed_bytes=1),
    )

    with pytest.raises(RuntimeError, match="read limit"):
        loader.load(job)
