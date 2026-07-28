from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from conftest import (
    JOB_ID,
    FakeClock,
    FakeObjectStore,
    trainer_output,
)

from training_worker.artifact import (
    ArtifactBuild,
    ArtifactProvenance,
    ArtifactPublicationError,
    ArtifactPublisher,
)
from training_worker.contracts import parse_job_message
from training_worker.ports import TrainerOutput

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
W0_ROOT = REPOSITORY_ROOT / "contracts" / "w0"


def _load_w0_validator() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "frozen_w0_validate_contracts",
        W0_ROOT / "validate_contracts.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build(training_projection: dict[str, Any]) -> ArtifactBuild:
    return ArtifactBuild(
        artifact_version="fixture-artifact-v1",
        dataset_sha256="1" * 64,
        provenance=ArtifactProvenance(
            training_code_commit="2" * 40,
            container_image_digest=f"sha256:{'3' * 64}",
            ami_id=f"ami-{'4' * 17}",
        ),
        dependencies={
            "torch": "fixture",
            "transformers": "fixture",
            "trl": "fixture",
            "peft": "fixture",
        },
        training=training_projection,
        created_at=FakeClock().now(),
    )


def test_publisher_writes_ready_last_and_matches_w0_contract(
    job_message_bytes: bytes,
    training_projection: dict[str, Any],
) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    store = FakeObjectStore()

    identity = ArtifactPublisher(store).publish(
        job=job,
        output=trainer_output(),
        build=_build(training_projection),
    )

    writes = [uri for operation, uri in store.operations if operation == "write"]
    assert writes[-1] == f"{identity.uri}READY"
    manifest_bytes = store.objects[f"{identity.uri}artifact_manifest.json"]
    artifact = json.loads(manifest_bytes)
    ready = json.loads(store.objects[f"{identity.uri}READY"])
    model = json.loads((W0_ROOT / "examples" / "model-manifest.json").read_bytes())
    frozen = _load_w0_validator()
    frozen.validate_model_manifest(model)
    frozen.validate_artifact_manifest(artifact, model)
    frozen.validate_ready_marker(ready, artifact, manifest_bytes)

    assert artifact["jobId"] == JOB_ID
    assert ready["artifactManifestSha256"] == identity.sha256


def test_duplicate_publication_verifies_existing_exact_artifact_without_writes(
    job_message_bytes: bytes,
    training_projection: dict[str, Any],
) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    store = FakeObjectStore()
    publisher = ArtifactPublisher(store)
    build = _build(training_projection)
    output = trainer_output()
    first = publisher.publish(job=job, output=output, build=build)
    first_write_count = sum(operation == "write" for operation, _ in store.operations)

    duplicate = publisher.publish(job=job, output=output, build=build)

    assert duplicate == first
    assert sum(operation == "write" for operation, _ in store.operations) == first_write_count


def test_partial_prefix_and_commit_guard_prevent_ready_publication(
    job_message_bytes: bytes,
    training_projection: dict[str, Any],
) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    build = _build(training_projection)
    prefix = f"{job.adapter_output_prefix}{build.artifact_version}/"
    partial = FakeObjectStore({f"{prefix}adapter_config.json": b"partial"})
    with pytest.raises(ArtifactPublicationError, match="cannot be overwritten"):
        ArtifactPublisher(partial).publish(
            job=job,
            output=trainer_output(),
            build=build,
        )

    guarded = FakeObjectStore()

    def reject_commit() -> None:
        raise RuntimeError("synthetic ownership loss")

    with pytest.raises(RuntimeError, match="ownership loss"):
        ArtifactPublisher(guarded).publish(
            job=job,
            output=trainer_output(),
            build=build,
            commit_guard=reject_commit,
        )
    assert f"{prefix}READY" not in guarded.objects


@pytest.mark.parametrize(
    "output",
    [
        TrainerOutput(
            adapter_files={
                **trainer_output().adapter_files,
                "pytorch_model.bin": b"unsafe-pickle",
            },
            evaluation_summary={"eval_loss": 0.5},
        ),
        TrainerOutput(
            adapter_files={
                **trainer_output().adapter_files,
                "adapter_model.safetensors": b"not-safetensors",
            },
            evaluation_summary={"eval_loss": 0.5},
        ),
        TrainerOutput(
            adapter_files={
                **trainer_output().adapter_files,
                "eval_metrics.json": b'{"eval_loss": NaN}\n',
            },
            evaluation_summary={"eval_loss": float("nan")},
        ),
    ],
)
def test_unsafe_or_corrupt_trainer_output_is_rejected_before_writes(
    job_message_bytes: bytes,
    training_projection: dict[str, Any],
    output: TrainerOutput,
) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")
    store = FakeObjectStore()

    with pytest.raises(ArtifactPublicationError):
        ArtifactPublisher(store).publish(
            job=job,
            output=output,
            build=_build(training_projection),
        )

    assert not any(operation == "write" for operation, _ in store.operations)
