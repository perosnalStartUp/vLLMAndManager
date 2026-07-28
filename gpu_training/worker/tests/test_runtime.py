from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request

import pytest

import training_worker.runtime as runtime
from training_worker.runtime import (
    Ec2Identity,
    RuntimeHealth,
    RuntimeStartupError,
    build_worker,
    ec2_identity_from_imdsv2,
)
from training_worker.runtime_config import RuntimeConfig


def _config(tmp_path: Path) -> RuntimeConfig:
    workspace = tmp_path / "workspace"
    cache = tmp_path / "model-cache"
    workspace.mkdir()
    cache.mkdir()
    return RuntimeConfig(
        region="us-east-1",
        bucket="personal-lora-dev",
        queue_url=(
            "https://sqs.us-east-1.amazonaws.com/123456789012/personal-lora-dev-gpu-training"
        ),
        backend_base_url="https://backend.internal.example",
        callback_secret_arn=(  # noqa: S106 -- ARN only; no secret value
            "arn:aws:secretsmanager:us-east-1:123456789012:"
            "secret:personal-lora/dev/training-callback-AbCdEf"
        ),
        callback_secret_json_field="token",  # noqa: S106 -- JSON field name only
        asg_name="personal-lora-dev-gpu-training",
        kms_key_arn=("arn:aws:kms:us-east-1:123456789012:key/00000000-0000-4000-8000-000000000007"),
        working_max_lora_rank=8,
        evaluation_max_loss=1.25,
        artifact_version="candidate-v1",
        training_code_commit="1" * 40,
        container_image_digest=f"sha256:{'2' * 64}",
        ami_id=f"ami-{'3' * 17}",
        workspace_root=workspace,
        model_cache_root=cache,
        visibility_timeout_seconds=900,
        visibility_renew_interval_seconds=300,
        visibility_retry_interval_seconds=30,
        visibility_max_failures=3,
        max_raw_dataset_bytes=268_435_456,
        max_processed_dataset_bytes=536_870_912,
        max_checkpoint_bytes=1_073_741_824,
        callback_max_attempts=5,
    )


def test_runtime_health_is_tied_to_live_pid_and_current_image(tmp_path: Path) -> None:
    health = RuntimeHealth(_config(tmp_path))

    assert health.is_ready() is False
    health.mark_ready(pid=os.getpid(), started_at=datetime.now(UTC))
    assert health.is_ready() is True
    health.clear()
    assert health.is_ready() is False


def test_imdsv2_identity_uses_token_for_instance_and_ami(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter(
        [
            b"imdsv2-token",
            b"i-11111111111111111",
            b"ami-22222222222222222",
        ]
    )
    requests: list[Request] = []

    def payload(request: Request, *, timeout_seconds: float) -> bytes:
        assert timeout_seconds == 2.0
        requests.append(request)
        return next(responses)

    monkeypatch.setattr(runtime, "_imds_payload", payload)

    identity = ec2_identity_from_imdsv2()

    assert identity == Ec2Identity(
        instance_id="i-11111111111111111",
        ami_id="ami-22222222222222222",
    )
    assert requests[0].get_method() == "PUT"
    assert requests[1].get_header("X-aws-ec2-metadata-token") == "imdsv2-token"
    assert requests[2].get_header("X-aws-ec2-metadata-token") == "imdsv2-token"


def test_production_composition_rejects_configured_ami_mismatch_before_aws_clients(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runtime,
        "ec2_identity_from_imdsv2",
        lambda: Ec2Identity(
            instance_id="i-11111111111111111",
            ami_id="ami-22222222222222222",
        ),
    )

    with pytest.raises(RuntimeStartupError, match="AMI identity differs"):
        build_worker(_config(tmp_path))
