from __future__ import annotations

from pathlib import Path

import pytest

from training_worker.runtime_config import (
    RuntimeConfig,
    RuntimeConfigurationError,
)


def _environment() -> dict[str, str]:
    return {
        "TRAINING_AWS_REGION": "us-east-1",
        "TRAINING_BUCKET": "personal-lora-dev",
        "TRAINING_QUEUE_URL": (
            "https://sqs.us-east-1.amazonaws.com/123456789012/personal-lora-dev-gpu-training"
        ),
        "TRAINING_BACKEND_BASE_URL": "https://backend.internal.example",
        "TRAINING_CALLBACK_SECRET_ARN": (
            "arn:aws:secretsmanager:us-east-1:123456789012:"
            "secret:personal-lora/dev/training-callback-AbCdEf"
        ),
        "TRAINING_CALLBACK_SECRET_JSON_FIELD": "token",
        "TRAINING_ASG_NAME": "personal-lora-dev-gpu-training",
        "TRAINING_KMS_KEY_ARN": (
            "arn:aws:kms:us-east-1:123456789012:key/00000000-0000-4000-8000-000000000007"
        ),
        "TRAINING_WORKING_MAX_LORA_RANK": "8",
        "TRAINING_EVALUATION_MAX_LOSS": "1.25",
        "TRAINING_ARTIFACT_VERSION": "candidate-v1",
        "TRAINING_CODE_COMMIT": "1" * 40,
        "IMAGE_TRAINING_CODE_COMMIT": "1" * 40,
        "TRAINING_CONTAINER_IMAGE_DIGEST": f"sha256:{'2' * 64}",
        "TRAINING_AMI_ID": f"ami-{'3' * 17}",
        "TRAINING_WORKSPACE_ROOT": "/var/lib/personal-lora-training/workspace",
        "TRAINING_MODEL_CACHE_ROOT": "/var/lib/personal-lora-training/model-cache",
        "TRAINING_VISIBILITY_TIMEOUT_SECONDS": "900",
        "TRAINING_VISIBILITY_RENEW_INTERVAL_SECONDS": "300",
        "TRAINING_VISIBILITY_RETRY_INTERVAL_SECONDS": "30",
        "TRAINING_VISIBILITY_MAX_FAILURES": "3",
        "TRAINING_MAX_RAW_DATASET_BYTES": "268435456",
        "TRAINING_MAX_PROCESSED_DATASET_BYTES": "536870912",
        "TRAINING_MAX_CHECKPOINT_BYTES": "1073741824",
        "TRAINING_CALLBACK_MAX_ATTEMPTS": "5",
    }


def test_runtime_config_requires_all_deployment_addresses_and_identities() -> None:
    config = RuntimeConfig.from_environment(_environment())

    assert config.region == "us-east-1"
    assert config.working_max_lora_rank == 8
    assert config.evaluation_max_loss == 1.25
    assert config.workspace_root == Path("/var/lib/personal-lora-training/workspace")
    assert config.visibility_timeout_seconds == 900
    assert config.max_checkpoint_bytes == 1_073_741_824


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("TRAINING_AWS_REGION", "region"),
        ("TRAINING_BUCKET", "Invalid_Bucket"),
        ("TRAINING_QUEUE_URL", "https://example.com/queue"),
        ("TRAINING_BACKEND_BASE_URL", "http://backend.internal.example"),
        ("TRAINING_BACKEND_BASE_URL", "https://token@backend.internal.example"),
        ("TRAINING_CALLBACK_SECRET_ARN", "not-an-arn"),
        ("TRAINING_WORKING_MAX_LORA_RANK", "7"),
        ("TRAINING_EVALUATION_MAX_LOSS", "nan"),
        ("TRAINING_CONTAINER_IMAGE_DIGEST", "latest"),
        ("TRAINING_AMI_ID", "ami-placeholder"),
        ("TRAINING_WORKSPACE_ROOT", "relative"),
        ("TRAINING_VISIBILITY_TIMEOUT_SECONDS", "43201"),
        ("TRAINING_VISIBILITY_RENEW_INTERVAL_SECONDS", "900"),
        ("TRAINING_VISIBILITY_RETRY_INTERVAL_SECONDS", "300"),
        ("TRAINING_CALLBACK_MAX_ATTEMPTS", "21"),
    ],
)
def test_runtime_config_rejects_unsafe_or_floating_values(
    field: str,
    value: str,
) -> None:
    environment = _environment()
    environment[field] = value

    with pytest.raises(RuntimeConfigurationError):
        RuntimeConfig.from_environment(environment)


def test_redacted_summary_contains_secret_identity_but_never_secret_value() -> None:
    environment = _environment()
    private_token = "private-callback-token"  # noqa: S105
    environment["TRAINING_CALLBACK_TOKEN"] = private_token

    summary = RuntimeConfig.from_environment(environment).redacted_summary()

    assert summary["callbackSecretArn"] == environment["TRAINING_CALLBACK_SECRET_ARN"]
    assert private_token not in repr(summary)
