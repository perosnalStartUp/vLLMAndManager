"""Strict deployment-supplied runtime configuration with redacted summaries."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from training_worker.artifact import (
    AMI_PATTERN,
    ARTIFACT_VERSION_PATTERN,
    COMMIT_PATTERN,
    DIGEST_PATTERN,
)
from training_worker.contracts import validate_bucket_name

REGION_PATTERN = re.compile(r"^[a-z]{2}(?:-gov)?-[a-z]+-\d$")
ASG_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,254}$")
KMS_ARN_PATTERN = re.compile(
    r"^arn:(?:aws|aws-us-gov):kms:[a-z0-9-]+:\d{12}:key/"
    r"[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)
SECRET_ARN_PATTERN = re.compile(
    r"^arn:(?:aws|aws-us-gov):secretsmanager:[a-z0-9-]+:\d{12}:secret:"
    r"[A-Za-z0-9/_+=.@-]{1,512}$"
)


class RuntimeConfigurationError(ValueError):
    """Raised before any AWS/model work for missing or unsafe runtime inputs."""


def _required(environment: Mapping[str, str], name: str) -> str:
    value = environment.get(name)
    if not isinstance(value, str) or not value:
        raise RuntimeConfigurationError(f"{name} is required")
    if value != value.strip() or any(ord(character) < 32 for character in value):
        raise RuntimeConfigurationError(f"{name} is not canonical")
    return value


def _positive_int(environment: Mapping[str, str], name: str) -> int:
    value = _required(environment, name)
    if re.fullmatch(r"[1-9][0-9]*", value) is None:
        raise RuntimeConfigurationError(f"{name} must be a positive integer")
    return int(value)


def _bounded_positive_int(
    environment: Mapping[str, str],
    name: str,
    *,
    maximum: int,
) -> int:
    value = _positive_int(environment, name)
    if value > maximum:
        raise RuntimeConfigurationError(f"{name} exceeds {maximum}")
    return value


def _positive_float(environment: Mapping[str, str], name: str) -> float:
    value = _required(environment, name)
    try:
        parsed = float(value)
    except ValueError:
        raise RuntimeConfigurationError(f"{name} must be a positive number") from None
    if not 0 < parsed < float("inf"):
        raise RuntimeConfigurationError(f"{name} must be a positive finite number")
    return parsed


def _absolute_directory(environment: Mapping[str, str], name: str) -> Path:
    value = Path(_required(environment, name))
    if not value.is_absolute():
        raise RuntimeConfigurationError(f"{name} must be absolute")
    return value


def _backend_base_url(value: str) -> str:
    parsed = urlparse(value)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
        or value.endswith("/")
    ):
        raise RuntimeConfigurationError(
            "TRAINING_BACKEND_BASE_URL must be an origin-only HTTPS URL without credentials"
        )
    return value


def _queue_url(value: str, region: str) -> str:
    parsed = urlparse(value)
    expected_host = f"sqs.{region}.amazonaws.com"
    if (
        parsed.scheme != "https"
        or parsed.hostname != expected_host
        or parsed.query
        or parsed.fragment
        or re.fullmatch(r"/\d{12}/[A-Za-z0-9_-]{1,80}", parsed.path) is None
    ):
        raise RuntimeConfigurationError(
            "TRAINING_QUEUE_URL must be a canonical regional AWS SQS URL"
        )
    return value


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    region: str
    bucket: str
    queue_url: str
    backend_base_url: str
    callback_secret_arn: str
    callback_secret_json_field: str
    asg_name: str
    kms_key_arn: str
    working_max_lora_rank: int
    evaluation_max_loss: float
    artifact_version: str
    training_code_commit: str
    container_image_digest: str
    ami_id: str
    workspace_root: Path
    model_cache_root: Path
    visibility_timeout_seconds: int
    visibility_renew_interval_seconds: int
    visibility_retry_interval_seconds: int
    visibility_max_failures: int
    max_raw_dataset_bytes: int
    max_processed_dataset_bytes: int
    max_checkpoint_bytes: int
    callback_max_attempts: int

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> RuntimeConfig:
        region = _required(environment, "TRAINING_AWS_REGION")
        if REGION_PATTERN.fullmatch(region) is None:
            raise RuntimeConfigurationError("TRAINING_AWS_REGION is invalid")
        bucket = _required(environment, "TRAINING_BUCKET")
        try:
            validate_bucket_name(bucket)
        except ValueError:
            raise RuntimeConfigurationError("TRAINING_BUCKET is invalid") from None
        queue_url = _queue_url(
            _required(environment, "TRAINING_QUEUE_URL"),
            region,
        )
        backend_base_url = _backend_base_url(_required(environment, "TRAINING_BACKEND_BASE_URL"))
        secret_arn = _required(environment, "TRAINING_CALLBACK_SECRET_ARN")
        if SECRET_ARN_PATTERN.fullmatch(secret_arn) is None:
            raise RuntimeConfigurationError("TRAINING_CALLBACK_SECRET_ARN is invalid")
        secret_field = _required(environment, "TRAINING_CALLBACK_SECRET_JSON_FIELD")
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", secret_field) is None:
            raise RuntimeConfigurationError("TRAINING_CALLBACK_SECRET_JSON_FIELD is invalid")
        asg_name = _required(environment, "TRAINING_ASG_NAME")
        if ASG_PATTERN.fullmatch(asg_name) is None:
            raise RuntimeConfigurationError("TRAINING_ASG_NAME is invalid")
        kms_key_arn = _required(environment, "TRAINING_KMS_KEY_ARN")
        if KMS_ARN_PATTERN.fullmatch(kms_key_arn) is None:
            raise RuntimeConfigurationError("TRAINING_KMS_KEY_ARN is invalid")
        artifact_version = _required(environment, "TRAINING_ARTIFACT_VERSION")
        if ARTIFACT_VERSION_PATTERN.fullmatch(artifact_version) is None:
            raise RuntimeConfigurationError("TRAINING_ARTIFACT_VERSION is invalid")
        code_commit = _required(environment, "TRAINING_CODE_COMMIT")
        if COMMIT_PATTERN.fullmatch(code_commit) is None:
            raise RuntimeConfigurationError("TRAINING_CODE_COMMIT is invalid")
        image_code_commit = _required(environment, "IMAGE_TRAINING_CODE_COMMIT")
        if image_code_commit != code_commit:
            raise RuntimeConfigurationError(
                "TRAINING_CODE_COMMIT differs from the image build identity"
            )
        image_digest = _required(environment, "TRAINING_CONTAINER_IMAGE_DIGEST")
        if DIGEST_PATTERN.fullmatch(image_digest) is None:
            raise RuntimeConfigurationError("TRAINING_CONTAINER_IMAGE_DIGEST is invalid")
        ami_id = _required(environment, "TRAINING_AMI_ID")
        if AMI_PATTERN.fullmatch(ami_id) is None:
            raise RuntimeConfigurationError("TRAINING_AMI_ID is invalid")
        working_rank = _positive_int(environment, "TRAINING_WORKING_MAX_LORA_RANK")
        if working_rank < 8:
            raise RuntimeConfigurationError("TRAINING_WORKING_MAX_LORA_RANK is below frozen rank 8")
        workspace_root = _absolute_directory(environment, "TRAINING_WORKSPACE_ROOT")
        model_cache_root = _absolute_directory(environment, "TRAINING_MODEL_CACHE_ROOT")
        if workspace_root == model_cache_root:
            raise RuntimeConfigurationError("runtime roots must differ")
        visibility_timeout = _bounded_positive_int(
            environment,
            "TRAINING_VISIBILITY_TIMEOUT_SECONDS",
            maximum=43_200,
        )
        visibility_renew = _bounded_positive_int(
            environment,
            "TRAINING_VISIBILITY_RENEW_INTERVAL_SECONDS",
            maximum=43_199,
        )
        visibility_retry = _bounded_positive_int(
            environment,
            "TRAINING_VISIBILITY_RETRY_INTERVAL_SECONDS",
            maximum=43_198,
        )
        if visibility_renew >= visibility_timeout:
            raise RuntimeConfigurationError(
                "TRAINING_VISIBILITY_RENEW_INTERVAL_SECONDS must be below the timeout"
            )
        if visibility_retry >= visibility_renew:
            raise RuntimeConfigurationError(
                "TRAINING_VISIBILITY_RETRY_INTERVAL_SECONDS must be below the renew interval"
            )
        return cls(
            region=region,
            bucket=bucket,
            queue_url=queue_url,
            backend_base_url=backend_base_url,
            callback_secret_arn=secret_arn,
            callback_secret_json_field=secret_field,
            asg_name=asg_name,
            kms_key_arn=kms_key_arn,
            working_max_lora_rank=working_rank,
            evaluation_max_loss=_positive_float(
                environment,
                "TRAINING_EVALUATION_MAX_LOSS",
            ),
            artifact_version=artifact_version,
            training_code_commit=code_commit,
            container_image_digest=image_digest,
            ami_id=ami_id,
            workspace_root=workspace_root,
            model_cache_root=model_cache_root,
            visibility_timeout_seconds=visibility_timeout,
            visibility_renew_interval_seconds=visibility_renew,
            visibility_retry_interval_seconds=visibility_retry,
            visibility_max_failures=_bounded_positive_int(
                environment,
                "TRAINING_VISIBILITY_MAX_FAILURES",
                maximum=20,
            ),
            max_raw_dataset_bytes=_bounded_positive_int(
                environment,
                "TRAINING_MAX_RAW_DATASET_BYTES",
                maximum=2_147_483_648,
            ),
            max_processed_dataset_bytes=_bounded_positive_int(
                environment,
                "TRAINING_MAX_PROCESSED_DATASET_BYTES",
                maximum=2_147_483_648,
            ),
            max_checkpoint_bytes=_bounded_positive_int(
                environment,
                "TRAINING_MAX_CHECKPOINT_BYTES",
                maximum=2_147_483_648,
            ),
            callback_max_attempts=_bounded_positive_int(
                environment,
                "TRAINING_CALLBACK_MAX_ATTEMPTS",
                maximum=20,
            ),
        )

    def redacted_summary(self) -> dict[str, object]:
        """Return configuration identity without a secret value or source content."""
        return {
            "region": self.region,
            "bucket": self.bucket,
            "queueHost": urlparse(self.queue_url).hostname,
            "backendHost": urlparse(self.backend_base_url).hostname,
            "callbackSecretArn": self.callback_secret_arn,
            "asgName": self.asg_name,
            "kmsKeyArn": self.kms_key_arn,
            "workingMaxLoraRank": self.working_max_lora_rank,
            "artifactVersion": self.artifact_version,
            "trainingCodeCommit": self.training_code_commit,
            "containerImageDigest": self.container_image_digest,
            "amiId": self.ami_id,
            "workspaceRoot": str(self.workspace_root),
            "modelCacheRoot": str(self.model_cache_root),
            "visibilityTimeoutSeconds": self.visibility_timeout_seconds,
            "visibilityRenewIntervalSeconds": self.visibility_renew_interval_seconds,
            "visibilityRetryIntervalSeconds": self.visibility_retry_interval_seconds,
            "visibilityMaxFailures": self.visibility_max_failures,
            "maxRawDatasetBytes": self.max_raw_dataset_bytes,
            "maxProcessedDatasetBytes": self.max_processed_dataset_bytes,
            "maxCheckpointBytes": self.max_checkpoint_bytes,
            "callbackMaxAttempts": self.callback_max_attempts,
        }
