"""Production AWS composition root for one single-GPU Training worker."""

from __future__ import annotations

import importlib
import json
import os
import re
import signal
import sys
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from types import FrameType
from typing import Any, cast
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from training_worker.artifact import ArtifactProvenance, ArtifactPublisher
from training_worker.aws_adapters import (
    AwsInstanceProtectionAdapter,
    AwsObjectStoreAdapter,
    AwsQueueAdapter,
    AwsSecretsTokenProvider,
    BackendHttpAdapter,
    UrllibHttpTransport,
)
from training_worker.aws_state import S3JobStateStore
from training_worker.callbacks import CallbackDispatcher
from training_worker.checkpoint import CheckpointManager
from training_worker.dataset import (
    DatasetLoader,
    DatasetReadLimits,
    FrozenT0DatasetValidator,
)
from training_worker.engine import (
    ArtifactBuildTemplate,
    TrainingWorker,
    WorkerResult,
)
from training_worker.evaluation import EvaluationGate, EvaluationThresholds
from training_worker.events import StructuredEventLogger
from training_worker.heartbeat import HeartbeatPolicy, LeaseHeartbeat
from training_worker.preflight import EXPECTED_DISTRIBUTIONS, run_preflight
from training_worker.qlora import (
    HuggingFaceQloraTrainer,
    HuggingFaceSavedAdapterEvaluator,
    QloraRuntimeConfig,
)
from training_worker.runtime_config import RuntimeConfig

IMDS_BASE_URL = "http://169.254.169.254/latest"
IMDS_TOKEN_BYTES = 4_096
INSTANCE_ID_PATTERN = re.compile(r"^i-[0-9a-f]{17}$")
AMI_ID_PATTERN = re.compile(r"^ami-[0-9a-f]{17}$")
HEALTH_SCHEMA_VERSION = "training-worker-health-v1"


class RuntimeStartupError(RuntimeError):
    """Stable startup failure suitable for service-manager logs."""


class SystemClock:
    def monotonic(self) -> float:
        return time.monotonic()

    def now(self) -> datetime:
        return datetime.now(UTC)


class UuidFactory:
    def new_uuid(self) -> str:
        return str(uuid.uuid4())


def _imds_payload(request: Request, *, timeout_seconds: float) -> bytes:
    try:
        with urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310 -- EC2 IMDSv2
            payload = response.read(IMDS_TOKEN_BYTES + 1)
    except (HTTPError, URLError, TimeoutError, OSError):
        raise RuntimeStartupError("EC2 IMDSv2 request failed") from None
    if not isinstance(payload, bytes) or not payload or len(payload) > IMDS_TOKEN_BYTES:
        raise RuntimeStartupError("EC2 IMDSv2 response is invalid")
    return payload


@dataclass(frozen=True, slots=True)
class Ec2Identity:
    instance_id: str
    ami_id: str


def ec2_identity_from_imdsv2(*, timeout_seconds: float = 2.0) -> Ec2Identity:
    """Resolve the current EC2/AMI identity without accepting IMDSv1 fallback."""
    token_request = Request(  # noqa: S310 -- fixed EC2 link-local endpoint
        f"{IMDS_BASE_URL}/api/token",
        method="PUT",
        headers={"X-aws-ec2-metadata-token-ttl-seconds": "21600"},
    )
    token_bytes = _imds_payload(token_request, timeout_seconds=timeout_seconds)
    try:
        token = token_bytes.decode("ascii")
    except UnicodeDecodeError:
        raise RuntimeStartupError("EC2 IMDSv2 token is invalid") from None
    if token != token.strip() or any(ord(character) < 33 for character in token):
        raise RuntimeStartupError("EC2 IMDSv2 token is invalid")

    identities: dict[str, str] = {}
    for label, path in {
        "instance_id": "instance-id",
        "ami_id": "ami-id",
    }.items():
        identity_request = Request(  # noqa: S310 -- fixed EC2 link-local endpoint
            f"{IMDS_BASE_URL}/meta-data/{path}",
            headers={"X-aws-ec2-metadata-token": token},
        )
        identity_bytes = _imds_payload(identity_request, timeout_seconds=timeout_seconds)
        try:
            identities[label] = identity_bytes.decode("ascii")
        except UnicodeDecodeError:
            raise RuntimeStartupError("EC2 instance identity is invalid") from None
    if (
        INSTANCE_ID_PATTERN.fullmatch(identities["instance_id"]) is None
        or AMI_ID_PATTERN.fullmatch(identities["ami_id"]) is None
    ):
        raise RuntimeStartupError("EC2 instance identity is invalid")
    return Ec2Identity(
        instance_id=identities["instance_id"],
        ami_id=identities["ami_id"],
    )


class RuntimeHealth:
    """Container-local readiness marker tied to the running PID and image digest."""

    def __init__(self, config: RuntimeConfig) -> None:
        self._path = config.workspace_root / ".training-worker-ready.json"
        self._image_digest = config.container_image_digest

    def mark_ready(self, *, pid: int, started_at: datetime) -> None:
        payload = (
            json.dumps(
                {
                    "schemaVersion": HEALTH_SCHEMA_VERSION,
                    "pid": pid,
                    "startedAt": started_at.isoformat(),
                    "containerImageDigest": self._image_digest,
                },
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
        temporary = self._path.with_name(f"{self._path.name}.tmp-{pid}")
        try:
            with temporary.open("wb") as stream:
                os.chmod(temporary, 0o600)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self._path)
        except OSError:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            raise RuntimeStartupError("worker readiness marker could not be written") from None

    def clear(self) -> None:
        try:
            self._path.unlink()
        except FileNotFoundError:
            return
        except OSError:
            raise RuntimeStartupError("worker readiness marker could not be removed") from None

    def is_ready(self) -> bool:
        try:
            if self._path.is_symlink():
                return False
            value = json.loads(self._path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, UnicodeDecodeError, json.JSONDecodeError):
            return False
        if not isinstance(value, dict):
            return False
        record = cast(dict[str, object], value)
        pid = record.get("pid")
        if (
            set(record)
            != {
                "schemaVersion",
                "pid",
                "startedAt",
                "containerImageDigest",
            }
            or record["schemaVersion"] != HEALTH_SCHEMA_VERSION
            or record["containerImageDigest"] != self._image_digest
            or not isinstance(pid, int)
            or isinstance(pid, bool)
            or pid <= 0
        ):
            return False
        try:
            os.kill(pid, 0)
        except (ProcessLookupError, PermissionError):
            return False
        return True


def _training_projection() -> Mapping[str, object]:
    return {
        "profile": "qwen-7b-qlora-v1",
        "method": "qlora",
        "lora": {
            "rank": 8,
            "alpha": 16,
            "dropout": 0.05,
            "targetModules": [
                "down_proj",
                "gate_proj",
                "k_proj",
                "o_proj",
                "q_proj",
                "up_proj",
                "v_proj",
            ],
        },
        "hyperparameters": {
            "assistantOnlyLoss": True,
            "computeDtype": "bfloat16",
            "epochs": 1,
            "gradientAccumulationSteps": 16,
            "gradientCheckpointing": True,
            "learningRate": 0.0002,
            "loadIn4Bit": True,
            "maxGradNorm": 1.0,
            "maxSequenceTokens": 2048,
            "maxTokensPerJob": 20_480_000,
            "maxTotalRecords": 10_000,
            "optimizer": "paged_adamw_8bit",
            "packing": False,
            "perDeviceTrainBatchSize": 1,
            "profileSchemaVersion": "training-profile-v1",
            "quantType": "nf4",
            "scheduler": "cosine",
            "seed": 42,
            "useDoubleQuant": True,
            "warmupRatio": 0.03,
            "weightDecay": 0.0,
        },
    }


def _aws_clients(config: RuntimeConfig) -> tuple[Any, Any, Any, Any]:
    try:
        boto3 = cast(Any, importlib.import_module("boto3"))
        botocore_config = cast(Any, importlib.import_module("botocore.config"))
        client_config = botocore_config.Config(
            connect_timeout=5,
            read_timeout=30,
            retries={"mode": "standard", "total_max_attempts": 4},
        )
        session = boto3.session.Session(region_name=config.region)
        return (
            session.client("sqs", config=client_config),
            session.client("s3", config=client_config),
            session.client("autoscaling", config=client_config),
            session.client("secretsmanager", config=client_config),
        )
    except Exception:
        raise RuntimeStartupError("AWS SDK clients could not be initialized") from None


def build_worker(config: RuntimeConfig) -> TrainingWorker:
    """Compose only production adapters; no in-memory state or test fake is accepted."""
    qlora_config = QloraRuntimeConfig(
        workspace_root=config.workspace_root,
        model_cache_root=config.model_cache_root,
    )
    identity = ec2_identity_from_imdsv2()
    if identity.ami_id != config.ami_id:
        raise RuntimeStartupError("configured AMI identity differs from EC2 IMDSv2")
    sqs_client, s3_client, autoscaling_client, secrets_client = _aws_clients(config)
    clock = SystemClock()
    ids = UuidFactory()
    queue = AwsQueueAdapter(
        client=sqs_client,
        queue_url=config.queue_url,
        initial_visibility_seconds=config.visibility_timeout_seconds,
    )
    store = AwsObjectStoreAdapter(
        client=s3_client,
        bucket=config.bucket,
        kms_key_arn=config.kms_key_arn,
    )
    backend = BackendHttpAdapter(
        base_url=config.backend_base_url,
        tokens=AwsSecretsTokenProvider(
            client=secrets_client,
            secret_arn=config.callback_secret_arn,
            json_field=config.callback_secret_json_field,
        ),
        transport=UrllibHttpTransport(),
    )
    heartbeat_policy = HeartbeatPolicy(
        visibility_timeout_seconds=config.visibility_timeout_seconds,
        renew_interval_seconds=config.visibility_renew_interval_seconds,
        retry_interval_seconds=config.visibility_retry_interval_seconds,
        max_consecutive_failures=config.visibility_max_failures,
    )

    def heartbeat(receipt_handle: str) -> LeaseHeartbeat:
        return LeaseHeartbeat(
            queue=queue,
            clock=clock,
            receipt_handle=receipt_handle,
            policy=heartbeat_policy,
        )

    return TrainingWorker(
        configured_bucket=config.bucket,
        queue=queue,
        protection=AwsInstanceProtectionAdapter(
            client=autoscaling_client,
            asg_name=config.asg_name,
            instance_id=identity.instance_id,
        ),
        states=S3JobStateStore(
            client=s3_client,
            bucket=config.bucket,
            kms_key_arn=config.kms_key_arn,
        ),
        dataset_loader=DatasetLoader(
            store=store,
            validator=FrozenT0DatasetValidator(),
            configured_bucket=config.bucket,
            limits=DatasetReadLimits(
                max_raw_bytes=config.max_raw_dataset_bytes,
                max_processed_bytes=config.max_processed_dataset_bytes,
            ),
        ),
        trainer=HuggingFaceQloraTrainer(
            config=qlora_config,
            max_checkpoint_bytes=config.max_checkpoint_bytes,
        ),
        evaluation_gate=EvaluationGate(
            thresholds=EvaluationThresholds(
                max_eval_loss=config.evaluation_max_loss,
            ),
            saved_adapter=HuggingFaceSavedAdapterEvaluator(config=qlora_config),
        ),
        artifact_publisher=ArtifactPublisher(store),
        artifact_template=ArtifactBuildTemplate(
            artifact_version=config.artifact_version,
            provenance=ArtifactProvenance(
                training_code_commit=config.training_code_commit,
                container_image_digest=config.container_image_digest,
                ami_id=config.ami_id,
            ),
            dependencies=dict(EXPECTED_DISTRIBUTIONS),
            training=_training_projection(),
        ),
        callbacks=CallbackDispatcher(
            backend,
            max_attempts=config.callback_max_attempts,
        ),
        control=backend,
        checkpoint_manager=CheckpointManager(store),
        clock=clock,
        ids=ids,
        events=StructuredEventLogger(
            store=store,
            clock=clock,
            ids=ids,
            stdout=sys.stdout,
        ),
        heartbeat_factory=heartbeat,
        max_checkpoint_bytes=config.max_checkpoint_bytes,
    )


def run_runtime(
    config: RuntimeConfig,
    *,
    once: bool,
    worker_factory: Callable[[RuntimeConfig], TrainingWorker] = build_worker,
) -> WorkerResult | None:
    """Run the production worker until SIGTERM/SIGINT, or one long poll for deployment smoke."""
    run_preflight(require_linux_amd64=True, require_cuda=True)
    worker = worker_factory(config)
    health = RuntimeHealth(config)
    stopping = False

    def request_stop(signum: int, frame: FrameType | None) -> None:
        nonlocal stopping
        del signum, frame
        stopping = True

    previous_sigterm = signal.getsignal(signal.SIGTERM)
    previous_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        health.mark_ready(pid=os.getpid(), started_at=datetime.now(UTC))
        result: WorkerResult | None = None
        while not stopping:
            result = worker.poll_once(wait_seconds=20)
            if once:
                return result
        return result
    finally:
        try:
            health.clear()
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)
            signal.signal(signal.SIGINT, previous_sigint)
