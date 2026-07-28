from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import pytest

from training_worker.callbacks import CallbackHttpError
from training_worker.evaluation import (
    PeftReloadEvidence,
    WorkingLoadEvidence,
)
from training_worker.ports import (
    EventField,
    ReceivedMessage,
    TrainerInterrupted,
    TrainerOutput,
    TrainerProgress,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
T0_ROOT = REPOSITORY_ROOT / "contracts" / "t0"
JOB_BYTES = (T0_ROOT / "examples" / "training-job.json").read_bytes()
JOB_VALUE = json.loads(JOB_BYTES)
JOB_ID = JOB_VALUE["jobId"]
USER_ID = JOB_VALUE["userId"]
LORA_ID = JOB_VALUE["loraId"]
DATASET_ID = "00000000-0000-4000-8000-000000000004"


class FakeQueue:
    def __init__(self, messages: list[ReceivedMessage] | None = None) -> None:
        self.messages = list(messages or [])
        self.receive_waits: list[int] = []
        self.visibility_calls: list[tuple[str, int]] = []
        self.deleted: list[str] = []
        self.visibility_failures = 0

    def receive_one(self, *, wait_seconds: int) -> ReceivedMessage | None:
        self.receive_waits.append(wait_seconds)
        return self.messages.pop(0) if self.messages else None

    def change_visibility(self, receipt_handle: str, *, timeout_seconds: int) -> None:
        self.visibility_calls.append((receipt_handle, timeout_seconds))
        if self.visibility_failures > 0:
            self.visibility_failures -= 1
            raise RuntimeError("synthetic visibility failure")

    def delete(self, receipt_handle: str) -> None:
        self.deleted.append(receipt_handle)


class FakeProtection:
    def __init__(self) -> None:
        self.values: list[bool] = []

    def set_protected(self, protected: bool) -> None:
        self.values.append(protected)


class FakeClock:
    def __init__(self) -> None:
        self.seconds = 0.0
        self.current = datetime.fromisoformat("2026-07-27T20:00:00-04:00")

    def monotonic(self) -> float:
        return self.seconds

    def now(self) -> datetime:
        return self.current

    def advance(self, seconds: float) -> None:
        self.seconds += seconds


class FakeIds:
    def __init__(self) -> None:
        self.value = 7

    def new_uuid(self) -> str:
        result = f"00000000-0000-4000-8000-{self.value:012x}"
        self.value += 1
        return result


class FakeObjectStore:
    def __init__(self, initial: Mapping[str, bytes] | None = None) -> None:
        self.objects = dict(initial or {})
        self.operations: list[tuple[str, str]] = []

    def read_bytes(self, uri: str, *, max_bytes: int) -> bytes:
        self.operations.append(("read", uri))
        payload = self.objects[uri]
        if len(payload) > max_bytes:
            raise RuntimeError("synthetic object exceeds read limit")
        return payload

    def write_new_bytes(self, uri: str, payload: bytes) -> None:
        self.operations.append(("write", uri))
        if uri in self.objects:
            raise RuntimeError("synthetic immutable object already exists")
        self.objects[uri] = payload

    def exists(self, uri: str) -> bool:
        self.operations.append(("exists", uri))
        return uri in self.objects


class FakeEventLogger:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []
        self.flushes: list[tuple[str, str]] = []
        self.fail_emit = False
        self.fail_flush = False

    def emit(
        self,
        *,
        event: str,
        level: str,
        stage: str,
        job_id: str | None = None,
        attempt_id: str | None = None,
        training_log_prefix: str | None = None,
        fields: Mapping[str, EventField] | None = None,
    ) -> None:
        if self.fail_emit:
            raise RuntimeError("synthetic event logger failure")
        self.events.append(
            {
                "event": event,
                "level": level,
                "stage": stage,
                "jobId": job_id,
                "attemptId": attempt_id,
                "trainingLogPrefix": training_log_prefix,
                "fields": dict(fields or {}),
            }
        )

    def flush(self, *, job_id: str, attempt_id: str) -> bool:
        self.flushes.append((job_id, attempt_id))
        if self.fail_flush:
            raise RuntimeError("synthetic event flush failure")
        return True


class FakeCallbackClient:
    def __init__(self, failures: list[int] | None = None) -> None:
        self.failures = list(failures or [])
        self.calls: list[tuple[str, str, bytes]] = []

    def post(self, *, path: str, idempotency_key: str, body: bytes) -> bytes:
        self.calls.append((path, idempotency_key, body))
        if self.failures:
            raise CallbackHttpError(self.failures.pop(0))
        event = json.loads(body)
        return (
            json.dumps(
                {
                    "schemaVersion": "training-status-ack-v1",
                    "callbackId": event["callbackId"],
                    "jobId": event["jobId"],
                    "status": event["status"],
                    "disposition": "accepted",
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode()


def control_bytes(
    *,
    revision: int = 1,
    action: str = "continue",
    status: str = "running",
    **extra: object,
) -> bytes:
    value = {
        "schemaVersion": "training-control-v1",
        "jobId": JOB_ID,
        "userId": USER_ID,
        "loraId": LORA_ID,
        "revision": revision,
        "action": action,
        "status": status,
        "updatedAt": "2026-07-27T20:00:00-04:00",
        **extra,
    }
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


class FakeControlClient:
    def __init__(self, payloads: list[bytes] | None = None) -> None:
        self.payloads = list(payloads or [control_bytes()])
        self.calls: list[str] = []

    def get(self, *, job_id: str) -> bytes:
        self.calls.append(job_id)
        if len(self.payloads) > 1:
            return self.payloads.pop(0)
        return self.payloads[0]


def safetensors_bytes() -> bytes:
    header = json.dumps(
        {
            "adapter.weight": {
                "dtype": "F32",
                "shape": [1],
                "data_offsets": [0, 4],
            }
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    padding = b" " * ((8 - len(header) % 8) % 8)
    header += padding
    return len(header).to_bytes(8, "little") + header + b"\x00\x00\x00\x00"


def trainer_output() -> TrainerOutput:
    adapter_config = (
        json.dumps(
            {
                "base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
                "inference_mode": True,
                "lora_alpha": 16,
                "lora_dropout": 0.05,
                "peft_type": "LORA",
                "r": 8,
                "target_modules": [
                    "down_proj",
                    "gate_proj",
                    "k_proj",
                    "o_proj",
                    "q_proj",
                    "up_proj",
                    "v_proj",
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode()
    metrics = {"eval_loss": 0.5}
    metrics_bytes = (json.dumps(metrics, indent=2, sort_keys=True) + "\n").encode()
    return TrainerOutput(
        adapter_files={
            "adapter_config.json": adapter_config,
            "adapter_model.safetensors": safetensors_bytes(),
            "eval_metrics.json": metrics_bytes,
        },
        evaluation_summary=metrics,
    )


class FakeTrainer:
    def __init__(
        self,
        *,
        output: TrainerOutput | None = None,
        interrupt: bool = False,
        clock: FakeClock | None = None,
    ) -> None:
        self.output = output or trainer_output()
        self.interrupt = interrupt
        self.clock = clock
        self.calls: list[tuple[bytes, bytes | None]] = []

    def train(
        self,
        *,
        dataset_bytes: bytes,
        resume_checkpoint: bytes | None,
        safe_point: Callable[[], None],
        progress: Callable[[TrainerProgress], None],
    ) -> TrainerOutput:
        self.calls.append((dataset_bytes, resume_checkpoint))
        if self.clock is not None:
            self.clock.advance(6)
        safe_point()
        progress(
            TrainerProgress(
                global_step=1,
                epoch=1.0,
                loss=0.5,
                learning_rate=0.0002,
                grad_norm=0.75,
                gpu_memory_allocated_bytes=1_024,
                gpu_memory_reserved_bytes=2_048,
            )
        )
        if self.interrupt:
            self.interrupt = False
            raise TrainerInterrupted(step=12, checkpoint_bytes=b"synthetic-checkpoint")
        return self.output


class FakeSavedAdapterEvaluator:
    def __init__(self, evidence: PeftReloadEvidence | None = None) -> None:
        self.evidence = evidence or PeftReloadEvidence(
            eval_loss=0.5,
            smoke_responses=("synthetic PEFT reload response",),
        )
        self.calls: list[tuple[Mapping[str, bytes], bytes]] = []

    def reload_and_evaluate(
        self,
        *,
        adapter_files: Mapping[str, bytes],
        eval_dataset_bytes: bytes,
    ) -> PeftReloadEvidence:
        self.calls.append((adapter_files, eval_dataset_bytes))
        return self.evidence


class FakeWorkingCompatibility:
    def __init__(self, evidence: WorkingLoadEvidence | None = None) -> None:
        self.evidence = evidence or WorkingLoadEvidence(
            model_id="qwen-7b",
            model_repo="Qwen/Qwen2.5-7B-Instruct",
            model_revision="a09a35458c702b33eeacc393d103063234e8bc28",
            adapter_loaded=True,
            response="synthetic Working response",
        )
        self.calls: list[Mapping[str, bytes]] = []

    def load_chat_unload(
        self,
        *,
        adapter_files: Mapping[str, bytes],
    ) -> WorkingLoadEvidence:
        self.calls.append(adapter_files)
        return self.evidence


@pytest.fixture
def job_message_bytes() -> bytes:
    return JOB_BYTES


@pytest.fixture
def object_store_with_dataset() -> FakeObjectStore:
    prefix = f"s3://contract-fixture/datasets/{USER_ID}/{DATASET_ID}/"
    dataset_root = T0_ROOT / "examples" / "dataset"
    return FakeObjectStore(
        {
            f"{prefix}raw.jsonl": (dataset_root / "raw.jsonl").read_bytes(),
            f"{prefix}processed.jsonl": (dataset_root / "processed.jsonl").read_bytes(),
            f"{prefix}dataset_manifest.json": (dataset_root / "dataset_manifest.json").read_bytes(),
        }
    )


@pytest.fixture
def training_projection() -> dict[str, Any]:
    return cast(
        dict[str, Any],
        json.loads((T0_ROOT / "examples" / "profile" / "artifact-training.json").read_text()),
    )
