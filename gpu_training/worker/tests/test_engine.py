from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from conftest import (
    JOB_BYTES,
    JOB_ID,
    FakeCallbackClient,
    FakeClock,
    FakeControlClient,
    FakeEventLogger,
    FakeIds,
    FakeObjectStore,
    FakeProtection,
    FakeQueue,
    FakeSavedAdapterEvaluator,
    FakeTrainer,
    FakeWorkingCompatibility,
    control_bytes,
)

from training_worker.artifact import (
    ArtifactProvenance,
    ArtifactPublisher,
)
from training_worker.callbacks import CallbackDispatcher, CallbackHttpError
from training_worker.checkpoint import CheckpointManager
from training_worker.dataset import (
    DatasetLoader,
    DatasetReadLimits,
    FrozenT0DatasetValidator,
)
from training_worker.engine import (
    ArtifactBuildTemplate,
    TrainingWorker,
    WorkerOutcome,
)
from training_worker.evaluation import EvaluationGate, EvaluationThresholds, PeftReloadEvidence
from training_worker.heartbeat import (
    HeartbeatPolicy,
    LeaseHeartbeat,
)
from training_worker.ports import ReceivedMessage
from training_worker.state import InMemoryJobStateStore, JobPhase

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
T0_ROOT = REPOSITORY_ROOT / "contracts" / "t0"
sys.path.insert(0, str(T0_ROOT))


@dataclass(slots=True)
class Harness:
    worker: TrainingWorker
    queue: FakeQueue
    protection: FakeProtection
    store: FakeObjectStore
    states: InMemoryJobStateStore
    trainer: FakeTrainer
    callback_client: FakeCallbackClient
    control: FakeControlClient
    clock: FakeClock
    events: FakeEventLogger


def _message(receipt: str = "receipt-1", body: bytes = JOB_BYTES) -> ReceivedMessage:
    return ReceivedMessage(message_id=f"message-{receipt}", receipt_handle=receipt, body=body)


def _harness(
    *,
    store: FakeObjectStore,
    training_projection: dict[str, Any],
    states: InMemoryJobStateStore | None = None,
    queue: FakeQueue | None = None,
    trainer: FakeTrainer | None = None,
    callback_client: FakeCallbackClient | None = None,
    control: FakeControlClient | None = None,
    clock: FakeClock | None = None,
    saved_adapter: FakeSavedAdapterEvaluator | None = None,
    events: FakeEventLogger | None = None,
    max_heartbeat_failures: int = 2,
) -> Harness:
    actual_queue = queue or FakeQueue()
    actual_clock = clock or FakeClock()
    actual_trainer = trainer or FakeTrainer()
    actual_callbacks = callback_client or FakeCallbackClient()
    actual_control = control or FakeControlClient()
    actual_states = states or InMemoryJobStateStore()
    actual_events = events or FakeEventLogger()
    protection = FakeProtection()

    def heartbeat(receipt_handle: str) -> LeaseHeartbeat:
        return LeaseHeartbeat(
            queue=actual_queue,
            clock=actual_clock,
            receipt_handle=receipt_handle,
            policy=HeartbeatPolicy(
                visibility_timeout_seconds=30,
                renew_interval_seconds=5,
                retry_interval_seconds=1,
                max_consecutive_failures=max_heartbeat_failures,
            ),
        )

    worker = TrainingWorker(
        configured_bucket="contract-fixture",
        queue=actual_queue,
        protection=protection,
        states=actual_states,
        dataset_loader=DatasetLoader(
            store=store,
            validator=FrozenT0DatasetValidator(),
            configured_bucket="contract-fixture",
            limits=DatasetReadLimits(
                max_raw_bytes=2_000_000,
                max_processed_bytes=4_000_000,
            ),
        ),
        trainer=actual_trainer,
        evaluation_gate=EvaluationGate(
            thresholds=EvaluationThresholds(max_eval_loss=1.0),
            saved_adapter=saved_adapter or FakeSavedAdapterEvaluator(),
            working=FakeWorkingCompatibility(),
        ),
        artifact_publisher=ArtifactPublisher(store),
        artifact_template=ArtifactBuildTemplate(
            artifact_version="fixture-artifact-v1",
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
        ),
        callbacks=CallbackDispatcher(actual_callbacks, max_attempts=1),
        control=actual_control,
        checkpoint_manager=CheckpointManager(store),
        clock=actual_clock,
        ids=FakeIds(),
        events=actual_events,
        heartbeat_factory=heartbeat,
        max_checkpoint_bytes=2_000_000,
    )
    return Harness(
        worker=worker,
        queue=actual_queue,
        protection=protection,
        store=store,
        states=actual_states,
        trainer=actual_trainer,
        callback_client=actual_callbacks,
        control=actual_control,
        clock=actual_clock,
        events=actual_events,
    )


def _callback_statuses(client: FakeCallbackClient) -> list[str]:
    return [str(json.loads(call[2])["status"]) for call in client.calls]


def test_success_orders_ready_callback_state_and_message_resolution(
    object_store_with_dataset: FakeObjectStore,
    training_projection: dict[str, Any],
) -> None:
    harness = _harness(
        store=object_store_with_dataset,
        training_projection=training_projection,
    )

    result = harness.worker.process(_message())

    assert result.outcome is WorkerOutcome.RESOLVED
    assert harness.protection.values == [True, False]
    assert _callback_statuses(harness.callback_client) == ["running", "succeeded"]
    assert harness.queue.deleted == ["receipt-1"]
    state = harness.states.get(JOB_ID)
    assert state is not None
    assert state.phase is JobPhase.RESOLVED
    assert state.callback_acknowledged is True
    assert state.artifact is not None
    ready_writes = [
        uri
        for operation, uri in harness.store.operations
        if operation == "write" and uri.endswith("/READY")
    ]
    assert ready_writes == [f"{state.artifact.uri}READY"]
    event_names = [str(event["event"]) for event in harness.events.events]
    assert event_names.index("dataset.validated") < event_names.index("training.started")
    assert event_names.index("training.progress") < event_names.index("evaluation.started")
    assert event_names.index("evaluation.passed") < event_names.index("artifact.published")
    assert event_names.index("callback.acknowledged") < event_names.index("message.deleted")
    assert harness.events.flushes


def test_event_logger_failure_never_changes_successful_job_resolution(
    object_store_with_dataset: FakeObjectStore,
    training_projection: dict[str, Any],
) -> None:
    events = FakeEventLogger()
    events.fail_emit = True
    events.fail_flush = True
    harness = _harness(
        store=object_store_with_dataset,
        training_projection=training_projection,
        events=events,
    )

    result = harness.worker.process(_message())

    assert result.outcome is WorkerOutcome.RESOLVED
    assert harness.queue.deleted == ["receipt-1"]
    assert _callback_statuses(harness.callback_client) == ["running", "succeeded"]


def test_resolved_duplicate_replays_exact_terminal_callback_without_retraining(
    object_store_with_dataset: FakeObjectStore,
    training_projection: dict[str, Any],
) -> None:
    harness = _harness(
        store=object_store_with_dataset,
        training_projection=training_projection,
    )
    first = harness.worker.process(_message())
    terminal_call = harness.callback_client.calls[-1]

    duplicate = harness.worker.process(_message("receipt-2"))

    assert first.outcome is WorkerOutcome.RESOLVED
    assert duplicate.outcome is WorkerOutcome.DUPLICATE_RESOLVED
    assert len(harness.trainer.calls) == 1
    assert harness.callback_client.calls[-1] == terminal_call
    assert harness.queue.deleted == ["receipt-1", "receipt-2"]


def test_invalid_job_never_acquires_protection_or_starts_expensive_work(
    object_store_with_dataset: FakeObjectStore,
    training_projection: dict[str, Any],
) -> None:
    harness = _harness(
        store=object_store_with_dataset,
        training_projection=training_projection,
    )

    result = harness.worker.process(_message(body=b'{"schemaVersion":"unknown"}'))

    assert result.outcome is WorkerOutcome.INVALID_JOB
    assert harness.protection.values == []
    assert harness.trainer.calls == []
    assert harness.callback_client.calls == []
    assert harness.queue.deleted == []


def test_terminal_callback_failure_persists_exact_bytes_and_defers_delete(
    object_store_with_dataset: FakeObjectStore,
    training_projection: dict[str, Any],
) -> None:
    class TerminalFailingClient(FakeCallbackClient):
        def __init__(self) -> None:
            super().__init__()
            self.failed = False

        def post(self, *, path: str, idempotency_key: str, body: bytes) -> bytes:
            status = json.loads(body)["status"]
            if status == "succeeded" and not self.failed:
                self.calls.append((path, idempotency_key, body))
                self.failed = True
                raise CallbackHttpError(503)
            return super().post(
                path=path,
                idempotency_key=idempotency_key,
                body=body,
            )

    client = TerminalFailingClient()
    harness = _harness(
        store=object_store_with_dataset,
        training_projection=training_projection,
        callback_client=client,
    )

    first = harness.worker.process(_message())
    state = harness.states.get(JOB_ID)
    assert state is not None
    assert first.outcome is WorkerOutcome.RETRYABLE_EXIT
    assert state.phase is JobPhase.CALLBACK_PENDING
    assert harness.queue.deleted == []
    failed_exact_call = client.calls[-1]

    second = harness.worker.process(_message("receipt-2"))

    assert second.outcome is WorkerOutcome.RESOLVED
    assert client.calls[-1] == failed_exact_call
    assert harness.queue.deleted == ["receipt-2"]
    assert len(harness.trainer.calls) == 1


def test_delete_crash_after_ack_replays_persisted_terminal_callback(
    object_store_with_dataset: FakeObjectStore,
    training_projection: dict[str, Any],
) -> None:
    class DeleteOnceQueue(FakeQueue):
        def __init__(self) -> None:
            super().__init__()
            self.delete_attempts = 0

        def delete(self, receipt_handle: str) -> None:
            self.delete_attempts += 1
            if self.delete_attempts == 1:
                raise RuntimeError("synthetic delete crash")
            super().delete(receipt_handle)

    queue = DeleteOnceQueue()
    harness = _harness(
        store=object_store_with_dataset,
        training_projection=training_projection,
        queue=queue,
    )

    first = harness.worker.process(_message())
    state = harness.states.get(JOB_ID)
    assert state is not None
    assert first.outcome is WorkerOutcome.RETRYABLE_EXIT
    assert state.phase is JobPhase.RESOLVED
    terminal_call = harness.callback_client.calls[-1]

    replay = harness.worker.process(_message("receipt-2"))

    assert replay.outcome is WorkerOutcome.DUPLICATE_RESOLVED
    assert harness.callback_client.calls[-1] == terminal_call
    assert queue.deleted == ["receipt-2"]
    assert len(harness.trainer.calls) == 1


def test_interruption_commits_checkpoint_and_redelivery_resumes_exact_bytes(
    object_store_with_dataset: FakeObjectStore,
    training_projection: dict[str, Any],
) -> None:
    trainer = FakeTrainer(interrupt=True)
    harness = _harness(
        store=object_store_with_dataset,
        training_projection=training_projection,
        trainer=trainer,
    )

    interrupted = harness.worker.process(_message())
    state = harness.states.get(JOB_ID)
    assert state is not None
    assert interrupted.outcome is WorkerOutcome.RETRYABLE_EXIT
    assert state.phase is JobPhase.CHECKPOINTED
    assert state.checkpoint_manifest_uri is not None
    assert harness.queue.deleted == []

    resumed = harness.worker.process(_message("receipt-2"))

    assert resumed.outcome is WorkerOutcome.RESOLVED
    assert trainer.calls == [
        (trainer.calls[0][0], None),
        (trainer.calls[0][0], b"synthetic-checkpoint"),
    ]
    assert harness.queue.deleted == ["receipt-2"]


def test_control_revision_is_monotonic_across_checkpoint_redelivery(
    object_store_with_dataset: FakeObjectStore,
    training_projection: dict[str, Any],
) -> None:
    trainer = FakeTrainer(interrupt=True)
    control = FakeControlClient(payloads=[control_bytes(revision=5)])
    harness = _harness(
        store=object_store_with_dataset,
        training_projection=training_projection,
        trainer=trainer,
        control=control,
    )
    assert harness.worker.process(_message()).outcome is WorkerOutcome.RETRYABLE_EXIT
    state = harness.states.get(JOB_ID)
    assert state is not None
    assert state.phase is JobPhase.CHECKPOINTED
    assert state.control_body == control_bytes(revision=5)

    control.payloads = [control_bytes(revision=4)]
    result = harness.worker.process(_message("receipt-2"))

    assert result.outcome is WorkerOutcome.RESOLVED
    assert len(trainer.calls) == 1
    failed = json.loads(harness.callback_client.calls[-1][2])
    assert failed["status"] == "failed"
    assert failed["errorCode"] == "CANCEL_CHECK_FAILED"
    assert harness.queue.deleted == ["receipt-2"]


def test_in_training_safe_point_observes_cancel_before_output(
    object_store_with_dataset: FakeObjectStore,
    training_projection: dict[str, Any],
) -> None:
    control = FakeControlClient(
        payloads=[
            control_bytes(),
            control_bytes(),
            control_bytes(),
            control_bytes(
                revision=2,
                action="cancel",
                cancelReason="administrative",
                cancelRequestedAt="2026-07-27T20:00:00-04:00",
            ),
        ]
    )
    harness = _harness(
        store=object_store_with_dataset,
        training_projection=training_projection,
        control=control,
    )

    result = harness.worker.process(_message())

    assert result.outcome is WorkerOutcome.RESOLVED
    assert len(harness.trainer.calls) == 1
    assert not any(uri.endswith("/READY") for uri in harness.store.objects)
    canceled = json.loads(harness.callback_client.calls[-1][2])
    assert canceled["status"] == "canceled"
    assert canceled["cancelReason"] == "administrative"


def test_cancel_at_publication_guard_never_writes_ready(
    object_store_with_dataset: FakeObjectStore,
    training_projection: dict[str, Any],
) -> None:
    control = FakeControlClient(
        payloads=[
            control_bytes(),
            control_bytes(),
            control_bytes(),
            control_bytes(),
            control_bytes(),
            control_bytes(),
            control_bytes(
                revision=2,
                action="cancel",
                cancelReason="user_requested",
                cancelRequestedAt="2026-07-27T20:00:00-04:00",
            ),
        ]
    )
    harness = _harness(
        store=object_store_with_dataset,
        training_projection=training_projection,
        control=control,
    )

    result = harness.worker.process(_message())

    assert result.outcome is WorkerOutcome.RESOLVED
    assert _callback_statuses(harness.callback_client)[-1] == "canceled"
    assert not any(uri.endswith("/READY") for uri in harness.store.objects)
    assert harness.queue.deleted == ["receipt-1"]


def test_authoritative_terminal_resolves_stale_queue_message_without_callback(
    object_store_with_dataset: FakeObjectStore,
    training_projection: dict[str, Any],
) -> None:
    terminal_event_id = "00000000-0000-4000-8000-000000000088"
    control = FakeControlClient(
        payloads=[
            control_bytes(
                revision=9,
                action="terminal",
                status="succeeded",
                terminalEventId=terminal_event_id,
            )
        ]
    )
    harness = _harness(
        store=object_store_with_dataset,
        training_projection=training_projection,
        control=control,
    )

    result = harness.worker.process(_message())

    assert result.outcome is WorkerOutcome.DUPLICATE_RESOLVED
    assert harness.trainer.calls == []
    assert harness.callback_client.calls == []
    assert harness.queue.deleted == ["receipt-1"]
    state = harness.states.get(JOB_ID)
    assert state is not None
    assert state.phase is JobPhase.EXTERNALLY_RESOLVED
    assert state.terminal_detail == terminal_event_id

    replay = harness.worker.process(_message("receipt-2"))
    assert replay.outcome is WorkerOutcome.DUPLICATE_RESOLVED
    assert harness.queue.deleted == ["receipt-1", "receipt-2"]


def test_repeated_visibility_failure_blocks_ready_success_callback_and_delete(
    object_store_with_dataset: FakeObjectStore,
    training_projection: dict[str, Any],
) -> None:
    clock = FakeClock()
    trainer = FakeTrainer(clock=clock)
    queue = FakeQueue()
    queue.visibility_failures = 1
    harness = _harness(
        store=object_store_with_dataset,
        training_projection=training_projection,
        trainer=trainer,
        queue=queue,
        clock=clock,
        max_heartbeat_failures=1,
    )

    result = harness.worker.process(_message())

    assert result.outcome is WorkerOutcome.RETRYABLE_EXIT
    assert not any(uri.endswith("/READY") for uri in harness.store.objects)
    assert "succeeded" not in _callback_statuses(harness.callback_client)
    assert harness.queue.deleted == []
    state = harness.states.get(JOB_ID)
    assert state is not None
    assert state.phase is JobPhase.FAILED
    assert state.lease_valid is False


def test_invalid_dataset_returns_failed_callback_without_starting_trainer(
    object_store_with_dataset: FakeObjectStore,
    training_projection: dict[str, Any],
) -> None:
    processed_uri = json.loads(JOB_BYTES)["datasetS3Uri"]
    object_store_with_dataset.objects[processed_uri] += b"tamper"
    harness = _harness(
        store=object_store_with_dataset,
        training_projection=training_projection,
    )

    result = harness.worker.process(_message())

    assert result.outcome is WorkerOutcome.RESOLVED
    assert harness.trainer.calls == []
    assert _callback_statuses(harness.callback_client) == ["running", "failed"]
    failed = json.loads(harness.callback_client.calls[-1][2])
    assert failed["errorCode"] == "INVALID_DATASET"
    assert failed["retryable"] is False
    assert harness.queue.deleted == ["receipt-1"]


def test_failed_saved_adapter_evaluation_never_publishes_ready(
    object_store_with_dataset: FakeObjectStore,
    training_projection: dict[str, Any],
) -> None:
    harness = _harness(
        store=object_store_with_dataset,
        training_projection=training_projection,
        saved_adapter=FakeSavedAdapterEvaluator(
            PeftReloadEvidence(
                eval_loss=float("nan"),
                smoke_responses=("synthetic response",),
            )
        ),
    )

    result = harness.worker.process(_message())

    assert result.outcome is WorkerOutcome.RESOLVED
    assert not any(uri.endswith("/READY") for uri in harness.store.objects)
    failed = json.loads(harness.callback_client.calls[-1][2])
    assert failed["status"] == "failed"
    assert failed["errorCode"] == "EVALUATION_FAILED"
    assert failed["retryable"] is False
    assert harness.queue.deleted == ["receipt-1"]
