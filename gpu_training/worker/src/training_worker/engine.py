"""One-message local worker orchestration with fail-closed ordering."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, cast

from training_worker.artifact import (
    ArtifactBuild,
    ArtifactProvenance,
    ArtifactPublicationError,
    ArtifactPublisher,
)
from training_worker.callbacks import (
    CallbackDispatcher,
    CallbackEvent,
    build_callback,
)
from training_worker.checkpoint import CheckpointIdentity, CheckpointManager
from training_worker.contracts import JobContractError, JobMessage, parse_job_message
from training_worker.control import ControlCheckError, ControlSnapshot, ControlTracker
from training_worker.dataset import DatasetLoader, DatasetValidationError
from training_worker.evaluation import EvaluationGate, EvaluationGateError
from training_worker.heartbeat import HeartbeatStatus, LeaseHeartbeat
from training_worker.ports import (
    ClockPort,
    ControlClientPort,
    EventField,
    EventLoggerPort,
    IdFactoryPort,
    InstanceProtectionPort,
    QueuePort,
    ReceivedMessage,
    TrainerFailed,
    TrainerInterrupted,
    TrainerPort,
    TrainerProgress,
)
from training_worker.state import (
    ArtifactIdentity,
    JobPhase,
    JobState,
    JobStateStore,
    StateConflict,
    transition,
)


class WorkerOutcome(StrEnum):
    EMPTY = "empty"
    INVALID_JOB = "invalid-job"
    RETRYABLE_EXIT = "retryable-exit"
    RESOLVED = "resolved"
    DUPLICATE_RESOLVED = "duplicate-resolved"


@dataclass(frozen=True, slots=True)
class WorkerResult:
    outcome: WorkerOutcome
    job_id: str | None


@dataclass(frozen=True, slots=True)
class ArtifactBuildTemplate:
    artifact_version: str
    provenance: ArtifactProvenance
    dependencies: Mapping[str, str]
    training: Mapping[str, object]


class _OwnershipLost(RuntimeError):
    pass


class _Canceled(RuntimeError):
    def __init__(self, snapshot: ControlSnapshot) -> None:
        assert snapshot.cancel_reason is not None
        self.snapshot = snapshot
        self.reason = snapshot.cancel_reason
        super().__init__("authoritative control requested cancellation")


class _TerminalObserved(RuntimeError):
    def __init__(self, snapshot: ControlSnapshot) -> None:
        assert snapshot.terminal_event_id is not None
        self.snapshot = snapshot
        super().__init__("authoritative control is already terminal")


class TrainingWorker:
    """Process at most one message and never broaden external authority."""

    def __init__(
        self,
        *,
        configured_bucket: str,
        queue: QueuePort,
        protection: InstanceProtectionPort,
        states: JobStateStore,
        dataset_loader: DatasetLoader,
        trainer: TrainerPort,
        evaluation_gate: EvaluationGate,
        artifact_publisher: ArtifactPublisher,
        artifact_template: ArtifactBuildTemplate,
        callbacks: CallbackDispatcher,
        control: ControlClientPort,
        checkpoint_manager: CheckpointManager,
        clock: ClockPort,
        ids: IdFactoryPort,
        events: EventLoggerPort,
        heartbeat_factory: Callable[[str], LeaseHeartbeat],
        max_checkpoint_bytes: int,
    ) -> None:
        self._configured_bucket = configured_bucket
        self._queue = queue
        self._protection = protection
        self._states = states
        self._dataset_loader = dataset_loader
        self._trainer = trainer
        self._evaluation_gate = evaluation_gate
        self._artifact_publisher = artifact_publisher
        self._artifact_template = artifact_template
        self._callbacks = callbacks
        self._control = control
        self._checkpoint_manager = checkpoint_manager
        self._clock = clock
        self._ids = ids
        self._events = events
        self._heartbeat_factory = heartbeat_factory
        if (
            not isinstance(max_checkpoint_bytes, int)
            or isinstance(max_checkpoint_bytes, bool)
            or max_checkpoint_bytes <= 0
        ):
            raise ValueError("max_checkpoint_bytes must be a positive integer")
        self._max_checkpoint_bytes = max_checkpoint_bytes

    def poll_once(self, *, wait_seconds: int = 20) -> WorkerResult:
        if not 1 <= wait_seconds <= 20:
            raise ValueError("wait_seconds must be between 1 and 20")
        message = self._queue.receive_one(wait_seconds=wait_seconds)
        if message is None:
            return WorkerResult(WorkerOutcome.EMPTY, None)
        return self.process(message)

    def process(self, message: ReceivedMessage) -> WorkerResult:
        try:
            job = parse_job_message(message.body, self._configured_bucket)
        except JobContractError:
            self._emit_event(
                event="message.invalid",
                level="warning",
                stage="validating",
                fields={"reasonCode": "INVALID_JOB_CONTRACT"},
            )
            return WorkerResult(WorkerOutcome.INVALID_JOB, None)
        attempt_id = self._ids.new_uuid()
        try:
            state, created = self._states.acquire(job, attempt_id=attempt_id)
        except StateConflict:
            self._emit_event(
                event="ownership.conflict",
                level="warning",
                stage="ownership",
                fields={"reasonCode": "STATE_CONFLICT", "retryable": True},
            )
            return WorkerResult(WorkerOutcome.RETRYABLE_EXIT, job.job_id)

        self._emit_event(
            event="job.owned",
            level="info",
            stage="ownership",
            job=job,
            state=state,
            fields={"created": created, "duplicate": not created},
        )
        self._protection.set_protected(True)
        self._emit_event(
            event="protection.enabled",
            level="info",
            stage="ownership",
            job=job,
            state=state,
        )
        try:
            if not created and state.phase is JobPhase.RESOLVED:
                self._replay_callback(job, state)
                self._queue.delete(message.receipt_handle)
                self._emit_event(
                    event="job.duplicate_resolved",
                    level="info",
                    stage="resolving",
                    job=job,
                    state=state,
                    fields={"outcome": "resolved"},
                )
                self._flush_events(job, state)
                return WorkerResult(WorkerOutcome.DUPLICATE_RESOLVED, job.job_id)
            if not created and state.phase is JobPhase.EXTERNALLY_RESOLVED:
                self._queue.delete(message.receipt_handle)
                self._emit_event(
                    event="job.duplicate_resolved",
                    level="info",
                    stage="resolving",
                    job=job,
                    state=state,
                    fields={"outcome": "externally-resolved"},
                )
                self._flush_events(job, state)
                return WorkerResult(WorkerOutcome.DUPLICATE_RESOLVED, job.job_id)
            if not created and state.phase is JobPhase.CALLBACK_PENDING:
                return self._finish_pending_callback(job, state, message)
            if not created and state.phase in {
                JobPhase.PUBLISHED,
                JobPhase.FAILED,
                JobPhase.CANCELED,
            }:
                return self._restore_terminal_callback(job, state, message)

            heartbeat = self._heartbeat_factory(message.receipt_handle)
            tracker = ControlTracker(job, initial_payload=state.control_body)

            try:
                state = self._resume_or_start(job, state, heartbeat, tracker)
                state, _ = self._guard(job, state, heartbeat, tracker)
                dataset = self._dataset_loader.load(job)
                self._emit_event(
                    event="dataset.validated",
                    level="info",
                    stage="dataset",
                    job=job,
                    state=state,
                    fields={
                        "recordCount": dataset.record_count,
                        "datasetVersion": dataset.dataset_version,
                        "syntheticFixture": dataset.synthetic_fixture,
                    },
                )
                self._flush_events(job, state)
                state, _ = self._guard(job, state, heartbeat, tracker)
                resume_bytes = self._resume_checkpoint(state, job)
                self._emit_event(
                    event="training.started",
                    level="info",
                    stage="training",
                    job=job,
                    state=state,
                    fields={"resumed": resume_bytes is not None},
                )

                def safe_point() -> None:
                    nonlocal state
                    state, _ = self._guard(job, state, heartbeat, tracker)

                def training_progress(update: TrainerProgress) -> None:
                    fields: dict[str, EventField] = {"globalStep": update.global_step}
                    for key, value in {
                        "epoch": update.epoch,
                        "loss": update.loss,
                        "learningRate": update.learning_rate,
                        "gradNorm": update.grad_norm,
                        "gpuMemoryAllocatedBytes": update.gpu_memory_allocated_bytes,
                        "gpuMemoryReservedBytes": update.gpu_memory_reserved_bytes,
                    }.items():
                        if value is not None:
                            fields[key] = value
                    self._emit_event(
                        event="training.progress",
                        level="info",
                        stage="training",
                        job=job,
                        state=state,
                        fields=fields,
                    )

                try:
                    output = self._trainer.train(
                        dataset_bytes=dataset.processed_bytes,
                        resume_checkpoint=resume_bytes,
                        safe_point=safe_point,
                        progress=training_progress,
                    )
                except (
                    TrainerInterrupted,
                    _Canceled,
                    _TerminalObserved,
                    _OwnershipLost,
                    ControlCheckError,
                ):
                    raise
                except Exception:
                    raise TrainerFailed("trainer execution failed") from None
                self._emit_event(
                    event="training.completed",
                    level="info",
                    stage="training",
                    job=job,
                    state=state,
                    fields=self._evaluation_fields(output.evaluation_summary),
                )
                state, _ = self._guard(job, state, heartbeat, tracker)
                self._emit_event(
                    event="evaluation.started",
                    level="info",
                    stage="evaluating",
                    job=job,
                    state=state,
                )
                output = self._evaluation_gate.evaluate(
                    output=output,
                    eval_dataset_bytes=dataset.processed_bytes,
                )
                self._emit_event(
                    event="evaluation.passed",
                    level="info",
                    stage="evaluating",
                    job=job,
                    state=state,
                    fields=self._evaluation_fields(output.evaluation_summary),
                )
                state, _ = self._guard(job, state, heartbeat, tracker)

                artifact = self._artifact_publisher.publish(
                    job=job,
                    output=output,
                    build=ArtifactBuild(
                        artifact_version=self._artifact_template.artifact_version,
                        dataset_sha256=dataset.processed_sha256,
                        provenance=self._artifact_template.provenance,
                        dependencies=self._artifact_template.dependencies,
                        training=self._artifact_template.training,
                        created_at=self._clock.now(),
                    ),
                    commit_guard=safe_point,
                )
                state = self._save_transition(
                    state,
                    JobPhase.PUBLISHED,
                    artifact=artifact,
                )
                self._emit_event(
                    event="artifact.published",
                    level="info",
                    stage="publishing",
                    job=job,
                    state=state,
                    fields={
                        "artifactVersion": artifact.version,
                        "artifactSha256": artifact.sha256,
                    },
                )
                self._flush_events(job, state)
                return self._terminal(
                    job=job,
                    state=state,
                    message=message,
                    status="succeeded",
                    artifact=artifact,
                )
            except TrainerInterrupted as interrupted:
                self._emit_event(
                    event="training.interrupted",
                    level="warning",
                    stage="training",
                    job=job,
                    state=state,
                    fields={"checkpointStep": interrupted.step, "retryable": True},
                )
                checkpoint = self._checkpoint_manager.save(
                    prefix=job.checkpoint_prefix,
                    job_id=job.job_id,
                    attempt_id=state.attempt_id,
                    step=interrupted.step,
                    payload=interrupted.checkpoint_bytes,
                    created_at=self._clock.now(),
                )
                state = self._save_transition(
                    state,
                    JobPhase.CHECKPOINTED,
                    checkpoint_manifest_uri=checkpoint.manifest_uri,
                    checkpoint_payload_uri=checkpoint.payload_uri,
                    checkpoint_sha256=checkpoint.payload_sha256,
                    checkpoint_step=checkpoint.step,
                )
                self._emit_event(
                    event="checkpoint.committed",
                    level="info",
                    stage="checkpoint",
                    job=job,
                    state=state,
                    fields={
                        "checkpointStep": checkpoint.step,
                        "checkpointSha256": checkpoint.payload_sha256,
                    },
                )
                self._flush_events(job, state)
                return WorkerResult(WorkerOutcome.RETRYABLE_EXIT, job.job_id)
            except _Canceled as canceled:
                state = self._save_transition(
                    state,
                    JobPhase.CANCELED,
                    control_body=canceled.snapshot.exact_bytes,
                    terminal_status="canceled",
                    terminal_detail=canceled.reason,
                )
                self._emit_event(
                    event="job.canceled",
                    level="warning",
                    stage="resolving",
                    job=job,
                    state=state,
                    fields={"reasonCode": canceled.reason},
                )
                return self._terminal(
                    job=job,
                    state=state,
                    message=message,
                    status="canceled",
                    cancel_reason=canceled.reason,
                )
            except _TerminalObserved as terminal:
                state = self._save_transition(
                    state,
                    JobPhase.EXTERNALLY_RESOLVED,
                    control_body=terminal.snapshot.exact_bytes,
                    terminal_status=terminal.snapshot.status,
                    terminal_detail=terminal.snapshot.terminal_event_id,
                )
                self._queue.delete(message.receipt_handle)
                self._emit_event(
                    event="job.duplicate_resolved",
                    level="info",
                    stage="resolving",
                    job=job,
                    state=state,
                    fields={"outcome": "externally-resolved"},
                )
                self._flush_events(job, state)
                return WorkerResult(WorkerOutcome.DUPLICATE_RESOLVED, job.job_id)
            except _OwnershipLost:
                state = self._save_transition(
                    state,
                    JobPhase.FAILED,
                    lease_valid=False,
                    terminal_status="failed",
                    terminal_detail="OWNERSHIP_LOST",
                )
                self._emit_event(
                    event="job.retryable_exit",
                    level="error",
                    stage="ownership",
                    job=job,
                    state=state,
                    fields={"reasonCode": "OWNERSHIP_LOST", "retryable": True},
                )
                self._flush_events(job, state)
                return WorkerResult(WorkerOutcome.RETRYABLE_EXIT, job.job_id)
            except ControlCheckError:
                state = self._save_transition(
                    state,
                    JobPhase.FAILED,
                    terminal_status="failed",
                    terminal_detail="CANCEL_CHECK_FAILED",
                )
                self._emit_failure(job, state, "CANCEL_CHECK_FAILED", retryable=True)
                return self._terminal(
                    job=job,
                    state=state,
                    message=message,
                    status="failed",
                    error_code="CANCEL_CHECK_FAILED",
                    error_message="Authoritative control check failed.",
                    retryable=True,
                )
            except DatasetValidationError:
                state = self._save_transition(
                    state,
                    JobPhase.FAILED,
                    terminal_status="failed",
                    terminal_detail="INVALID_DATASET",
                )
                self._emit_failure(job, state, "INVALID_DATASET", retryable=False)
                return self._terminal(
                    job=job,
                    state=state,
                    message=message,
                    status="failed",
                    error_code="INVALID_DATASET",
                    error_message="Dataset failed validation.",
                    retryable=False,
                )
            except TrainerFailed:
                error_code = "TRAINING_FAILED"
                state = self._save_transition(
                    state,
                    JobPhase.FAILED,
                    terminal_status="failed",
                    terminal_detail=error_code,
                )
                self._emit_failure(job, state, error_code, retryable=True)
                return self._terminal(
                    job=job,
                    state=state,
                    message=message,
                    status="failed",
                    error_code=error_code,
                    error_message="Training worker stage failed.",
                    retryable=True,
                )
            except EvaluationGateError:
                state = self._save_transition(
                    state,
                    JobPhase.FAILED,
                    terminal_status="failed",
                    terminal_detail="EVALUATION_FAILED",
                )
                self._emit_failure(job, state, "EVALUATION_FAILED", retryable=False)
                return self._terminal(
                    job=job,
                    state=state,
                    message=message,
                    status="failed",
                    error_code="EVALUATION_FAILED",
                    error_message="Saved-adapter evaluation gate failed.",
                    retryable=False,
                )
            except ArtifactPublicationError:
                state = self._save_transition(
                    state,
                    JobPhase.FAILED,
                    terminal_status="failed",
                    terminal_detail="ARTIFACT_PUBLICATION_FAILED",
                )
                self._emit_failure(
                    job,
                    state,
                    "ARTIFACT_PUBLICATION_FAILED",
                    retryable=True,
                )
                return self._terminal(
                    job=job,
                    state=state,
                    message=message,
                    status="failed",
                    error_code="ARTIFACT_PUBLICATION_FAILED",
                    error_message="Artifact publication failed.",
                    retryable=True,
                )
        except Exception:
            self._emit_event(
                event="job.retryable_exit",
                level="error",
                stage="resolving",
                job=job,
                state=state,
                fields={"reasonCode": "UNHANDLED_EXCEPTION", "retryable": True},
            )
            self._flush_events(job, state)
            return WorkerResult(WorkerOutcome.RETRYABLE_EXIT, job.job_id)
        finally:
            self._protection.set_protected(False)
            self._emit_event(
                event="protection.disabled",
                level="info",
                stage="resolving",
                job=job,
                state=state,
            )
            self._flush_events(job, state)

    def _resume_or_start(
        self,
        job: JobMessage,
        state: JobState,
        heartbeat: LeaseHeartbeat,
        tracker: ControlTracker,
    ) -> JobState:
        state, _ = self._guard(job, state, heartbeat, tracker)
        if state.phase is JobPhase.OWNED:
            state = self._save_transition(state, JobPhase.RUNNING)
        running = build_callback(
            job=job,
            attempt_id=state.attempt_id,
            callback_id=self._ids.new_uuid(),
            status="running",
            stage="validating",
            occurred_at=self._clock.now(),
        )
        self._callbacks.send(job=job, event=running)
        return state

    def _guard(
        self,
        job: JobMessage,
        state: JobState,
        heartbeat: LeaseHeartbeat,
        tracker: ControlTracker,
    ) -> tuple[JobState, ControlSnapshot]:
        status = heartbeat.tick()
        if status is HeartbeatStatus.LEASE_LOST or not heartbeat.lease_valid:
            raise _OwnershipLost
        try:
            payload = self._control.get(job_id=job.job_id)
        except Exception:
            raise ControlCheckError("authoritative control is unavailable") from None
        snapshot = tracker.observe(payload)
        if snapshot.action == "cancel":
            raise _Canceled(snapshot)
        if snapshot.action == "terminal":
            raise _TerminalObserved(snapshot)
        if state.control_body != snapshot.exact_bytes:
            state = self._states.save(
                replace(state, control_body=snapshot.exact_bytes),
                expected_revision=state.revision,
            )
        return state, snapshot

    def _resume_checkpoint(self, state: JobState, job: JobMessage) -> bytes | None:
        fields = (
            state.checkpoint_manifest_uri,
            state.checkpoint_payload_uri,
            state.checkpoint_sha256,
            state.checkpoint_step,
        )
        if all(value is None for value in fields):
            return None
        if any(value is None for value in fields):
            raise StateConflict("checkpoint state is incomplete")
        identity = CheckpointIdentity(
            manifest_uri=cast(str, state.checkpoint_manifest_uri),
            payload_uri=cast(str, state.checkpoint_payload_uri),
            payload_sha256=cast(str, state.checkpoint_sha256),
            step=cast(int, state.checkpoint_step),
        )
        return self._checkpoint_manager.load(
            identity=identity,
            expected_job_id=job.job_id,
            max_payload_bytes=self._max_checkpoint_bytes,
        )

    def _terminal(
        self,
        *,
        job: JobMessage,
        state: JobState,
        message: ReceivedMessage,
        status: str,
        artifact: ArtifactIdentity | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        retryable: bool | None = None,
        cancel_reason: str | None = None,
    ) -> WorkerResult:
        event = build_callback(
            job=job,
            attempt_id=state.attempt_id,
            callback_id=self._ids.new_uuid(),
            status=status,
            occurred_at=self._clock.now(),
            artifact=artifact,
            error_code=error_code,
            error_message=error_message,
            retryable=retryable,
            cancel_reason=cancel_reason,
        )
        pending = self._save_transition(
            state,
            JobPhase.CALLBACK_PENDING,
            callback_id=event.callback_id,
            callback_body=event.exact_bytes,
            terminal_status=status,
            terminal_detail=error_code or cancel_reason,
        )
        return self._finish_pending_callback(job, pending, message)

    def _finish_pending_callback(
        self,
        job: JobMessage,
        state: JobState,
        message: ReceivedMessage,
    ) -> WorkerResult:
        event = self._event_from_state(state)
        self._callbacks.send(job=job, event=event)
        self._emit_event(
            event="callback.acknowledged",
            level="info",
            stage="callback",
            job=job,
            state=state,
            fields={
                "callbackId": event.callback_id,
                "callbackStatus": event.status,
            },
        )
        if state.phase is not JobPhase.RESOLVED:
            state = self._save_transition(
                state,
                JobPhase.RESOLVED,
                callback_acknowledged=True,
            )
        self._queue.delete(message.receipt_handle)
        self._emit_event(
            event="message.deleted",
            level="info",
            stage="resolving",
            job=job,
            state=state,
        )
        self._emit_event(
            event="job.resolved",
            level="info",
            stage="resolving",
            job=job,
            state=state,
            fields={"outcome": state.terminal_status or "resolved"},
        )
        self._flush_events(job, state)
        return WorkerResult(WorkerOutcome.RESOLVED, job.job_id)

    def _replay_callback(self, job: JobMessage, state: JobState) -> None:
        self._callbacks.send(job=job, event=self._event_from_state(state))

    def _event_from_state(self, state: JobState) -> CallbackEvent:
        if (
            state.callback_id is None
            or state.callback_body is None
            or state.terminal_status is None
        ):
            raise StateConflict("terminal callback bytes are not persisted")
        return CallbackEvent(
            callback_id=state.callback_id,
            status=state.terminal_status,
            exact_bytes=state.callback_body,
        )

    def _restore_terminal_callback(
        self,
        job: JobMessage,
        state: JobState,
        message: ReceivedMessage,
    ) -> WorkerResult:
        if state.phase is JobPhase.PUBLISHED:
            if state.artifact is None:
                raise StateConflict("published state is missing artifact identity")
            result = self._terminal(
                job=job,
                state=state,
                message=message,
                status="succeeded",
                artifact=state.artifact,
            )
        elif state.phase is JobPhase.CANCELED:
            result = self._terminal(
                job=job,
                state=state,
                message=message,
                status="canceled",
                cancel_reason=state.terminal_detail,
            )
        else:
            error_code = state.terminal_detail or "INTERNAL_ERROR"
            result = self._terminal(
                job=job,
                state=state,
                message=message,
                status="failed",
                error_code=error_code,
                error_message="Training worker stage failed.",
                retryable=True,
            )
        if result.outcome is not WorkerOutcome.RESOLVED:
            raise StateConflict("terminal callback could not be restored")
        return result

    def _save_transition(
        self,
        state: JobState,
        phase: JobPhase,
        **changes: Any,
    ) -> JobState:
        candidate = transition(state, phase, **changes)
        return self._states.save(candidate, expected_revision=state.revision)

    def _emit_failure(
        self,
        job: JobMessage,
        state: JobState,
        reason_code: str,
        *,
        retryable: bool,
    ) -> None:
        self._emit_event(
            event="job.failed",
            level="error",
            stage="resolving",
            job=job,
            state=state,
            fields={"reasonCode": reason_code, "retryable": retryable},
        )

    def _emit_event(
        self,
        *,
        event: str,
        level: str,
        stage: str,
        job: JobMessage | None = None,
        state: JobState | None = None,
        fields: Mapping[str, EventField] | None = None,
    ) -> None:
        try:
            self._events.emit(
                event=event,
                level=level,
                stage=stage,
                job_id=job.job_id if job is not None and state is not None else None,
                attempt_id=state.attempt_id if job is not None and state is not None else None,
                training_log_prefix=(
                    job.training_log_prefix if job is not None and state is not None else None
                ),
                fields=fields,
            )
        except Exception:
            return

    def _flush_events(self, job: JobMessage, state: JobState) -> None:
        try:
            self._events.flush(job_id=job.job_id, attempt_id=state.attempt_id)
        except Exception:
            return

    @staticmethod
    def _evaluation_fields(summary: Mapping[str, object]) -> dict[str, EventField]:
        fields: dict[str, EventField] = {}
        for source, target in {
            "eval_loss": "evalLoss",
            "peft_reload_eval_loss": "peftReloadEvalLoss",
        }.items():
            value = summary.get(source)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                fields[target] = value
        return fields
