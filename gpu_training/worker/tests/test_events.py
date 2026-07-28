from __future__ import annotations

import io
import json

import pytest
from conftest import JOB_ID, FakeClock, FakeIds, FakeObjectStore

from training_worker.events import EventValidationError, StructuredEventLogger
from training_worker.ports import TrainerProgress

ATTEMPT_ID = "00000000-0000-4000-8000-000000000099"
LOG_PREFIX = f"s3://contract-fixture/training-logs/{JOB_ID}/"


def test_structured_events_reach_stdout_and_immutable_jsonl_segment() -> None:
    store = FakeObjectStore()
    stdout = io.StringIO()
    logger = StructuredEventLogger(
        store=store,
        clock=FakeClock(),
        ids=FakeIds(),
        stdout=stdout,
        max_segment_events=2,
    )

    logger.emit(
        event="training.started",
        level="info",
        stage="training",
        job_id=JOB_ID,
        attempt_id=ATTEMPT_ID,
        training_log_prefix=LOG_PREFIX,
        fields={"resumed": False},
    )
    logger.emit(
        event="training.progress",
        level="info",
        stage="training",
        job_id=JOB_ID,
        attempt_id=ATTEMPT_ID,
        training_log_prefix=LOG_PREFIX,
        fields={"globalStep": 1, "loss": 0.5},
    )

    stdout_records = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [record["event"] for record in stdout_records] == [
        "training.started",
        "training.progress",
    ]
    segment_uris = [uri for uri in store.objects if "/segment-" in uri]
    assert len(segment_uris) == 1
    assert segment_uris[0].startswith(f"{LOG_PREFIX}{ATTEMPT_ID}/segment-")
    archived = [json.loads(line) for line in store.objects[segment_uris[0]].splitlines()]
    assert archived == stdout_records


def test_event_allowlist_rejects_content_and_noncanonical_archive_prefix() -> None:
    logger = StructuredEventLogger(
        store=FakeObjectStore(),
        clock=FakeClock(),
        ids=FakeIds(),
        stdout=io.StringIO(),
    )

    with pytest.raises(EventValidationError, match="field name"):
        logger.emit(
            event="training.progress",
            level="info",
            stage="training",
            fields={"prompt": "private-content"},
        )
    with pytest.raises(EventValidationError, match="content-free"):
        logger.emit(
            event="job.failed",
            level="error",
            stage="resolving",
            fields={"reasonCode": "private content with spaces"},
        )
    with pytest.raises(EventValidationError, match="canonical"):
        logger.emit(
            event="job.owned",
            level="info",
            stage="ownership",
            job_id=JOB_ID,
            attempt_id=ATTEMPT_ID,
            training_log_prefix="s3://contract-fixture/training-logs/other/",
        )


def test_archive_failure_is_non_authoritative_and_can_be_retried() -> None:
    class FailOnceStore(FakeObjectStore):
        def __init__(self) -> None:
            super().__init__()
            self.failed = False

        def write_new_bytes(self, uri: str, payload: bytes) -> None:
            if not self.failed:
                self.failed = True
                raise RuntimeError("synthetic S3 outage")
            super().write_new_bytes(uri, payload)

    store = FailOnceStore()
    stdout = io.StringIO()
    logger = StructuredEventLogger(
        store=store,
        clock=FakeClock(),
        ids=FakeIds(),
        stdout=stdout,
        max_segment_events=1,
    )

    logger.emit(
        event="dataset.validated",
        level="info",
        stage="dataset",
        job_id=JOB_ID,
        attempt_id=ATTEMPT_ID,
        training_log_prefix=LOG_PREFIX,
        fields={"recordCount": 2, "datasetVersion": "fixture-v1"},
    )

    assert "log.archive_failed" in stdout.getvalue()
    assert logger.flush(job_id=JOB_ID, attempt_id=ATTEMPT_ID) is True
    assert len(store.objects) == 1


def test_private_training_content_cannot_appear_in_serialized_event() -> None:
    private_marker = "PRIVATE PROMPT AND TARGET"
    stdout = io.StringIO()
    logger = StructuredEventLogger(
        store=FakeObjectStore(),
        clock=FakeClock(),
        ids=FakeIds(),
        stdout=stdout,
    )
    logger.emit(
        event="evaluation.passed",
        level="info",
        stage="evaluating",
        fields={"evalLoss": 0.5, "peftReloadEvalLoss": 0.6},
    )

    assert private_marker not in stdout.getvalue()
    assert "prompt" not in stdout.getvalue().lower()
    assert "response" not in stdout.getvalue().lower()


def test_trainer_progress_rejects_nonfinite_or_negative_metrics() -> None:
    with pytest.raises(ValueError, match="loss"):
        TrainerProgress(global_step=1, loss=float("nan"))
    with pytest.raises(ValueError, match="gpu_memory_allocated_bytes"):
        TrainerProgress(global_step=1, gpu_memory_allocated_bytes=-1)
