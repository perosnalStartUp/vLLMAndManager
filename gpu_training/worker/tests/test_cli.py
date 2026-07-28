from __future__ import annotations

import json

from conftest import FakeQueue

from training_worker.cli import main
from training_worker.engine import TrainingWorker, WorkerOutcome


def test_preflight_reports_frozen_profile_without_network(
    capsys: object,
) -> None:
    assert (
        main(
            [
                "preflight",
                "--bucket",
                "contract-fixture",
                "--working-max-lora-rank",
                "8",
            ]
        )
        == 0
    )
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    value = json.loads(captured.out)
    assert value == {
        "bucket": "contract-fixture",
        "jobsPerWorker": 1,
        "profile": "qwen-7b-qlora-v1",
        "status": "ready",
        "workingMaxLoraRank": 8,
    }


def test_preflight_rejects_cross_service_rank_mismatch(capsys: object) -> None:
    assert (
        main(
            [
                "preflight",
                "--bucket",
                "contract-fixture",
                "--working-max-lora-rank",
                "7",
            ]
        )
        == 2
    )
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert json.loads(captured.out)["errorCode"] == "INVALID_CONFIGURATION"


def test_poll_once_uses_bounded_long_poll_without_work_when_empty() -> None:
    queue = FakeQueue()
    worker = object.__new__(TrainingWorker)
    worker._queue = queue

    result = worker.poll_once(wait_seconds=20)

    assert result.outcome is WorkerOutcome.EMPTY
    assert queue.receive_waits == [20]
