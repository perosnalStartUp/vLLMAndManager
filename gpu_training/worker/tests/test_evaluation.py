from __future__ import annotations

import json

import pytest
from conftest import (
    FakeSavedAdapterEvaluator,
    FakeWorkingCompatibility,
    trainer_output,
)

from training_worker.evaluation import (
    EvaluationGate,
    EvaluationGateError,
    EvaluationThresholds,
    PeftReloadEvidence,
    WorkingLoadEvidence,
)
from training_worker.ports import TrainerOutput


def _gate(
    *,
    max_eval_loss: float = 1.0,
    saved_adapter: FakeSavedAdapterEvaluator | None = None,
    working: FakeWorkingCompatibility | None = None,
) -> EvaluationGate:
    return EvaluationGate(
        thresholds=EvaluationThresholds(max_eval_loss=max_eval_loss),
        saved_adapter=saved_adapter or FakeSavedAdapterEvaluator(),
        working=working or FakeWorkingCompatibility(),
    )


def test_gate_rebuilds_finite_metrics_after_saved_peft_and_working_smokes() -> None:
    output = trainer_output()
    saved = FakeSavedAdapterEvaluator()
    working = FakeWorkingCompatibility()

    evaluated = _gate(saved_adapter=saved, working=working).evaluate(
        output=output,
        eval_dataset_bytes=b"synthetic-eval-dataset",
    )

    assert len(saved.calls) == 1
    assert len(working.calls) == 1
    assert evaluated.evaluation_summary == {
        "eval_loss": 0.5,
        "peft_reload_eval_loss": 0.5,
        "peft_reload_smoke_count": 1,
        "peft_reload_smoke_passed": True,
        "working_load_smoke_passed": True,
    }
    assert json.loads(evaluated.adapter_files["eval_metrics.json"]) == dict(
        evaluated.evaluation_summary
    )


def test_production_job_gate_uses_real_saved_peft_without_cross_service_working_call() -> None:
    saved = FakeSavedAdapterEvaluator()
    evaluated = EvaluationGate(
        thresholds=EvaluationThresholds(max_eval_loss=1.0),
        saved_adapter=saved,
    ).evaluate(
        output=trainer_output(),
        eval_dataset_bytes=b"synthetic-eval-dataset",
    )

    assert len(saved.calls) == 1
    assert evaluated.evaluation_summary == {
        "eval_loss": 0.5,
        "peft_reload_eval_loss": 0.5,
        "peft_reload_smoke_count": 1,
        "peft_reload_smoke_passed": True,
    }


@pytest.mark.parametrize("loss", [float("nan"), float("inf"), 1.1])
def test_trainer_loss_must_be_finite_and_within_predeclared_threshold(loss: float) -> None:
    output = trainer_output()
    changed = TrainerOutput(
        adapter_files=output.adapter_files,
        evaluation_summary={"eval_loss": loss},
    )

    with pytest.raises(EvaluationGateError):
        _gate(max_eval_loss=1.0).evaluate(
            output=changed,
            eval_dataset_bytes=b"synthetic-eval-dataset",
        )


@pytest.mark.parametrize(
    "evidence",
    [
        PeftReloadEvidence(eval_loss=float("nan"), smoke_responses=("response",)),
        PeftReloadEvidence(eval_loss=1.1, smoke_responses=("response",)),
        PeftReloadEvidence(eval_loss=0.5, smoke_responses=()),
        PeftReloadEvidence(eval_loss=0.5, smoke_responses=("",)),
    ],
)
def test_saved_adapter_reload_evidence_fails_closed(
    evidence: PeftReloadEvidence,
) -> None:
    with pytest.raises(EvaluationGateError):
        _gate(saved_adapter=FakeSavedAdapterEvaluator(evidence)).evaluate(
            output=trainer_output(),
            eval_dataset_bytes=b"synthetic-eval-dataset",
        )


@pytest.mark.parametrize(
    "evidence",
    [
        WorkingLoadEvidence(
            model_id="wrong",
            model_repo="Qwen/Qwen2.5-7B-Instruct",
            model_revision="a09a35458c702b33eeacc393d103063234e8bc28",
            adapter_loaded=True,
            response="response",
        ),
        WorkingLoadEvidence(
            model_id="qwen-7b",
            model_repo="Qwen/Qwen2.5-7B-Instruct",
            model_revision="a09a35458c702b33eeacc393d103063234e8bc28",
            adapter_loaded=False,
            response="response",
        ),
        WorkingLoadEvidence(
            model_id="qwen-7b",
            model_repo="Qwen/Qwen2.5-7B-Instruct",
            model_revision="a09a35458c702b33eeacc393d103063234e8bc28",
            adapter_loaded=True,
            response="",
        ),
    ],
)
def test_working_compatibility_evidence_fails_closed(
    evidence: WorkingLoadEvidence,
) -> None:
    with pytest.raises(EvaluationGateError):
        _gate(working=FakeWorkingCompatibility(evidence)).evaluate(
            output=trainer_output(),
            eval_dataset_bytes=b"synthetic-eval-dataset",
        )
