"""Fail-closed post-training evaluation before immutable publication."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from training_worker.artifact import MODEL_REPO, MODEL_REVISION
from training_worker.ports import TrainerOutput


class EvaluationGateError(RuntimeError):
    """Raised when saved-adapter or Working compatibility evidence fails."""


@dataclass(frozen=True, slots=True)
class EvaluationThresholds:
    """Deployment-approved quality thresholds with no production defaults."""

    max_eval_loss: float
    max_response_bytes: int = 16_384

    def __post_init__(self) -> None:
        if (
            not isinstance(self.max_eval_loss, (int, float))
            or isinstance(self.max_eval_loss, bool)
            or not math.isfinite(self.max_eval_loss)
            or self.max_eval_loss <= 0
        ):
            raise ValueError("max_eval_loss must be a positive finite number")
        if (
            not isinstance(self.max_response_bytes, int)
            or isinstance(self.max_response_bytes, bool)
            or self.max_response_bytes <= 0
        ):
            raise ValueError("max_response_bytes must be a positive integer")


@dataclass(frozen=True, slots=True)
class PeftReloadEvidence:
    eval_loss: float
    smoke_responses: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WorkingLoadEvidence:
    model_id: str
    model_repo: str
    model_revision: str
    adapter_loaded: bool
    response: str


@runtime_checkable
class SavedAdapterEvaluatorPort(Protocol):
    def reload_and_evaluate(
        self,
        *,
        adapter_files: Mapping[str, bytes],
        eval_dataset_bytes: bytes,
    ) -> PeftReloadEvidence:
        """Reload exact saved PEFT bytes and evaluate fixed prompts/data."""
        ...


@runtime_checkable
class WorkingCompatibilityPort(Protocol):
    def load_chat_unload(
        self,
        *,
        adapter_files: Mapping[str, bytes],
    ) -> WorkingLoadEvidence:
        """Verify the exact adapter through a production-matching Working runtime."""
        ...


def _finite_loss(value: object, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise EvaluationGateError(f"{label} must be a finite number")
    return float(value)


def _response(value: object, label: str, max_bytes: int) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.encode("utf-8")) > max_bytes:
        raise EvaluationGateError(f"{label} must be bounded non-empty text")
    return value


class EvaluationGate:
    """Require per-job trainer/PEFT evidence and optional release-gate Working evidence."""

    def __init__(
        self,
        *,
        thresholds: EvaluationThresholds,
        saved_adapter: SavedAdapterEvaluatorPort,
        working: WorkingCompatibilityPort | None = None,
    ) -> None:
        self._thresholds = thresholds
        self._saved_adapter = saved_adapter
        self._working = working

    def evaluate(
        self,
        *,
        output: TrainerOutput,
        eval_dataset_bytes: bytes,
    ) -> TrainerOutput:
        trainer_loss = _finite_loss(
            output.evaluation_summary.get("eval_loss"),
            "trainer eval_loss",
        )
        if trainer_loss > self._thresholds.max_eval_loss:
            raise EvaluationGateError("trainer eval_loss exceeds the approved threshold")

        reload_evidence = self._saved_adapter.reload_and_evaluate(
            adapter_files=output.adapter_files,
            eval_dataset_bytes=eval_dataset_bytes,
        )
        reload_loss = _finite_loss(reload_evidence.eval_loss, "PEFT reload eval_loss")
        if reload_loss > self._thresholds.max_eval_loss:
            raise EvaluationGateError("PEFT reload eval_loss exceeds the approved threshold")
        if not reload_evidence.smoke_responses:
            raise EvaluationGateError("PEFT reload style smoke returned no responses")
        for index, response in enumerate(reload_evidence.smoke_responses):
            _response(
                response,
                f"PEFT reload smoke response {index}",
                self._thresholds.max_response_bytes,
            )

        metrics: dict[str, str | int | float | bool | None] = {
            "eval_loss": trainer_loss,
            "peft_reload_eval_loss": reload_loss,
            "peft_reload_smoke_count": len(reload_evidence.smoke_responses),
            "peft_reload_smoke_passed": True,
        }
        if self._working is not None:
            working = self._working.load_chat_unload(adapter_files=output.adapter_files)
            if (
                working.model_id != "qwen-7b"
                or working.model_repo != MODEL_REPO
                or working.model_revision != MODEL_REVISION
                or working.adapter_loaded is not True
            ):
                raise EvaluationGateError("Working load evidence is incompatible")
            _response(
                working.response,
                "Working smoke response",
                self._thresholds.max_response_bytes,
            )
            metrics["working_load_smoke_passed"] = True

        metrics_bytes = (
            json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
        files = dict(output.adapter_files)
        files["eval_metrics.json"] = metrics_bytes
        return TrainerOutput(
            adapter_files=files,
            evaluation_summary=metrics,
        )
