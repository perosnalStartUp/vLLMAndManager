"""Candidate pinned-Qwen QLoRA trainer for the real GPU integration gate."""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import math
import signal
import tempfile
import threading
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from types import FrameType
from typing import Any, cast

from training_worker.artifact import (
    CHAT_TEMPLATE_SHA256,
    MODEL_REPO,
    MODEL_REVISION,
)
from training_worker.evaluation import PeftReloadEvidence
from training_worker.ports import (
    TrainerFailed,
    TrainerInterrupted,
    TrainerOutput,
    TrainerProgress,
)

PROFILE = "qwen-7b-qlora-v1"
QWEN_EOS_TOKEN = "<|im_end|>"  # noqa: S105 -- public model control token, not a secret
MAX_SEQUENCE_TOKENS = 2_048
MAX_RECORDS = 10_000
MAX_CANONICAL_LINE_BYTES = 524_288
CHECKPOINT_FILES = {"adapter_config.json", "adapter_model.safetensors"}
SAVED_ADAPTER_FILES = CHECKPOINT_FILES | {"README.md"}
EVALUATION_INPUT_FILES = CHECKPOINT_FILES | {"eval_metrics.json"}
FIXED_SMOKE_PROMPTS: tuple[tuple[dict[str, str], ...], ...] = (
    (
        {
            "role": "system",
            "content": "Respond concisely and do not invent facts.",
        },
        {
            "role": "user",
            "content": "Rewrite this neutrally: A careful plan names its assumptions.",
        },
    ),
)


class QloraConfigurationError(TrainerFailed):
    """Raised when the real runtime is incompatible before training."""


@dataclass(frozen=True, slots=True)
class QloraRuntimeConfig:
    workspace_root: Path
    model_cache_root: Path

    def __post_init__(self) -> None:
        for label, value in {
            "workspace_root": self.workspace_root,
            "model_cache_root": self.model_cache_root,
        }.items():
            if not value.is_absolute():
                raise ValueError(f"{label} must be absolute")
            if not value.is_dir():
                raise ValueError(f"{label} must exist as a directory")
            if value.is_symlink():
                raise ValueError(f"{label} cannot be a symlink")
        if self.workspace_root == self.model_cache_root:
            raise ValueError("workspace and model cache roots must differ")


@dataclass(frozen=True, slots=True)
class ParsedDataset:
    train_records: tuple[dict[str, object], ...]
    eval_records: tuple[dict[str, object], ...]


@dataclass(frozen=True, slots=True)
class FrameworkModules:
    torch: Any
    transformers: Any
    datasets: Any
    peft: Any
    trl: Any

    @classmethod
    def load(cls) -> FrameworkModules:
        try:
            return cls(
                torch=importlib.import_module("torch"),
                transformers=importlib.import_module("transformers"),
                datasets=importlib.import_module("datasets"),
                peft=importlib.import_module("peft"),
                trl=importlib.import_module("trl"),
            )
        except ImportError:
            raise QloraConfigurationError(
                "pinned QLoRA framework dependencies are unavailable"
            ) from None


def parse_processed_dataset(payload: bytes) -> ParsedDataset:
    """Parse already-T0-validated canonical records without logging content."""
    if not payload or not payload.endswith(b"\n") or b"\r" in payload:
        raise QloraConfigurationError("processed dataset framing is invalid")
    lines = payload.splitlines(keepends=True)
    if not 1 <= len(lines) <= MAX_RECORDS:
        raise QloraConfigurationError("processed dataset record count is invalid")
    train: list[dict[str, object]] = []
    evaluation: list[dict[str, object]] = []
    for raw_line in lines:
        if len(raw_line) > MAX_CANONICAL_LINE_BYTES:
            raise QloraConfigurationError("processed dataset line exceeds the T0 limit")
        try:
            value = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise QloraConfigurationError("processed dataset record is invalid") from None
        if not isinstance(value, dict):
            raise QloraConfigurationError("processed dataset record must be an object")
        record = cast(dict[str, object], value)
        split = record.get("split")
        messages = record.get("messages")
        if split not in {"train", "eval"} or not isinstance(messages, list) or len(messages) != 3:
            raise QloraConfigurationError("processed dataset training projection is invalid")
        roles: list[object] = [
            message.get("role") if isinstance(message, dict) else None for message in messages
        ]
        if roles != ["system", "user", "assistant"]:
            raise QloraConfigurationError("processed dataset message roles are invalid")
        projected: dict[str, object] = {
            "prompt": messages[:2],
            "completion": messages[2:],
        }
        if split == "train":
            train.append(projected)
        else:
            evaluation.append(projected)
    if not train or not evaluation:
        raise QloraConfigurationError("processed dataset requires train and eval records")
    return ParsedDataset(tuple(train), tuple(evaluation))


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def encode_safe_checkpoint(files: Mapping[str, bytes]) -> bytes:
    """Encode only PEFT JSON+safetensors with deterministic ZIP metadata."""
    exact = dict(files)
    if set(exact) != CHECKPOINT_FILES or any(
        not isinstance(payload, bytes) or not payload for payload in exact.values()
    ):
        raise QloraConfigurationError("checkpoint adapter file allowlist differs")
    manifest = {
        "schemaVersion": "safe-peft-checkpoint-v1",
        "profile": PROFILE,
        "files": {
            name: {"sizeBytes": len(payload), "sha256": _sha256(payload)}
            for name, payload in sorted(exact.items())
        },
    }
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for name, payload in [
            ("checkpoint_manifest.json", manifest_bytes),
            *sorted(exact.items()),
        ]:
            info = zipfile.ZipInfo(name)
            info.date_time = (1980, 1, 1, 0, 0, 0)
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            archive.writestr(info, payload)
    return buffer.getvalue()


def decode_safe_checkpoint(payload: bytes, *, max_bytes: int) -> dict[str, bytes]:
    if (
        not isinstance(max_bytes, int)
        or isinstance(max_bytes, bool)
        or max_bytes <= 0
        or len(payload) > max_bytes
    ):
        raise QloraConfigurationError("checkpoint exceeds the configured byte limit")
    try:
        with zipfile.ZipFile(BytesIO(payload), mode="r") as archive:
            names = archive.namelist()
            if (
                len(names) != len(set(names))
                or set(names) != CHECKPOINT_FILES | {"checkpoint_manifest.json"}
                or any(
                    Path(name).name != name or name.startswith(("/", "\\")) or "\\" in name
                    for name in names
                )
            ):
                raise QloraConfigurationError("checkpoint archive entries differ")
            manifest_payload = archive.read("checkpoint_manifest.json")
            files = {name: archive.read(name) for name in CHECKPOINT_FILES}
    except (KeyError, OSError, zipfile.BadZipFile):
        raise QloraConfigurationError("checkpoint archive is invalid") from None
    try:
        value = json.loads(manifest_payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise QloraConfigurationError("checkpoint manifest is invalid") from None
    if not isinstance(value, dict):
        raise QloraConfigurationError("checkpoint manifest must be an object")
    manifest = cast(dict[str, Any], value)
    if (
        set(manifest) != {"schemaVersion", "profile", "files"}
        or manifest["schemaVersion"] != "safe-peft-checkpoint-v1"
        or manifest["profile"] != PROFILE
        or not isinstance(manifest["files"], dict)
        or set(cast(dict[str, object], manifest["files"])) != CHECKPOINT_FILES
    ):
        raise QloraConfigurationError("checkpoint manifest identity differs")
    descriptors = cast(dict[str, Any], manifest["files"])
    for name, exact in files.items():
        descriptor = descriptors[name]
        if (
            not isinstance(descriptor, dict)
            or set(descriptor) != {"sizeBytes", "sha256"}
            or descriptor["sizeBytes"] != len(exact)
            or descriptor["sha256"] != _sha256(exact)
        ):
            raise QloraConfigurationError("checkpoint file checksum differs")
    return files


def _read_saved_adapter(directory: Path) -> dict[str, bytes]:
    actual = {entry.name for entry in directory.iterdir() if entry.is_file()}
    if not CHECKPOINT_FILES <= actual or not actual <= SAVED_ADAPTER_FILES:
        raise QloraConfigurationError("saved PEFT file allowlist differs")
    return {name: (directory / name).read_bytes() for name in CHECKPOINT_FILES}


def select_adapter_evaluation_files(files: Mapping[str, bytes]) -> dict[str, bytes]:
    exact = dict(files)
    if set(exact) != EVALUATION_INPUT_FILES or any(
        not isinstance(payload, bytes) or not payload for payload in exact.values()
    ):
        raise QloraConfigurationError("saved-adapter evaluation file allowlist differs")
    return {name: exact[name] for name in sorted(CHECKPOINT_FILES)}


def _mark_adapter_for_inference(model: Any) -> None:
    configurations = getattr(model, "peft_config", None)
    if not isinstance(configurations, dict) or not configurations:
        raise QloraConfigurationError("trained model has no PEFT configuration")
    for configuration in configurations.values():
        configuration.inference_mode = True


class _Termination:
    def __init__(self, previous_handler: Any) -> None:
        self.requested = False
        self._previous_handler = previous_handler

    def request(self, signum: int, frame: FrameType | None) -> None:
        self.requested = True
        if callable(self._previous_handler):
            self._previous_handler(signum, frame)


class HuggingFaceQloraTrainer:
    """Execute the frozen candidate profile through pinned HF framework modules."""

    def __init__(
        self,
        *,
        config: QloraRuntimeConfig,
        max_checkpoint_bytes: int,
        modules: FrameworkModules | None = None,
    ) -> None:
        if (
            not isinstance(max_checkpoint_bytes, int)
            or isinstance(max_checkpoint_bytes, bool)
            or max_checkpoint_bytes <= 0
        ):
            raise ValueError("max_checkpoint_bytes must be a positive integer")
        self._config = config
        self._max_checkpoint_bytes = max_checkpoint_bytes
        self._modules = modules

    def train(
        self,
        *,
        dataset_bytes: bytes,
        resume_checkpoint: bytes | None,
        safe_point: Callable[[], None],
        progress: Callable[[TrainerProgress], None],
    ) -> TrainerOutput:
        parsed = parse_processed_dataset(dataset_bytes)
        modules = self._modules or FrameworkModules.load()
        self._verify_hardware(modules)
        previous_handler: Any = None
        signal_installed = threading.current_thread() is threading.main_thread()
        if signal_installed:
            previous_handler = signal.getsignal(signal.SIGTERM)
        termination = _Termination(previous_handler)
        if signal_installed:
            signal.signal(signal.SIGTERM, termination.request)
        try:
            return self._run(
                modules=modules,
                dataset=parsed,
                resume_checkpoint=resume_checkpoint,
                safe_point=safe_point,
                progress=progress,
                termination=termination,
            )
        finally:
            if signal_installed:
                signal.signal(signal.SIGTERM, previous_handler)

    def _verify_hardware(self, modules: FrameworkModules) -> None:
        torch = modules.torch
        if (
            torch.cuda.is_available() is not True
            or torch.cuda.device_count() != 1
            or torch.cuda.is_bf16_supported() is not True
        ):
            raise QloraConfigurationError(
                "frozen QLoRA profile requires exactly one BF16-capable CUDA GPU"
            )

    def _run(
        self,
        *,
        modules: FrameworkModules,
        dataset: ParsedDataset,
        resume_checkpoint: bytes | None,
        safe_point: Callable[[], None],
        progress: Callable[[TrainerProgress], None],
        termination: _Termination,
    ) -> TrainerOutput:
        torch = modules.torch
        transformers = modules.transformers
        peft = modules.peft
        trl = modules.trl
        datasets = modules.datasets
        with tempfile.TemporaryDirectory(
            prefix="qlora-",
            dir=self._config.workspace_root,
        ) as temporary:
            run_root = Path(temporary)
            output_root = run_root / "output"
            output_root.mkdir(mode=0o700)
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                MODEL_REPO,
                revision=MODEL_REVISION,
                cache_dir=str(self._config.model_cache_root),
                trust_remote_code=False,
            )
            chat_template = tokenizer.chat_template
            if (
                not isinstance(chat_template, str)
                or _sha256(chat_template.encode("utf-8")) != CHAT_TEMPLATE_SHA256
            ):
                raise QloraConfigurationError("tokenizer chat template identity differs")
            quantization = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            model = transformers.AutoModelForCausalLM.from_pretrained(
                MODEL_REPO,
                revision=MODEL_REVISION,
                cache_dir=str(self._config.model_cache_root),
                trust_remote_code=False,
                quantization_config=quantization,
                dtype=torch.bfloat16,
                device_map={"": 0},
            )
            model.config.use_cache = False
            model = peft.prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=True,
            )
            lora_config: Any | None = peft.LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=[
                    "down_proj",
                    "gate_proj",
                    "k_proj",
                    "o_proj",
                    "q_proj",
                    "up_proj",
                    "v_proj",
                ],
                bias="none",
                task_type="CAUSAL_LM",
                inference_mode=False,
            )
            if resume_checkpoint is not None:
                checkpoint_files = decode_safe_checkpoint(
                    resume_checkpoint,
                    max_bytes=self._max_checkpoint_bytes,
                )
                resume_root = run_root / "resume"
                resume_root.mkdir(mode=0o700)
                for name, payload in checkpoint_files.items():
                    path = resume_root / name
                    path.write_bytes(payload)
                    path.chmod(0o600)
                model = peft.PeftModel.from_pretrained(
                    model,
                    str(resume_root),
                    is_trainable=True,
                )
                lora_config = None

            train_dataset = datasets.Dataset.from_list(list(dataset.train_records))
            eval_dataset = datasets.Dataset.from_list(list(dataset.eval_records))
            arguments = trl.SFTConfig(
                output_dir=str(output_root),
                num_train_epochs=1,
                learning_rate=0.0002,
                lr_scheduler_type="cosine",
                optim="paged_adamw_8bit",
                per_device_train_batch_size=1,
                per_device_eval_batch_size=1,
                gradient_accumulation_steps=16,
                gradient_checkpointing=True,
                warmup_ratio=0.03,
                weight_decay=0.0,
                max_grad_norm=1.0,
                seed=42,
                bf16=True,
                completion_only_loss=True,
                packing=False,
                max_length=MAX_SEQUENCE_TOKENS,
                eos_token=QWEN_EOS_TOKEN,
                eval_strategy="epoch",
                save_strategy="no",
                report_to="none",
                logging_strategy="steps",
                logging_steps=1,
                disable_tqdm=True,
            )
            trainer = trl.SFTTrainer(
                model=model,
                args=arguments,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                processing_class=tokenizer,
                peft_config=lora_config,
            )
            callback = self._callback(
                modules=modules,
                safe_point=safe_point,
                progress=progress,
                termination=termination,
                checkpoint_root=run_root / "interrupted",
            )
            trainer.add_callback(callback)
            trainer.train()
            safe_point()
            metrics = trainer.evaluate()
            eval_loss = metrics.get("eval_loss")
            if not isinstance(eval_loss, (int, float)) or isinstance(eval_loss, bool):
                raise QloraConfigurationError("trainer eval_loss is unavailable")
            adapter_root = run_root / "adapter"
            _mark_adapter_for_inference(trainer.model)
            trainer.model.save_pretrained(
                str(adapter_root),
                safe_serialization=True,
            )
            adapter_files = _read_saved_adapter(adapter_root)
            evaluation = {"eval_loss": float(eval_loss)}
            evaluation_bytes = (
                json.dumps(evaluation, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
            ).encode("utf-8")
            return TrainerOutput(
                adapter_files={
                    **adapter_files,
                    "eval_metrics.json": evaluation_bytes,
                },
                evaluation_summary=evaluation,
            )

    def _callback(
        self,
        *,
        modules: FrameworkModules,
        safe_point: Callable[[], None],
        progress: Callable[[TrainerProgress], None],
        termination: _Termination,
        checkpoint_root: Path,
    ) -> Any:
        base = modules.transformers.TrainerCallback

        class SafePointCallback(base):  # type: ignore[misc, valid-type]
            def on_log(
                self,
                args: Any,
                state: Any,
                control: Any,
                logs: dict[str, object] | None = None,
                **kwargs: Any,
            ) -> Any:
                del args, kwargs

                def finite(value: object) -> float | None:
                    if (
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(value)
                    ):
                        return float(value)
                    return None

                allocated: int | None = None
                reserved: int | None = None
                try:
                    allocated = int(modules.torch.cuda.memory_allocated())
                    reserved = int(modules.torch.cuda.memory_reserved())
                except Exception:
                    allocated = None
                    reserved = None
                try:
                    progress(
                        TrainerProgress(
                            global_step=max(0, int(state.global_step)),
                            epoch=finite(getattr(state, "epoch", None)),
                            loss=finite((logs or {}).get("loss")),
                            learning_rate=finite((logs or {}).get("learning_rate")),
                            grad_norm=finite((logs or {}).get("grad_norm")),
                            gpu_memory_allocated_bytes=allocated,
                            gpu_memory_reserved_bytes=reserved,
                        )
                    )
                except Exception:
                    return control
                return control

            def on_step_end(
                self,
                args: Any,
                state: Any,
                control: Any,
                **kwargs: Any,
            ) -> Any:
                del args
                safe_point()
                if termination.requested:
                    checkpoint_root.mkdir(mode=0o700, exist_ok=False)
                    model = kwargs["model"]
                    _mark_adapter_for_inference(model)
                    model.save_pretrained(
                        str(checkpoint_root),
                        safe_serialization=True,
                    )
                    files = _read_saved_adapter(checkpoint_root)
                    raise TrainerInterrupted(
                        step=int(state.global_step),
                        checkpoint_bytes=encode_safe_checkpoint(files),
                    )
                return control

        return SafePointCallback()


class HuggingFaceSavedAdapterEvaluator:
    """Reload exact PEFT bytes for evaluation on the same candidate GPU stack."""

    def __init__(
        self,
        *,
        config: QloraRuntimeConfig,
        max_new_tokens: int = 128,
        modules: FrameworkModules | None = None,
    ) -> None:
        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
            or not 1 <= max_new_tokens <= MAX_SEQUENCE_TOKENS
        ):
            raise ValueError("max_new_tokens is outside the frozen sequence bound")
        self._config = config
        self._max_new_tokens = max_new_tokens
        self._modules = modules

    def reload_and_evaluate(
        self,
        *,
        adapter_files: Mapping[str, bytes],
        eval_dataset_bytes: bytes,
    ) -> PeftReloadEvidence:
        parsed = parse_processed_dataset(eval_dataset_bytes)
        files = select_adapter_evaluation_files(adapter_files)
        modules = self._modules or FrameworkModules.load()
        HuggingFaceQloraTrainer(
            config=self._config,
            max_checkpoint_bytes=1,
            modules=modules,
        )._verify_hardware(modules)
        try:
            return self._run(
                modules=modules,
                files=files,
                eval_records=parsed.eval_records,
            )
        finally:
            gc.collect()
            try:
                modules.torch.cuda.empty_cache()
            except Exception:
                raise QloraConfigurationError("CUDA cleanup failed") from None

    def _run(
        self,
        *,
        modules: FrameworkModules,
        files: Mapping[str, bytes],
        eval_records: tuple[dict[str, object], ...],
    ) -> PeftReloadEvidence:
        torch = modules.torch
        transformers = modules.transformers
        peft = modules.peft
        trl = modules.trl
        datasets = modules.datasets
        with tempfile.TemporaryDirectory(
            prefix="peft-reload-",
            dir=self._config.workspace_root,
        ) as temporary:
            root = Path(temporary)
            adapter_root = root / "adapter"
            adapter_root.mkdir(mode=0o700)
            for name, payload in files.items():
                path = adapter_root / name
                path.write_bytes(payload)
                path.chmod(0o600)

            tokenizer = transformers.AutoTokenizer.from_pretrained(
                MODEL_REPO,
                revision=MODEL_REVISION,
                cache_dir=str(self._config.model_cache_root),
                trust_remote_code=False,
            )
            chat_template = tokenizer.chat_template
            if (
                not isinstance(chat_template, str)
                or _sha256(chat_template.encode("utf-8")) != CHAT_TEMPLATE_SHA256
            ):
                raise QloraConfigurationError("reload tokenizer chat template identity differs")
            quantization = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            base_model = transformers.AutoModelForCausalLM.from_pretrained(
                MODEL_REPO,
                revision=MODEL_REVISION,
                cache_dir=str(self._config.model_cache_root),
                trust_remote_code=False,
                quantization_config=quantization,
                dtype=torch.bfloat16,
                device_map={"": 0},
            )
            model = peft.PeftModel.from_pretrained(
                base_model,
                str(adapter_root),
                is_trainable=False,
            )
            model.eval()
            arguments = trl.SFTConfig(
                output_dir=str(root / "evaluation"),
                do_train=False,
                do_eval=True,
                per_device_eval_batch_size=1,
                bf16=True,
                completion_only_loss=True,
                packing=False,
                max_length=MAX_SEQUENCE_TOKENS,
                eos_token=QWEN_EOS_TOKEN,
                report_to="none",
                disable_tqdm=True,
            )
            trainer = trl.SFTTrainer(
                model=model,
                args=arguments,
                eval_dataset=datasets.Dataset.from_list(list(eval_records)),
                processing_class=tokenizer,
            )
            metrics = trainer.evaluate()
            eval_loss = metrics.get("eval_loss")
            if not isinstance(eval_loss, (int, float)) or isinstance(eval_loss, bool):
                raise QloraConfigurationError("PEFT reload eval_loss is unavailable")
            responses: list[str] = []
            for prompt in FIXED_SMOKE_PROMPTS:
                inputs = tokenizer.apply_chat_template(
                    list(prompt),
                    add_generation_prompt=True,
                    return_tensors="pt",
                )
                inputs = inputs.to(model.device)
                with torch.inference_mode():
                    generated = model.generate(
                        inputs,
                        do_sample=False,
                        max_new_tokens=self._max_new_tokens,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                response_tokens = generated[0][inputs.shape[-1] :]
                response = tokenizer.decode(
                    response_tokens,
                    skip_special_tokens=True,
                )
                if not isinstance(response, str) or not response.strip():
                    raise QloraConfigurationError("PEFT reload smoke response is empty")
                responses.append(response)
            return PeftReloadEvidence(
                eval_loss=float(eval_loss),
                smoke_responses=tuple(responses),
            )
