from __future__ import annotations

import json
import zipfile
from io import BytesIO

import pytest
from conftest import T0_ROOT, trainer_output

from training_worker.qlora import (
    QloraConfigurationError,
    decode_safe_checkpoint,
    encode_safe_checkpoint,
    parse_processed_dataset,
    select_adapter_evaluation_files,
)


def test_t0_processed_fixture_projects_nonempty_train_and_eval_records() -> None:
    payload = (T0_ROOT / "examples" / "dataset" / "processed.jsonl").read_bytes()

    parsed = parse_processed_dataset(payload)

    assert len(parsed.train_records) == 1
    assert len(parsed.eval_records) == 1
    assert set(parsed.train_records[0]) == {"prompt", "completion"}
    assert set(parsed.eval_records[0]) == {"prompt", "completion"}
    assert parsed.train_records[0]["prompt"] == [
        {"content": "Rewrite without inventing facts.", "role": "system"},
        {"content": "[REDACTED_INPUT_TRAIN]", "role": "user"},
    ]
    assert parsed.train_records[0]["completion"] == [
        {"content": "[REDACTED_TARGET_TRAIN]", "role": "assistant"}
    ]


def test_processed_projection_rejects_missing_split_without_content_in_error() -> None:
    private_marker = "private-source-marker"
    line = {
        "split": "train",
        "messages": [
            {"role": "system", "content": private_marker},
            {"role": "user", "content": private_marker},
            {"role": "assistant", "content": private_marker},
        ],
    }

    with pytest.raises(QloraConfigurationError) as error:
        parse_processed_dataset((json.dumps(line) + "\n").encode())

    assert private_marker not in str(error.value)


def test_safe_checkpoint_round_trip_is_deterministic_and_pickle_free() -> None:
    output = trainer_output()
    files = {
        "adapter_config.json": output.adapter_files["adapter_config.json"],
        "adapter_model.safetensors": output.adapter_files["adapter_model.safetensors"],
    }

    first = encode_safe_checkpoint(files)
    second = encode_safe_checkpoint(files)

    assert first == second
    assert decode_safe_checkpoint(first, max_bytes=1_000_000) == files
    with zipfile.ZipFile(BytesIO(first)) as archive:
        assert set(archive.namelist()) == {
            "checkpoint_manifest.json",
            "adapter_config.json",
            "adapter_model.safetensors",
        }
        assert not any(
            name.endswith((".bin", ".pt", ".pth", ".pkl")) for name in archive.namelist()
        )


def test_safe_checkpoint_rejects_tamper_traversal_and_oversize() -> None:
    output = trainer_output()
    files = {
        "adapter_config.json": output.adapter_files["adapter_config.json"],
        "adapter_model.safetensors": output.adapter_files["adapter_model.safetensors"],
    }
    encoded = encode_safe_checkpoint(files)
    with pytest.raises(QloraConfigurationError, match="byte limit"):
        decode_safe_checkpoint(encoded, max_bytes=1)

    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("../adapter_config.json", b"unsafe")
    with pytest.raises(QloraConfigurationError):
        decode_safe_checkpoint(buffer.getvalue(), max_bytes=1_000_000)

    changed = bytearray(encoded)
    changed[-32] ^= 1
    with pytest.raises(QloraConfigurationError):
        decode_safe_checkpoint(bytes(changed), max_bytes=1_000_000)


def test_checkpoint_encoder_rejects_pickle_or_unexpected_output() -> None:
    with pytest.raises(QloraConfigurationError, match="allowlist"):
        encode_safe_checkpoint(
            {
                "adapter_config.json": b"{}",
                "adapter_model.safetensors": b"safe",
                "optimizer.pt": b"pickle",
            }
        )


def test_saved_adapter_evaluation_accepts_only_the_worker_output_allowlist() -> None:
    output = trainer_output()

    selected = select_adapter_evaluation_files(output.adapter_files)

    assert set(selected) == {"adapter_config.json", "adapter_model.safetensors"}
    with pytest.raises(QloraConfigurationError, match="evaluation file allowlist"):
        select_adapter_evaluation_files(
            {
                **output.adapter_files,
                "optimizer.pt": b"pickle",
            }
        )
