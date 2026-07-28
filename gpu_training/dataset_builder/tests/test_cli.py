from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataset_builder.cli import main


def preflight_args(local_roots: dict[str, Path]) -> list[str]:
    return [
        "preflight",
        "--source-root",
        str(local_roots["source_root"]),
        "--workspace-root",
        str(local_roots["workspace_root"]),
        "--output-root",
        str(local_roots["output_root"]),
        "--contract-root",
        str(local_roots["contract_root"]),
    ]


def test_preflight_outputs_one_deterministic_json_line_without_writes(
    local_roots: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(preflight_args(local_roots)) == 0
    captured = capsys.readouterr()

    assert captured.err == ""
    assert captured.out.endswith("\n")
    assert captured.out.count("\n") == 1
    assert json.loads(captured.out) == {
        "contractRoot": str(local_roots["contract_root"]),
        "outputRoot": str(local_roots["output_root"]),
        "sourceRoot": str(local_roots["source_root"]),
        "status": "ready",
        "workspaceRoot": str(local_roots["workspace_root"]),
    }
    assert not local_roots["workspace_root"].exists()
    assert not local_roots["output_root"].exists()


def test_preflight_returns_stable_configuration_error(
    local_roots: dict[str, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    (local_roots["contract_root"] / "normalized-record.schema.json").unlink()

    assert main(preflight_args(local_roots)) == 2
    captured = capsys.readouterr()

    assert captured.out == ""
    assert json.loads(captured.err) == {
        "errorCode": "INVALID_CONFIGURATION",
        "message": ("contract_root is missing required T0 files: normalized-record.schema.json"),
    }
