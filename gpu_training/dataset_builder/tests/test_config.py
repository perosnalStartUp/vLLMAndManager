from __future__ import annotations

from pathlib import Path

import pytest

from dataset_builder.config import ConfigurationError, DatasetBuilderSettings


def make_settings(local_roots: dict[str, Path]) -> DatasetBuilderSettings:
    return DatasetBuilderSettings.from_paths(**local_roots)


def test_valid_configuration_is_typed_and_deterministic(
    local_roots: dict[str, Path],
) -> None:
    settings = make_settings(local_roots)

    assert settings.source_root == local_roots["source_root"]
    assert settings.public_summary() == {
        "contractRoot": str(local_roots["contract_root"]),
        "outputRoot": str(local_roots["output_root"]),
        "sourceRoot": str(local_roots["source_root"]),
        "status": "ready",
        "workspaceRoot": str(local_roots["workspace_root"]),
    }
    assert not settings.workspace_root.exists()
    assert not settings.output_root.exists()


def test_every_root_must_be_absolute(local_roots: dict[str, Path]) -> None:
    local_roots["workspace_root"] = Path("relative-workspace")

    with pytest.raises(ConfigurationError, match="workspace_root must be an absolute path"):
        make_settings(local_roots)


@pytest.mark.parametrize(
    ("changed_root", "other_root"),
    [
        ("workspace_root", "source_root"),
        ("output_root", "workspace_root"),
        ("contract_root", "output_root"),
    ],
)
def test_roots_must_not_overlap(
    local_roots: dict[str, Path],
    changed_root: str,
    other_root: str,
) -> None:
    local_roots[changed_root] = local_roots[other_root] / "nested"

    with pytest.raises(ConfigurationError, match="must not overlap"):
        make_settings(local_roots)


def test_source_root_must_exist(local_roots: dict[str, Path]) -> None:
    local_roots["source_root"] = local_roots["source_root"] / "missing"

    with pytest.raises(
        ConfigurationError,
        match="source_root must be an existing directory",
    ):
        make_settings(local_roots)


def test_contract_root_requires_every_t0_dataset_schema(
    local_roots: dict[str, Path],
) -> None:
    (local_roots["contract_root"] / "paired-record.schema.json").unlink()

    with pytest.raises(
        ConfigurationError,
        match="missing required T0 files: paired-record.schema.json",
    ):
        make_settings(local_roots)
