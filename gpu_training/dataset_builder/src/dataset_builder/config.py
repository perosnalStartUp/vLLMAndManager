"""Typed local configuration for the Dataset Builder boundary."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_T0_CONTRACT_FILES = (
    "dataset-manifest.schema.json",
    "normalized-record.schema.json",
    "paired-record.schema.json",
    "source-lineage.schema.json",
)


class ConfigurationError(ValueError):
    """Raised when Dataset Builder configuration is incomplete or unsafe."""


def _resolve_absolute(value: str | Path, label: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise ConfigurationError(f"{label} must be an absolute path")
    return path.resolve(strict=False)


def _paths_overlap(left: Path, right: Path) -> bool:
    return left == right or left in right.parents or right in left.parents


@dataclass(frozen=True, slots=True)
class DatasetBuilderSettings:
    """Trusted roots used by local T1 Dataset Builder adapters."""

    source_root: Path
    workspace_root: Path
    output_root: Path
    contract_root: Path

    @classmethod
    def from_paths(
        cls,
        *,
        source_root: str | Path,
        workspace_root: str | Path,
        output_root: str | Path,
        contract_root: str | Path,
    ) -> DatasetBuilderSettings:
        settings = cls(
            source_root=_resolve_absolute(source_root, "source_root"),
            workspace_root=_resolve_absolute(workspace_root, "workspace_root"),
            output_root=_resolve_absolute(output_root, "output_root"),
            contract_root=_resolve_absolute(contract_root, "contract_root"),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        roots = {
            "source_root": self.source_root,
            "workspace_root": self.workspace_root,
            "output_root": self.output_root,
            "contract_root": self.contract_root,
        }
        root_items = tuple(roots.items())
        for index, (left_label, left_path) in enumerate(root_items):
            for right_label, right_path in root_items[index + 1 :]:
                if _paths_overlap(left_path, right_path):
                    raise ConfigurationError(f"{left_label} and {right_label} must not overlap")

        if not self.source_root.is_dir():
            raise ConfigurationError("source_root must be an existing directory")
        if not self.contract_root.is_dir():
            raise ConfigurationError("contract_root must be an existing directory")

        missing_contracts = [
            filename
            for filename in REQUIRED_T0_CONTRACT_FILES
            if not (self.contract_root / filename).is_file()
        ]
        if missing_contracts:
            joined = ", ".join(missing_contracts)
            raise ConfigurationError(f"contract_root is missing required T0 files: {joined}")

    def public_summary(self) -> dict[str, Any]:
        """Return non-secret deterministic preflight output."""
        return {
            "contractRoot": str(self.contract_root),
            "outputRoot": str(self.output_root),
            "sourceRoot": str(self.source_root),
            "status": "ready",
            "workspaceRoot": str(self.workspace_root),
        }
