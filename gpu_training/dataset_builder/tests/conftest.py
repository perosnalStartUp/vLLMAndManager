from __future__ import annotations

from pathlib import Path

import pytest

from dataset_builder.config import REQUIRED_T0_CONTRACT_FILES


@pytest.fixture
def local_roots(tmp_path: Path) -> dict[str, Path]:
    source_root = tmp_path / "source"
    source_root.mkdir()
    contract_root = tmp_path / "contracts"
    contract_root.mkdir()
    for filename in REQUIRED_T0_CONTRACT_FILES:
        (contract_root / filename).write_text("{}\n", encoding="utf-8")
    return {
        "source_root": source_root,
        "workspace_root": tmp_path / "workspace",
        "output_root": tmp_path / "output",
        "contract_root": contract_root,
    }
