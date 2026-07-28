from __future__ import annotations

import tomllib
from pathlib import Path

from dataset_builder import __version__

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_project_metadata_freezes_the_standard_library_runtime_boundary() -> None:
    metadata = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert metadata["project"]["version"] == __version__
    assert metadata["project"]["requires-python"] == ">=3.11,<3.14"
    assert metadata["project"]["dependencies"] == []
