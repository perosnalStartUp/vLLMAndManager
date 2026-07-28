from __future__ import annotations

import tomllib
from pathlib import Path

from dataset_builder import __version__

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_project_metadata_freezes_the_standard_library_runtime_boundary() -> None:
    metadata = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert metadata["build-system"] == {
        "requires": ["setuptools==80.9.0"],
        "build-backend": "setuptools.build_meta",
    }
    assert metadata["project"]["version"] == __version__
    assert metadata["project"]["requires-python"] == ">=3.11,<3.14"
    assert metadata["project"]["dependencies"] == []
    assert metadata["project"]["optional-dependencies"]["dev"] == [
        "mypy==2.1.0",
        "pytest==9.1.0",
        "ruff==0.15.18",
    ]


def test_dependency_lock_files_are_exact_and_contain_no_floating_versions() -> None:
    runtime_lines = [
        line
        for line in (PROJECT_ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    development_lines = (
        (PROJECT_ROOT / "requirements-dev.lock").read_text(encoding="utf-8").splitlines()
    )

    assert runtime_lines == []
    assert development_lines == [
        "-r requirements.lock",
        "iniconfig==2.3.0",
        "mypy==2.1.0",
        "mypy_extensions==1.1.0",
        "packaging==25.0",
        "pathspec==1.1.1",
        "pluggy==1.6.0",
        "Pygments==2.20.0",
        "pytest==9.1.0",
        "ruff==0.15.18",
    ]
