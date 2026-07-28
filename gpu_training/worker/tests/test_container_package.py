from __future__ import annotations

import re
from pathlib import Path

from training_worker.preflight import EXPECTED_DISTRIBUTIONS

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
CONTAINER_ROOT = REPOSITORY_ROOT / "gpu_training" / "runtime" / "container"
BASE_IMAGE = (
    "python:3.13.7-slim@sha256:2be5d3cb08aa616c6e38d922bd7072975166b2de772004f79ee1bae59fe983dc"
)


def _top_level_requirements() -> dict[str, str]:
    result: dict[str, str] = {}
    for line in (CONTAINER_ROOT / "requirements-gpu.in").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, version = line.split("==", maxsplit=1)
        result[name] = version
    return result


def test_candidate_dependency_inputs_match_runtime_preflight() -> None:
    assert _top_level_requirements() == EXPECTED_DISTRIBUTIONS


def test_compiled_lock_has_exact_versions_and_hashes_for_every_distribution() -> None:
    lock = (CONTAINER_ROOT / "requirements-gpu.lock").read_text()
    entries = re.findall(
        r"(?m)^([a-z0-9][a-z0-9._-]*)==([^\s\\]+)(.*?)(?=^[a-z0-9]|\Z)",
        lock,
        re.S,
    )

    assert entries
    assert len({name for name, _, _ in entries}) == len(entries)
    assert all("--hash=sha256:" in body for _, _, body in entries)
    locked = {name: version for name, version, _ in entries}
    for name, version in EXPECTED_DISTRIBUTIONS.items():
        assert locked[name] == version


def test_dockerfile_is_digest_pinned_non_root_and_hash_locked() -> None:
    dockerfile = (CONTAINER_ROOT / "Dockerfile").read_text()

    assert f"FROM --platform=linux/amd64 {BASE_IMAGE}\n" in dockerfile
    assert ":latest" not in dockerfile
    assert "--require-hashes" in dockerfile
    assert "--only-binary=:all:" in dockerfile
    assert "USER 10001:10001" in dockerfile
    assert 'ENTRYPOINT ["python", "-m", "training_worker"]' in dockerfile
    assert 'CMD ["package-preflight", "--require-linux-amd64"]' in dockerfile
    assert "AWS_ACCESS_KEY" not in dockerfile
    assert "TRAINING_CALLBACK_TOKEN" not in dockerfile
