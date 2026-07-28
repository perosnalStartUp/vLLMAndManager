from __future__ import annotations

import importlib.metadata
from types import SimpleNamespace

import pytest

from training_worker.preflight import (
    EXPECTED_DISTRIBUTIONS,
    PreflightError,
    run_preflight,
)
from training_worker.qlora import FrameworkModules


def _version(distribution: str) -> str:
    return EXPECTED_DISTRIBUTIONS[distribution]


def _modules(
    *,
    available: bool = True,
    count: int = 1,
    bfloat16: bool = True,
) -> FrameworkModules:
    cuda = SimpleNamespace(
        is_available=lambda: available,
        device_count=lambda: count,
        is_bf16_supported=lambda: bfloat16,
    )
    return FrameworkModules(
        torch=SimpleNamespace(cuda=cuda),
        transformers=object(),
        datasets=object(),
        peft=object(),
        trl=object(),
    )


def test_package_preflight_reports_exact_dependency_identity_without_cuda() -> None:
    report = run_preflight(
        require_linux_amd64=True,
        require_cuda=False,
        version_reader=_version,
        system="Linux",
        machine="x86_64",
    )

    assert report.dependencies == EXPECTED_DISTRIBUTIONS
    assert report.cuda_available is None


@pytest.mark.parametrize(
    ("available", "count", "bfloat16"),
    [
        (False, 0, False),
        (True, 2, True),
        (True, 1, False),
    ],
)
def test_cuda_preflight_requires_exactly_one_bf16_gpu(
    available: bool,
    count: int,
    bfloat16: bool,
) -> None:
    with pytest.raises(PreflightError, match="exactly one"):
        run_preflight(
            require_linux_amd64=True,
            require_cuda=True,
            version_reader=_version,
            modules_loader=lambda: _modules(
                available=available,
                count=count,
                bfloat16=bfloat16,
            ),
            system="Linux",
            machine="x86_64",
        )


def test_cuda_preflight_accepts_the_candidate_hardware_boundary() -> None:
    report = run_preflight(
        require_linux_amd64=True,
        require_cuda=True,
        version_reader=_version,
        modules_loader=_modules,
        system="Linux",
        machine="x86_64",
    )

    assert report.cuda_available is True
    assert report.cuda_device_count == 1
    assert report.bfloat16_supported is True


def test_preflight_rejects_non_linux_amd64_before_dependency_imports() -> None:
    with pytest.raises(PreflightError, match="Linux amd64"):
        run_preflight(
            require_linux_amd64=True,
            require_cuda=False,
            version_reader=lambda _: pytest.fail("dependency lookup must not run"),
            system="Darwin",
            machine="arm64",
        )


def test_preflight_rejects_missing_or_changed_dependency() -> None:
    def missing(distribution: str) -> str:
        if distribution == "torch":
            raise importlib.metadata.PackageNotFoundError(distribution)
        return _version(distribution)

    with pytest.raises(PreflightError, match="torch is unavailable"):
        run_preflight(
            require_linux_amd64=False,
            require_cuda=False,
            version_reader=missing,
        )

    with pytest.raises(PreflightError, match="transformers version differs"):
        run_preflight(
            require_linux_amd64=False,
            require_cuda=False,
            version_reader=lambda distribution: (
                "0.0.0" if distribution == "transformers" else _version(distribution)
            ),
        )
