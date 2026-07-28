"""Content-free package, platform and CUDA preflight checks."""

from __future__ import annotations

import importlib.metadata
import platform
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from training_worker.qlora import FrameworkModules

EXPECTED_DISTRIBUTIONS: Mapping[str, str] = {
    "accelerate": "1.14.0",
    "bitsandbytes": "0.49.2",
    "boto3": "1.43.51",
    "datasets": "5.0.0",
    "peft": "0.19.1",
    "safetensors": "0.8.0",
    "torch": "2.13.0",
    "transformers": "5.14.1",
    "trl": "1.9.1",
}


class PreflightError(RuntimeError):
    """Raised without source data, credentials or provider exception text."""


@dataclass(frozen=True, slots=True)
class PreflightReport:
    python_version: str
    platform_system: str
    platform_machine: str
    dependencies: Mapping[str, str]
    cuda_required: bool
    cuda_available: bool | None
    cuda_device_count: int | None
    bfloat16_supported: bool | None

    def as_dict(self) -> dict[str, object]:
        return {
            "pythonVersion": self.python_version,
            "platformSystem": self.platform_system,
            "platformMachine": self.platform_machine,
            "dependencies": dict(sorted(self.dependencies.items())),
            "cudaRequired": self.cuda_required,
            "cudaAvailable": self.cuda_available,
            "cudaDeviceCount": self.cuda_device_count,
            "bfloat16Supported": self.bfloat16_supported,
        }


def _dependencies(
    version_reader: Callable[[str], str],
) -> dict[str, str]:
    actual: dict[str, str] = {}
    for distribution, expected in EXPECTED_DISTRIBUTIONS.items():
        try:
            version = version_reader(distribution)
        except importlib.metadata.PackageNotFoundError:
            raise PreflightError(f"required distribution {distribution} is unavailable") from None
        if version != expected:
            raise PreflightError(f"required distribution {distribution} version differs")
        actual[distribution] = version
    return actual


def _cuda_values(modules: FrameworkModules) -> tuple[bool, int, bool]:
    try:
        available = modules.torch.cuda.is_available()
        count = modules.torch.cuda.device_count()
        bfloat16 = modules.torch.cuda.is_bf16_supported()
    except Exception:
        raise PreflightError("CUDA capability query failed") from None
    if (
        not isinstance(available, bool)
        or not isinstance(count, int)
        or isinstance(count, bool)
        or count < 0
        or not isinstance(bfloat16, bool)
    ):
        raise PreflightError("CUDA capability response is invalid")
    return available, count, bfloat16


def run_preflight(
    *,
    require_linux_amd64: bool,
    require_cuda: bool,
    version_reader: Callable[[str], str] = importlib.metadata.version,
    modules_loader: Callable[[], FrameworkModules] = FrameworkModules.load,
    system: str | None = None,
    machine: str | None = None,
) -> PreflightReport:
    """Verify exact candidate runtime identity without reading secrets or user data."""
    python_version = platform.python_version()
    if not (3, 11) <= sys.version_info[:2] < (3, 14):
        raise PreflightError("Python version is outside the worker package range")
    actual_system = system if system is not None else platform.system()
    actual_machine = machine if machine is not None else platform.machine()
    if require_linux_amd64 and (
        actual_system != "Linux" or actual_machine not in {"x86_64", "amd64"}
    ):
        raise PreflightError("runtime requires Linux amd64")

    dependencies = _dependencies(version_reader)
    available: bool | None = None
    count: int | None = None
    bfloat16: bool | None = None
    if require_cuda:
        modules = modules_loader()
        available, count, bfloat16 = _cuda_values(modules)
        if available is not True or count != 1 or bfloat16 is not True:
            raise PreflightError("frozen QLoRA profile requires exactly one BF16-capable CUDA GPU")
    return PreflightReport(
        python_version=python_version,
        platform_system=actual_system,
        platform_machine=actual_machine,
        dependencies=dependencies,
        cuda_required=require_cuda,
        cuda_available=available,
        cuda_device_count=count,
        bfloat16_supported=bfloat16,
    )
