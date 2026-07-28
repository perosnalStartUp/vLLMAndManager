"""Best-effort physical GPU memory sampling with no runtime correctness authority."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

MIB_BYTES = 1_048_576
DEFAULT_NVIDIA_SMI_PATHS = (
    Path("/usr/bin/nvidia-smi"),
    Path("/usr/local/nvidia/bin/nvidia-smi"),
)


@dataclass(frozen=True, slots=True)
class GpuMemorySnapshot:
    gpu_count: int
    used_bytes: int
    total_bytes: int

    def __post_init__(self) -> None:
        if self.gpu_count <= 0:
            raise ValueError("gpu_count must be positive")
        if self.used_bytes < 0 or self.total_bytes <= 0 or self.used_bytes > self.total_bytes:
            raise ValueError("GPU memory byte counts are invalid")

    @property
    def utilization_ratio(self) -> float:
        return self.used_bytes / self.total_bytes


@runtime_checkable
class GpuTelemetry(Protocol):
    async def sample(self) -> GpuMemorySnapshot | None: ...


class NvidiaSmiGpuTelemetry:
    """Read aggregate memory from trusted fixed nvidia-smi locations."""

    def __init__(
        self,
        *,
        executable: Path | None = None,
        timeout_seconds: float = 2.0,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if executable is not None and not executable.is_absolute():
            raise ValueError("nvidia-smi executable path must be absolute")
        self._executable = executable or next(
            (candidate for candidate in DEFAULT_NVIDIA_SMI_PATHS if candidate.is_file()),
            None,
        )
        self._timeout_seconds = timeout_seconds

    async def sample(self) -> GpuMemorySnapshot | None:
        if self._executable is None:
            return None
        try:
            process = await asyncio.create_subprocess_exec(  # noqa: S603
                str(self._executable),
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError:
            return None
        try:
            stdout, _ = await asyncio.wait_for(
                process.communicate(),
                timeout=self._timeout_seconds,
            )
        except TimeoutError:
            process.kill()
            await process.communicate()
            return None
        if process.returncode != 0 or len(stdout) > 16_384:
            return None
        return self.parse_csv(stdout)

    @staticmethod
    def parse_csv(payload: bytes) -> GpuMemorySnapshot | None:
        try:
            lines = payload.decode("ascii").splitlines()
            rows = [tuple(int(part.strip()) for part in line.split(",")) for line in lines]
        except (UnicodeDecodeError, ValueError):
            return None
        if not rows or any(len(row) != 2 for row in rows):
            return None
        used_mib = sum(row[0] for row in rows)
        total_mib = sum(row[1] for row in rows)
        try:
            return GpuMemorySnapshot(
                gpu_count=len(rows),
                used_bytes=used_mib * MIB_BYTES,
                total_bytes=total_mib * MIB_BYTES,
            )
        except ValueError:
            return None
