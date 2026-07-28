"""Filesystem-independent Dataset Builder I/O ports."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, runtime_checkable


class SourceTooLarge(RuntimeError):
    """Raised when a source port refuses an object above the requested limit."""


@runtime_checkable
class SourceReader(Protocol):
    """Read one bounded source object relative to a configured root."""

    def read_bytes(self, relative_path: str, *, max_bytes: int) -> bytes:
        """Read exact bytes or fail before returning an oversized object."""
        ...


@runtime_checkable
class OutputWriter(Protocol):
    """Publish one new output object relative to a configured root."""

    def write_new_bytes(self, relative_path: str, payload: bytes) -> Path:
        """Write exact bytes without replacing an existing object."""
        ...


@runtime_checkable
class BundlePublisher(Protocol):
    """Atomically publish one immutable directory of exact-byte files."""

    def publish_new_bundle(
        self,
        relative_path: str,
        files: Mapping[str, bytes],
    ) -> Path:
        """Publish all files together or leave no visible destination."""
        ...
