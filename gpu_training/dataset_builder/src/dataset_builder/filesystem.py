"""Root-confined local filesystem adapters used by T1 tests and development."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from dataset_builder.ports import SourceTooLarge as SourceReadTooLarge


class FilesystemAdapterError(RuntimeError):
    """Base error for local Dataset Builder filesystem operations."""


class InvalidRelativePath(FilesystemAdapterError):
    """Raised when an object name is not a canonical confined relative path."""


class SourceTooLarge(SourceReadTooLarge, FilesystemAdapterError):
    """Raised when a local source exceeds its caller-supplied byte limit."""


class OutputAlreadyExists(FilesystemAdapterError):
    """Raised when immutable local output would be overwritten."""


class PublicationInProgress(FilesystemAdapterError):
    """Raised when another local publisher owns the same bundle destination."""


def _canonical_parts(relative_path: str) -> tuple[str, ...]:
    if (
        not relative_path
        or "\\" in relative_path
        or relative_path.startswith("/")
        or relative_path.endswith("/")
        or "//" in relative_path
    ):
        raise InvalidRelativePath("path must be a canonical POSIX relative object name")
    segments = relative_path.split("/")
    path = PurePosixPath(relative_path)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in segments):
        raise InvalidRelativePath("path must stay beneath the configured root")
    return path.parts


def _require_confined(root: Path, candidate: Path) -> Path:
    if candidate != root and root not in candidate.parents:
        raise InvalidRelativePath("path escaped the configured root")
    return candidate


class LocalSourceReader:
    """Read bounded exact bytes from one configured local source root."""

    def __init__(self, root: Path) -> None:
        self._root = root.resolve(strict=True)
        if not self._root.is_dir():
            raise FilesystemAdapterError("source root must be a directory")

    @property
    def root(self) -> Path:
        return self._root

    def read_bytes(self, relative_path: str, *, max_bytes: int) -> bytes:
        if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer")
        candidate = (self._root.joinpath(*_canonical_parts(relative_path))).resolve(strict=True)
        _require_confined(self._root, candidate)
        if not candidate.is_file():
            raise FilesystemAdapterError("source object must be a regular file")
        with candidate.open("rb") as source:
            payload = source.read(max_bytes + 1)
        if len(payload) > max_bytes:
            raise SourceTooLarge("source object exceeds the configured byte limit")
        return payload


class LocalOutputWriter:
    """Atomically publish new exact-byte outputs beneath one configured root."""

    def __init__(self, root: Path) -> None:
        self._configured_root = root.resolve(strict=False)

    @property
    def root(self) -> Path:
        return self._configured_root

    def write_new_bytes(self, relative_path: str, payload: bytes) -> Path:
        if not isinstance(payload, bytes):
            raise TypeError("payload must be bytes")
        parts = _canonical_parts(relative_path)
        self._configured_root.mkdir(parents=True, exist_ok=True)
        root = self._configured_root.resolve(strict=True)
        parent = root.joinpath(*parts[:-1])
        parent.mkdir(parents=True, exist_ok=True)
        parent = _require_confined(root, parent.resolve(strict=True))
        destination = _require_confined(root, parent / parts[-1])

        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=parent,
                prefix=".dataset-builder-",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                os.chmod(temporary_path, 0o600)
                temporary.write(payload)
                temporary.flush()
                os.fsync(temporary.fileno())
            try:
                os.link(temporary_path, destination)
            except FileExistsError as error:
                raise OutputAlreadyExists(
                    "output object already exists and is immutable"
                ) from error
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return destination


class LocalBundlePublisher:
    """Publish an immutable file bundle with one atomic directory rename."""

    def __init__(self, root: Path) -> None:
        self._configured_root = root.resolve(strict=False)

    @property
    def root(self) -> Path:
        return self._configured_root

    def publish_new_bundle(
        self,
        relative_path: str,
        files: Mapping[str, bytes],
    ) -> Path:
        destination_parts = _canonical_parts(relative_path)
        if not files:
            raise ValueError("bundle files must not be empty")
        validated_files: list[tuple[tuple[str, ...], bytes]] = []
        for file_name, payload in sorted(files.items()):
            if not isinstance(payload, bytes):
                raise TypeError("bundle payloads must be bytes")
            validated_files.append((_canonical_parts(file_name), payload))

        self._configured_root.mkdir(parents=True, exist_ok=True)
        root = self._configured_root.resolve(strict=True)
        parent = root.joinpath(*destination_parts[:-1])
        parent.mkdir(parents=True, exist_ok=True)
        parent = _require_confined(root, parent.resolve(strict=True))
        destination = _require_confined(root, parent / destination_parts[-1])
        lock_path = _require_confined(root, parent / f".{destination_parts[-1]}.publish.lock")

        try:
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as error:
            raise PublicationInProgress(
                "another publisher owns the immutable bundle destination"
            ) from error

        staging_path: Path | None = None
        try:
            os.close(lock_fd)
            if destination.exists():
                raise OutputAlreadyExists("output bundle already exists and is immutable")
            staging_path = Path(
                tempfile.mkdtemp(
                    dir=parent,
                    prefix=f".{destination_parts[-1]}.staging-",
                )
            )
            os.chmod(staging_path, 0o700)
            for file_parts, payload in validated_files:
                file_path = staging_path.joinpath(*file_parts)
                file_parent = file_path.parent
                file_parent.mkdir(parents=True, exist_ok=True)
                file_parent = _require_confined(staging_path, file_parent.resolve(strict=True))
                with file_path.open("xb") as output:
                    os.chmod(file_path, 0o600)
                    output.write(payload)
                    output.flush()
                    os.fsync(output.fileno())
            os.rename(staging_path, destination)
            staging_path = None
            parent_fd = os.open(parent, os.O_RDONLY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
        finally:
            if staging_path is not None:
                shutil.rmtree(staging_path)
            lock_path.unlink(missing_ok=True)
        return destination
