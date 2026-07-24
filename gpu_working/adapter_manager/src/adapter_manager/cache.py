from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class CacheEntry:
    lora_id: str
    artifact_sha256: str
    path: Path
    size_bytes: int
    last_used: float


class CacheManager:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.model_root = root / "model"
        self.adapters_root = root / "adapters"
        self.staging_root = root / "staging"

    def initialize(self) -> None:
        for directory in (self.root, self.model_root, self.adapters_root, self.staging_root):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            directory.chmod(0o700)
        self._remove_abandoned_staging()

    def write_model_manifest(self, data: bytes) -> None:
        target = self.model_root / "model-manifest.json"
        temporary = self.model_root / ".model-manifest.json.tmp"
        temporary.unlink(missing_ok=True)
        try:
            self._write_bytes_exclusive(temporary, data)
            os.replace(temporary, target)
            self._fsync_directory(self.model_root)
        finally:
            temporary.unlink(missing_ok=True)

    def writable(self, fatal_free_bytes: int) -> bool:
        try:
            if shutil.disk_usage(self.root).free < fatal_free_bytes:
                return False
            descriptor, raw_path = tempfile.mkstemp(prefix=".write-probe-", dir=self.staging_root)
            os.close(descriptor)
            probe = Path(raw_path)
            probe.unlink()
        except OSError:
            return False
        return True

    def new_staging_directory(self) -> Path:
        raw_path = tempfile.mkdtemp(prefix="artifact-", dir=self.staging_root)
        staging = Path(raw_path)
        staging.chmod(0o700)
        return staging

    def entry_path(self, lora_id: str, artifact_sha256: str) -> Path:
        return self.adapters_root / lora_id / artifact_sha256

    def publish(self, staging: Path, lora_id: str, artifact_sha256: str) -> Path:
        self._require_staging_child(staging)
        parent = self.adapters_root / lora_id
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        parent.chmod(0o700)
        destination = self.entry_path(lora_id, artifact_sha256)
        if destination.exists():
            raise FileExistsError(destination)
        self._fsync_tree(staging)
        os.replace(staging, destination)
        self._fsync_directory(parent)
        return destination

    def remove_staging(self, staging: Path) -> None:
        self._require_staging_child(staging)
        if staging.is_symlink():
            staging.unlink(missing_ok=True)
        elif staging.exists():
            shutil.rmtree(staging)

    def remove_entry(self, lora_id: str, artifact_sha256: str) -> None:
        entry = self.entry_path(lora_id, artifact_sha256)
        expected_parent = self.adapters_root / lora_id
        if entry.parent != expected_parent:
            raise ValueError("cache entry escaped the configured adapters root")
        if entry.is_symlink():
            entry.unlink(missing_ok=True)
        elif entry.exists():
            shutil.rmtree(entry)
        if expected_parent.exists() and not any(expected_parent.iterdir()):
            expected_parent.rmdir()

    def touch(self, entry: Path) -> None:
        entry.touch(exist_ok=True)

    def entries(self) -> list[CacheEntry]:
        result: list[CacheEntry] = []
        if not self.adapters_root.exists():
            return result
        for lora_directory in self.adapters_root.iterdir():
            if not lora_directory.is_dir() or lora_directory.is_symlink():
                continue
            for artifact_directory in lora_directory.iterdir():
                if not artifact_directory.is_dir() or artifact_directory.is_symlink():
                    continue
                stat = artifact_directory.stat()
                result.append(
                    CacheEntry(
                        lora_id=lora_directory.name,
                        artifact_sha256=artifact_directory.name,
                        path=artifact_directory,
                        size_bytes=self.directory_size(artifact_directory),
                        last_used=stat.st_mtime,
                    )
                )
        return result

    @staticmethod
    def directory_size(path: Path) -> int:
        total = 0
        for child in path.rglob("*"):
            if child.is_file() and not child.is_symlink():
                total += child.stat().st_size
        return total

    @staticmethod
    def sha256_file(path: Path) -> tuple[int, str]:
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                size += len(chunk)
                digest.update(chunk)
        return size, digest.hexdigest()

    @staticmethod
    def write_control_file(directory: Path, filename: str, data: bytes) -> Path:
        target = directory / filename
        CacheManager._write_bytes_exclusive(target, data)
        return target

    @staticmethod
    def _write_bytes_exclusive(path: Path, data: bytes) -> None:
        with path.open("xb") as handle:
            path.chmod(0o600)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())

    def _remove_abandoned_staging(self) -> None:
        for child in self.staging_root.iterdir():
            if child.is_symlink() or child.is_file():
                child.unlink(missing_ok=True)
            elif child.is_dir():
                shutil.rmtree(child)

    def _require_staging_child(self, staging: Path) -> None:
        if staging.parent != self.staging_root:
            raise ValueError("staging directory escaped the configured cache root")

    @staticmethod
    def _fsync_tree(root: Path) -> None:
        for path in root.rglob("*"):
            if path.is_file() and not path.is_symlink():
                descriptor = os.open(path, os.O_RDONLY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
        CacheManager._fsync_directory(root)

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def now() -> float:
        return time.time()
