"""Bounded dataset loading through the exact frozen T0-02 validator."""

from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import dataclass
from typing import Any, Protocol, cast

from training_worker.contracts import JobMessage
from training_worker.ports import ObjectStorePort

MAX_PROFILE_RECORDS = 10_000


class DatasetValidationError(RuntimeError):
    """Raised before trainer invocation for any invalid dataset."""


class DatasetValidator(Protocol):
    def validate(
        self,
        *,
        raw_bytes: bytes,
        processed_bytes: bytes,
        manifest_bytes: bytes,
        configured_bucket: str,
    ) -> None:
        """Validate all T0-02 cross-document invariants."""
        ...


class FrozenT0DatasetValidator:
    """Call the read-only frozen validator shipped beside the worker image."""

    def __init__(self, module_name: str = "validate_dataset_contracts") -> None:
        self._module_name = module_name

    def validate(
        self,
        *,
        raw_bytes: bytes,
        processed_bytes: bytes,
        manifest_bytes: bytes,
        configured_bucket: str,
    ) -> None:
        try:
            module = importlib.import_module(self._module_name)
            validator = module.validate_dataset_bundle
            validator(
                raw_bytes=raw_bytes,
                processed_bytes=processed_bytes,
                manifest_bytes=manifest_bytes,
                configured_bucket=configured_bucket,
            )
        except Exception:
            raise DatasetValidationError("dataset failed the frozen T0-02 validator") from None


@dataclass(frozen=True, slots=True)
class DatasetReadLimits:
    max_raw_bytes: int
    max_processed_bytes: int
    max_manifest_bytes: int = 1_048_576

    def __post_init__(self) -> None:
        for label, value in {
            "max_raw_bytes": self.max_raw_bytes,
            "max_processed_bytes": self.max_processed_bytes,
            "max_manifest_bytes": self.max_manifest_bytes,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{label} must be a positive integer")
        if self.max_manifest_bytes > 1_048_576:
            raise ValueError("max_manifest_bytes exceeds the T0 limit")


@dataclass(frozen=True, slots=True)
class ValidatedDataset:
    processed_bytes: bytes
    processed_sha256: str
    record_count: int
    dataset_version: str
    synthetic_fixture: bool


class DatasetLoader:
    def __init__(
        self,
        *,
        store: ObjectStorePort,
        validator: DatasetValidator,
        configured_bucket: str,
        limits: DatasetReadLimits,
        allow_synthetic_fixture: bool = False,
    ) -> None:
        self._store = store
        self._validator = validator
        self._configured_bucket = configured_bucket
        self._limits = limits
        self._allow_synthetic_fixture = allow_synthetic_fixture

    def load(self, job: JobMessage) -> ValidatedDataset:
        dataset_prefix = job.dataset_s3_uri.removesuffix("processed.jsonl")
        raw_bytes = self._store.read_bytes(
            f"{dataset_prefix}raw.jsonl",
            max_bytes=self._limits.max_raw_bytes,
        )
        processed_bytes = self._store.read_bytes(
            job.dataset_s3_uri,
            max_bytes=self._limits.max_processed_bytes,
        )
        manifest_bytes = self._store.read_bytes(
            f"{dataset_prefix}dataset_manifest.json",
            max_bytes=self._limits.max_manifest_bytes,
        )
        self._validator.validate(
            raw_bytes=raw_bytes,
            processed_bytes=processed_bytes,
            manifest_bytes=manifest_bytes,
            configured_bucket=self._configured_bucket,
        )
        try:
            manifest_value = json.loads(manifest_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise DatasetValidationError("validated manifest could not be parsed") from None
        if not isinstance(manifest_value, dict):
            raise DatasetValidationError("validated manifest must be an object")
        manifest = cast(dict[str, Any], manifest_value)
        dataset_version = manifest.get("datasetVersion")
        if not isinstance(dataset_version, str):
            raise DatasetValidationError("validated manifest datasetVersion is invalid")
        synthetic_fixture = dataset_version.startswith("fixture-")
        if synthetic_fixture and not self._allow_synthetic_fixture:
            raise DatasetValidationError("synthetic fixture dataset is disabled")
        record_count = len(processed_bytes.splitlines())
        if not 1 <= record_count <= MAX_PROFILE_RECORDS:
            raise DatasetValidationError("dataset record count exceeds the frozen Training profile")
        return ValidatedDataset(
            processed_bytes=processed_bytes,
            processed_sha256=hashlib.sha256(processed_bytes).hexdigest(),
            record_count=record_count,
            dataset_version=dataset_version,
            synthetic_fixture=synthetic_fixture,
        )
