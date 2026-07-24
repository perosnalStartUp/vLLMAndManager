from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adapter_manager.api_models import LoadLoraRequest
from adapter_manager.cache import CacheManager
from adapter_manager.config import Settings
from adapter_manager.contracts import (
    REQUIRED_ARTIFACT_FILES,
    ContractValidator,
    ValidatedPublication,
    strict_json_object,
)
from adapter_manager.errors import AdapterManagerError, ErrorCode
from adapter_manager.source import (
    ArtifactSource,
    SourceForbidden,
    SourceNotFound,
    SourceTooLarge,
    SourceTransient,
    parse_s3_uri,
)

CONTROL_FILES = ("artifact_manifest.json", "READY")
COMPLETE_CACHE_FILES = frozenset((*REQUIRED_ARTIFACT_FILES, *CONTROL_FILES))


@dataclass(frozen=True, slots=True)
class MaterializedArtifact:
    publication: ValidatedPublication
    local_path: Path
    cache_status: str


class ArtifactMaterializer:
    def __init__(
        self,
        settings: Settings,
        source: ArtifactSource,
        cache: CacheManager,
        validator: ContractValidator,
    ) -> None:
        self.settings = settings
        self.source = source
        self.cache = cache
        self.validator = validator

    async def materialize(
        self,
        request: LoadLoraRequest,
        model_manifest: dict[str, Any],
    ) -> MaterializedArtifact:
        self._validate_preliminary_prefix(request.lora_path)
        ready_bytes = await self._read_control(request.lora_path + "READY", ready=True)
        manifest_bytes = await self._read_control(
            request.lora_path + "artifact_manifest.json",
            ready=False,
        )
        publication = self.validator.validate_publication(
            request,
            ready_bytes,
            manifest_bytes,
            model_manifest,
            max_lora_rank=self.settings.max_lora_rank,
            max_artifact_bytes=self.settings.max_artifact_bytes,
        )
        self._validate_canonical_prefix(request.lora_path, publication)

        final_path = self.cache.entry_path(publication.lora_id, publication.artifact_sha256)
        if final_path.exists():
            try:
                self._validate_local_entry(final_path, request, model_manifest)
            except AdapterManagerError:
                self.cache.remove_entry(publication.lora_id, publication.artifact_sha256)
            else:
                self.cache.touch(final_path)
                return MaterializedArtifact(publication, final_path, "hit")

        staging = self.cache.new_staging_directory()
        try:
            self.cache.write_control_file(staging, "READY", ready_bytes)
            self.cache.write_control_file(
                staging,
                "artifact_manifest.json",
                publication.manifest_bytes,
            )
            for filename in REQUIRED_ARTIFACT_FILES:
                descriptor = publication.files[filename]
                result = await self._download_artifact_file(
                    request.lora_path + filename,
                    staging / filename,
                    max_bytes=descriptor["sizeBytes"],
                )
                if (
                    result.size_bytes != descriptor["sizeBytes"]
                    or result.sha256 != descriptor["sha256"]
                ):
                    raise AdapterManagerError(
                        ErrorCode.ARTIFACT_CORRUPT,
                        f"{filename} size or checksum does not match the artifact manifest",
                    )
            self._validate_payload_files(staging, publication)
            try:
                final_path = self.cache.publish(
                    staging,
                    publication.lora_id,
                    publication.artifact_sha256,
                )
            except FileExistsError:
                self.cache.remove_staging(staging)
                final_path = self.cache.entry_path(
                    publication.lora_id,
                    publication.artifact_sha256,
                )
                self._validate_local_entry(final_path, request, model_manifest)
            return MaterializedArtifact(publication, final_path, "downloaded")
        except BaseException:
            if staging.exists() or staging.is_symlink():
                self.cache.remove_staging(staging)
            raise

    def _validate_local_entry(
        self,
        entry: Path,
        request: LoadLoraRequest,
        model_manifest: dict[str, Any],
    ) -> ValidatedPublication:
        if entry.is_symlink() or not entry.is_dir():
            raise AdapterManagerError(ErrorCode.ARTIFACT_CORRUPT, "cache entry is unsafe")
        actual_names = frozenset(child.name for child in entry.iterdir())
        if actual_names != COMPLETE_CACHE_FILES:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_CORRUPT,
                "cache entry file allowlist differs from the frozen W0 contract",
            )
        for child in entry.iterdir():
            if child.is_symlink() or not child.is_file():
                raise AdapterManagerError(
                    ErrorCode.ARTIFACT_CORRUPT,
                    "cache entry contains a non-regular file",
                )

        ready_bytes = (entry / "READY").read_bytes()
        manifest_bytes = (entry / "artifact_manifest.json").read_bytes()
        publication = self.validator.validate_publication(
            request,
            ready_bytes,
            manifest_bytes,
            model_manifest,
            max_lora_rank=self.settings.max_lora_rank,
            max_artifact_bytes=self.settings.max_artifact_bytes,
        )
        for filename in REQUIRED_ARTIFACT_FILES:
            size_bytes, sha256 = self.cache.sha256_file(entry / filename)
            descriptor = publication.files[filename]
            if size_bytes != descriptor["sizeBytes"] or sha256 != descriptor["sha256"]:
                raise AdapterManagerError(
                    ErrorCode.ARTIFACT_CORRUPT,
                    f"cached {filename} size or checksum is invalid",
                )
        self._validate_payload_files(entry, publication)
        return publication

    async def _read_control(self, uri: str, *, ready: bool) -> bytes:
        try:
            return await self.source.read_bytes(uri, max_bytes=self.settings.max_manifest_bytes)
        except SourceNotFound as error:
            code = ErrorCode.ADAPTER_NOT_READY if ready else ErrorCode.ARTIFACT_CORRUPT
            raise AdapterManagerError(
                code,
                "adapter publication is not committed" if ready else "artifact manifest is missing",
            ) from error
        except SourceForbidden as error:
            raise AdapterManagerError(
                ErrorCode.ADAPTER_SOURCE_FORBIDDEN,
                "configured artifact source denied access",
            ) from error
        except SourceTooLarge as error:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_CORRUPT,
                "artifact control file exceeds the configured byte limit",
            ) from error
        except SourceTransient as error:
            raise AdapterManagerError(
                ErrorCode.ADAPTER_LOAD_FAILED,
                "artifact source is temporarily unavailable",
            ) from error

    async def _download_artifact_file(
        self,
        uri: str,
        destination: Path,
        *,
        max_bytes: int,
    ) -> Any:
        try:
            return await self.source.download(uri, destination, max_bytes=max_bytes)
        except SourceNotFound as error:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_CORRUPT,
                "READY references a missing artifact file",
            ) from error
        except SourceForbidden as error:
            raise AdapterManagerError(
                ErrorCode.ADAPTER_SOURCE_FORBIDDEN,
                "configured artifact source denied access",
            ) from error
        except SourceTooLarge as error:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_CORRUPT,
                "artifact file exceeds its declared byte size",
            ) from error
        except SourceTransient as error:
            raise AdapterManagerError(
                ErrorCode.ADAPTER_LOAD_FAILED,
                "artifact source is temporarily unavailable",
            ) from error

    def _validate_preliminary_prefix(self, uri: str) -> None:
        try:
            location = parse_s3_uri(uri, require_prefix=True)
        except ValueError as error:
            raise AdapterManagerError(
                ErrorCode.ADAPTER_SOURCE_FORBIDDEN,
                "lora_path is not a canonical S3 artifact prefix",
            ) from error
        if location.bucket != self.settings.adapter_s3_bucket or not location.key.startswith(
            self.settings.adapter_s3_prefix
        ):
            raise AdapterManagerError(
                ErrorCode.ADAPTER_SOURCE_FORBIDDEN,
                "lora_path is outside the configured bucket and prefix",
            )

    def _validate_canonical_prefix(
        self,
        uri: str,
        publication: ValidatedPublication,
    ) -> None:
        expected = (
            f"s3://{self.settings.adapter_s3_bucket}/"
            f"{self.settings.adapter_s3_prefix}"
            f"{publication.user_id}/{publication.job_id}/{publication.artifact_version}/"
        )
        if uri != expected:
            raise AdapterManagerError(
                ErrorCode.ADAPTER_SOURCE_FORBIDDEN,
                "lora_path is not the canonical prefix for the published artifact",
            )

    @staticmethod
    def _validate_payload_files(directory: Path, publication: ValidatedPublication) -> None:
        config = strict_json_object(
            (directory / "adapter_config.json").read_bytes(),
            "adapter_config.json",
        )
        lora = publication.manifest["training"]["lora"]
        expected_config = {
            "r": lora["rank"],
            "lora_alpha": lora["alpha"],
            "lora_dropout": lora["dropout"],
        }
        for field, expected in expected_config.items():
            if config.get(field) != expected:
                raise AdapterManagerError(
                    ErrorCode.ARTIFACT_INCOMPATIBLE,
                    f"adapter_config.json {field} does not match the artifact manifest",
                )
        targets = config.get("target_modules")
        if not isinstance(targets, list) or set(targets) != set(lora["targetModules"]):
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_INCOMPATIBLE,
                "adapter_config.json target_modules do not match the artifact manifest",
            )
        if config.get("base_model_name_or_path") != publication.manifest["baseModel"]["repo"]:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_INCOMPATIBLE,
                "adapter_config.json base model does not match the artifact manifest",
            )
        if config.get("peft_type") != "LORA":
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_INCOMPATIBLE,
                "adapter_config.json peft_type must be LORA",
            )

        metrics = strict_json_object(
            (directory / "eval_metrics.json").read_bytes(),
            "eval_metrics.json",
        )
        ArtifactMaterializer._require_finite_json(metrics)
        ArtifactMaterializer._validate_safetensors(directory / "adapter_model.safetensors")

    @staticmethod
    def _require_finite_json(value: Any) -> None:
        if isinstance(value, float) and not math.isfinite(value):
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_CORRUPT,
                "eval_metrics.json contains a non-finite value",
            )
        if isinstance(value, dict):
            for child in value.values():
                ArtifactMaterializer._require_finite_json(child)
        elif isinstance(value, list):
            for child in value:
                ArtifactMaterializer._require_finite_json(child)

    @staticmethod
    def _validate_safetensors(path: Path) -> None:
        dtype_sizes = {
            "BOOL": 1,
            "U8": 1,
            "I8": 1,
            "F8_E4M3": 1,
            "F8_E5M2": 1,
            "I16": 2,
            "U16": 2,
            "F16": 2,
            "BF16": 2,
            "I32": 4,
            "U32": 4,
            "F32": 4,
            "F64": 8,
            "I64": 8,
            "U64": 8,
        }
        file_size = path.stat().st_size
        if file_size < 10:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_CORRUPT,
                "adapter_model.safetensors is too small",
            )
        with path.open("rb") as handle:
            header_size_bytes = handle.read(8)
            header_size = struct.unpack("<Q", header_size_bytes)[0]
            if header_size < 2 or header_size > min(16 * 1024 * 1024, file_size - 8):
                raise AdapterManagerError(
                    ErrorCode.ARTIFACT_CORRUPT,
                    "adapter_model.safetensors has an invalid header size",
                )
            header_bytes = handle.read(header_size)
        header = strict_json_object(header_bytes, "safetensors header")
        data_size = file_size - 8 - header_size
        ranges: list[tuple[int, int]] = []
        tensors = 0
        for name, descriptor in header.items():
            if name == "__metadata__":
                if not isinstance(descriptor, dict):
                    raise AdapterManagerError(
                        ErrorCode.ARTIFACT_CORRUPT,
                        "safetensors metadata must be an object",
                    )
                continue
            tensors += 1
            if not isinstance(descriptor, dict) or set(descriptor) != {
                "dtype",
                "shape",
                "data_offsets",
            }:
                raise AdapterManagerError(
                    ErrorCode.ARTIFACT_CORRUPT,
                    "safetensors tensor descriptor is invalid",
                )
            dtype = descriptor["dtype"]
            shape = descriptor["shape"]
            offsets = descriptor["data_offsets"]
            if dtype not in dtype_sizes:
                raise AdapterManagerError(
                    ErrorCode.ARTIFACT_CORRUPT,
                    "safetensors tensor dtype is unsupported",
                )
            if not isinstance(shape, list) or any(
                not isinstance(item, int) or isinstance(item, bool) or item < 0 for item in shape
            ):
                raise AdapterManagerError(
                    ErrorCode.ARTIFACT_CORRUPT,
                    "safetensors tensor shape is invalid",
                )
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or any(not isinstance(item, int) or isinstance(item, bool) for item in offsets)
            ):
                raise AdapterManagerError(
                    ErrorCode.ARTIFACT_CORRUPT,
                    "safetensors tensor offsets are invalid",
                )
            start, end = offsets
            if start < 0 or end < start or end > data_size:
                raise AdapterManagerError(
                    ErrorCode.ARTIFACT_CORRUPT,
                    "safetensors tensor offsets exceed the file",
                )
            elements = math.prod(shape)
            if end - start != elements * dtype_sizes[dtype]:
                raise AdapterManagerError(
                    ErrorCode.ARTIFACT_CORRUPT,
                    "safetensors tensor byte range does not match its shape",
                )
            ranges.append((start, end))
        if tensors == 0:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_CORRUPT,
                "adapter_model.safetensors contains no tensors",
            )
        ranges.sort()
        expected_start = 0
        for start, end in ranges:
            if start != expected_start:
                raise AdapterManagerError(
                    ErrorCode.ARTIFACT_CORRUPT,
                    "safetensors tensor byte ranges contain gaps or overlap",
                )
            expected_start = end
        if expected_start != data_size:
            raise AdapterManagerError(
                ErrorCode.ARTIFACT_CORRUPT,
                "safetensors data section contains unreferenced bytes",
            )
