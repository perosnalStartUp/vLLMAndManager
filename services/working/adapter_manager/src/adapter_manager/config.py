from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal
from urllib.parse import urlsplit

AuthMode = Literal["private-http-no-secret", "https-bearer"]


class ConfigurationError(ValueError):
    """Raised when required runtime configuration is missing or unsafe."""


@dataclass(frozen=True, slots=True)
class Settings:
    """Trusted runtime configuration.

    Capacity and timeout values are mandatory. They are deployment inputs, not production
    defaults, until W2/W4 measurements establish appropriate values.
    """

    aws_region: str
    adapter_s3_bucket: str
    adapter_s3_prefix: str
    model_manifest_s3_uri: str
    vllm_internal_base_url: str
    auth_mode: AuthMode
    working_api_key_secret_id: str | None
    w0_contract_root: Path
    cache_root: Path
    max_lora_rank: int
    max_manifest_bytes: int
    max_artifact_bytes: int
    max_cache_bytes: int
    max_output_tokens: int
    request_concurrency: int
    request_queue_limit: int
    load_concurrency: int
    download_timeout_seconds: float
    vllm_timeout_seconds: float
    disk_fatal_free_bytes: int

    _BUCKET_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")
    _PREFIX_SEGMENT_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]+$")

    def __post_init__(self) -> None:
        if not self.aws_region.strip():
            raise ConfigurationError("AWS_REGION must be non-empty")
        if self._BUCKET_PATTERN.fullmatch(self.adapter_s3_bucket) is None:
            raise ConfigurationError("ADAPTER_S3_BUCKET is not a canonical S3 bucket name")
        self._validate_prefix(self.adapter_s3_prefix)
        self._validate_s3_uri(self.model_manifest_s3_uri, "MODEL_MANIFEST_S3_URI")

        parsed_vllm = urlsplit(self.vllm_internal_base_url)
        if parsed_vllm.scheme not in {"http", "https"} or not parsed_vllm.netloc:
            raise ConfigurationError("VLLM_INTERNAL_BASE_URL must be an absolute HTTP(S) URL")
        if (
            parsed_vllm.query
            or parsed_vllm.fragment
            or parsed_vllm.username
            or parsed_vllm.password
        ):
            raise ConfigurationError(
                "VLLM_INTERNAL_BASE_URL cannot contain credentials/query/fragment"
            )
        if parsed_vllm.path not in {"", "/"}:
            raise ConfigurationError("VLLM_INTERNAL_BASE_URL cannot contain a path")

        if self.auth_mode == "private-http-no-secret":
            if self.working_api_key_secret_id is not None:
                raise ConfigurationError(
                    "WORKING_API_KEY_SECRET_ID must be unset in private-http-no-secret mode"
                )
        elif self.auth_mode == "https-bearer":
            if not self.working_api_key_secret_id:
                raise ConfigurationError(
                    "WORKING_API_KEY_SECRET_ID is required in https-bearer mode"
                )
        else:
            raise ConfigurationError("WORKING_AUTH_MODE is unsupported")

        positive_ints = {
            "WORKING_MAX_LORA_RANK": self.max_lora_rank,
            "WORKING_MAX_MANIFEST_BYTES": self.max_manifest_bytes,
            "WORKING_MAX_ARTIFACT_BYTES": self.max_artifact_bytes,
            "WORKING_MAX_CACHE_BYTES": self.max_cache_bytes,
            "WORKING_MAX_OUTPUT_TOKENS": self.max_output_tokens,
            "WORKING_REQUEST_CONCURRENCY": self.request_concurrency,
            "WORKING_REQUEST_QUEUE_LIMIT": self.request_queue_limit,
            "WORKING_LOAD_CONCURRENCY": self.load_concurrency,
            "WORKING_DISK_FATAL_FREE_BYTES": self.disk_fatal_free_bytes,
        }
        for name, value in positive_ints.items():
            if value <= 0:
                raise ConfigurationError(f"{name} must be positive")
        if self.max_manifest_bytes >= self.max_artifact_bytes:
            raise ConfigurationError(
                "WORKING_MAX_MANIFEST_BYTES must be smaller than WORKING_MAX_ARTIFACT_BYTES"
            )
        if self.max_artifact_bytes > self.max_cache_bytes:
            raise ConfigurationError(
                "WORKING_MAX_ARTIFACT_BYTES cannot exceed WORKING_MAX_CACHE_BYTES"
            )
        if self.max_artifact_bytes + (2 * self.max_manifest_bytes) > self.max_cache_bytes:
            raise ConfigurationError(
                "WORKING_MAX_CACHE_BYTES must fit one artifact plus READY and manifest controls"
            )
        if self.download_timeout_seconds <= 0 or self.vllm_timeout_seconds <= 0:
            raise ConfigurationError("runtime timeouts must be positive")
        if not self.w0_contract_root.is_absolute():
            raise ConfigurationError("WORKING_W0_CONTRACT_ROOT must be an absolute path")
        if not self.cache_root.is_absolute():
            raise ConfigurationError("WORKING_CACHE_ROOT must be an absolute path")

    @classmethod
    def from_env(cls) -> Settings:
        def required(name: str) -> str:
            value = os.environ.get(name)
            if value is None or not value.strip():
                raise ConfigurationError(f"{name} is required")
            return value

        def required_int(name: str) -> int:
            raw = required(name)
            try:
                return int(raw)
            except ValueError as error:
                raise ConfigurationError(f"{name} must be an integer") from error

        def required_float(name: str) -> float:
            raw = required(name)
            try:
                return float(raw)
            except ValueError as error:
                raise ConfigurationError(f"{name} must be a number") from error

        auth_mode_raw = required("WORKING_AUTH_MODE")
        if auth_mode_raw not in {"private-http-no-secret", "https-bearer"}:
            raise ConfigurationError("WORKING_AUTH_MODE is unsupported")
        auth_mode: AuthMode = auth_mode_raw  # type: ignore[assignment]

        secret_id = os.environ.get("WORKING_API_KEY_SECRET_ID")
        if secret_id is not None and not secret_id.strip():
            secret_id = None

        return cls(
            aws_region=required("AWS_REGION"),
            adapter_s3_bucket=required("ADAPTER_S3_BUCKET"),
            adapter_s3_prefix=required("ADAPTER_S3_PREFIX"),
            model_manifest_s3_uri=required("MODEL_MANIFEST_S3_URI"),
            vllm_internal_base_url=required("VLLM_INTERNAL_BASE_URL").rstrip("/"),
            auth_mode=auth_mode,
            working_api_key_secret_id=secret_id,
            w0_contract_root=Path(required("WORKING_W0_CONTRACT_ROOT")),
            cache_root=Path(required("WORKING_CACHE_ROOT")),
            max_lora_rank=required_int("WORKING_MAX_LORA_RANK"),
            max_manifest_bytes=required_int("WORKING_MAX_MANIFEST_BYTES"),
            max_artifact_bytes=required_int("WORKING_MAX_ARTIFACT_BYTES"),
            max_cache_bytes=required_int("WORKING_MAX_CACHE_BYTES"),
            max_output_tokens=required_int("WORKING_MAX_OUTPUT_TOKENS"),
            request_concurrency=required_int("WORKING_REQUEST_CONCURRENCY"),
            request_queue_limit=required_int("WORKING_REQUEST_QUEUE_LIMIT"),
            load_concurrency=required_int("WORKING_LOAD_CONCURRENCY"),
            download_timeout_seconds=required_float("WORKING_DOWNLOAD_TIMEOUT_SECONDS"),
            vllm_timeout_seconds=required_float("WORKING_VLLM_TIMEOUT_SECONDS"),
            disk_fatal_free_bytes=required_int("WORKING_DISK_FATAL_FREE_BYTES"),
        )

    @classmethod
    def _validate_prefix(cls, value: str) -> None:
        if not value or value.startswith("/") or not value.endswith("/"):
            raise ConfigurationError("ADAPTER_S3_PREFIX must be a relative prefix ending in /")
        if "//" in value or "\\" in value or "%" in value:
            raise ConfigurationError("ADAPTER_S3_PREFIX is not canonical")
        segments = value[:-1].split("/")
        if not segments or any(
            segment in {".", ".."} or cls._PREFIX_SEGMENT_PATTERN.fullmatch(segment) is None
            for segment in segments
        ):
            raise ConfigurationError("ADAPTER_S3_PREFIX contains an unsafe segment")

    @classmethod
    def _validate_s3_uri(cls, value: str, name: str) -> None:
        parsed = urlsplit(value)
        if (
            parsed.scheme != "s3"
            or not parsed.netloc
            or not parsed.path.lstrip("/")
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
        ):
            raise ConfigurationError(f"{name} must be a canonical s3://bucket/key URI")
