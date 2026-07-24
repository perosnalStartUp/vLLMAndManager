from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast
from urllib.parse import urlsplit

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError


class SourceError(Exception):
    """Base class for trusted artifact-source failures."""


class SourceNotFound(SourceError):
    pass


class SourceForbidden(SourceError):
    pass


class SourceTooLarge(SourceError):
    pass


class SourceTransient(SourceError):
    pass


@dataclass(frozen=True, slots=True)
class S3Location:
    bucket: str
    key: str


@dataclass(frozen=True, slots=True)
class DownloadResult:
    size_bytes: int
    sha256: str


def parse_s3_uri(uri: str, *, require_prefix: bool = False) -> S3Location:
    parsed = urlsplit(uri)
    key = parsed.path.lstrip("/")
    if (
        parsed.scheme != "s3"
        or not parsed.netloc
        or not key
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
        or "\\" in key
        or "%" in key
        or "//" in key
    ):
        raise ValueError("S3 URI is not canonical")
    if any(segment in {"", ".", ".."} for segment in key.rstrip("/").split("/")):
        raise ValueError("S3 URI contains an unsafe path segment")
    if require_prefix and not uri.endswith("/"):
        raise ValueError("S3 artifact prefix must end in /")
    return S3Location(bucket=parsed.netloc, key=key)


class ArtifactSource(Protocol):
    async def read_bytes(self, uri: str, *, max_bytes: int) -> bytes: ...

    async def download(self, uri: str, destination: Path, *, max_bytes: int) -> DownloadResult: ...


class S3ArtifactSource:
    def __init__(self, *, region: str, timeout_seconds: float, client: Any | None = None) -> None:
        config = Config(
            connect_timeout=timeout_seconds,
            read_timeout=timeout_seconds,
            retries={"max_attempts": 3, "mode": "standard"},
        )
        self._client = client or boto3.client("s3", region_name=region, config=config)
        self._timeout_seconds = timeout_seconds

    async def read_bytes(self, uri: str, *, max_bytes: int) -> bytes:
        location = parse_s3_uri(uri)
        try:
            async with asyncio.timeout(self._timeout_seconds):
                return await asyncio.to_thread(self._read_bytes_sync, location, max_bytes)
        except TimeoutError as error:
            raise SourceTransient("S3 read timed out") from error

    async def download(self, uri: str, destination: Path, *, max_bytes: int) -> DownloadResult:
        location = parse_s3_uri(uri)
        try:
            async with asyncio.timeout(self._timeout_seconds):
                return await asyncio.to_thread(
                    self._download_sync,
                    location,
                    destination,
                    max_bytes,
                )
        except TimeoutError as error:
            raise SourceTransient("S3 download timed out") from error

    def _read_bytes_sync(self, location: S3Location, max_bytes: int) -> bytes:
        response = self._get_object(location)
        content_length = response.get("ContentLength")
        if isinstance(content_length, int) and content_length > max_bytes:
            response["Body"].close()
            raise SourceTooLarge("S3 object exceeds the configured byte limit")

        body = response["Body"]
        result = bytearray()
        try:
            while True:
                chunk = body.read(min(1024 * 1024, max_bytes + 1 - len(result)))
                if not chunk:
                    break
                result.extend(chunk)
                if len(result) > max_bytes:
                    raise SourceTooLarge("S3 object exceeds the configured byte limit")
        finally:
            body.close()
        return bytes(result)

    def _download_sync(
        self,
        location: S3Location,
        destination: Path,
        max_bytes: int,
    ) -> DownloadResult:
        response = self._get_object(location)
        content_length = response.get("ContentLength")
        if isinstance(content_length, int) and content_length > max_bytes:
            response["Body"].close()
            raise SourceTooLarge("S3 object exceeds the configured byte limit")

        digest = hashlib.sha256()
        size_bytes = 0
        body = response["Body"]
        try:
            with destination.open("xb") as output:
                destination.chmod(0o600)
                while True:
                    chunk = body.read(1024 * 1024)
                    if not chunk:
                        break
                    size_bytes += len(chunk)
                    if size_bytes > max_bytes:
                        raise SourceTooLarge("S3 object exceeds the configured byte limit")
                    output.write(chunk)
                    digest.update(chunk)
                output.flush()
            return DownloadResult(size_bytes=size_bytes, sha256=digest.hexdigest())
        finally:
            body.close()

    def _get_object(self, location: S3Location) -> dict[str, Any]:
        try:
            return cast(
                dict[str, Any],
                self._client.get_object(Bucket=location.bucket, Key=location.key),
            )
        except ClientError as error:
            code = str(error.response.get("Error", {}).get("Code", ""))
            if code in {"NoSuchKey", "404", "NotFound"}:
                raise SourceNotFound("S3 object is not present") from error
            if code in {"AccessDenied", "403"}:
                raise SourceForbidden("S3 object access was denied") from error
            raise SourceTransient("S3 get_object failed") from error
        except BotoCoreError as error:
            raise SourceTransient("S3 get_object failed") from error
