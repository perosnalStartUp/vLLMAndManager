from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from adapter_manager.source import S3ArtifactSource, SourceTooLarge, parse_s3_uri


class FakeS3Client:
    def __init__(self, objects: dict[tuple[str, str], bytes]) -> None:
        self.objects = objects
        self.calls: list[tuple[str, str]] = []

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.calls.append((Bucket, Key))
        value = self.objects[(Bucket, Key)]
        return {"ContentLength": len(value), "Body": io.BytesIO(value)}


@pytest.mark.asyncio
async def test_s3_source_reads_and_streams_only_the_exact_trusted_object(tmp_path: Path) -> None:
    client = FakeS3Client({("fixture-bucket", "adapters/file"): b"payload"})
    source = S3ArtifactSource(region="us-east-1", timeout_seconds=2, client=client)
    uri = "s3://fixture-bucket/adapters/file"

    value = await source.read_bytes(uri, max_bytes=7)
    destination = tmp_path / "download"
    result = await source.download(uri, destination, max_bytes=7)

    assert value == b"payload"
    assert destination.read_bytes() == b"payload"
    assert result.size_bytes == 7
    assert len(client.calls) == 2


@pytest.mark.asyncio
async def test_s3_source_enforces_content_length_before_download(tmp_path: Path) -> None:
    client = FakeS3Client({("fixture-bucket", "adapters/file"): b"too-large"})
    source = S3ArtifactSource(region="us-east-1", timeout_seconds=2, client=client)

    with pytest.raises(SourceTooLarge):
        await source.download(
            "s3://fixture-bucket/adapters/file",
            tmp_path / "download",
            max_bytes=3,
        )

    assert not (tmp_path / "download").exists()


@pytest.mark.parametrize(
    "uri",
    [
        "https://fixture-bucket/adapters/file",
        "s3://fixture-bucket/adapters/../file",
        "s3://fixture-bucket/adapters//file",
        "s3://fixture-bucket/adapters/%2e%2e/file",
        "s3://fixture-bucket/adapters/file?versionId=untrusted",
    ],
)
def test_s3_parser_rejects_noncanonical_locations(uri: str) -> None:
    with pytest.raises(ValueError):
        parse_s3_uri(uri)
