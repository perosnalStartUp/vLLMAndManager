from __future__ import annotations

import stat
from pathlib import Path

import pytest

from dataset_builder.filesystem import (
    InvalidRelativePath,
    LocalBundlePublisher,
    LocalOutputWriter,
    LocalSourceReader,
    OutputAlreadyExists,
    PublicationInProgress,
    SourceTooLarge,
)
from dataset_builder.ports import BundlePublisher, OutputWriter, SourceReader


def test_local_adapters_implement_the_io_ports(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    source_root.mkdir()

    assert isinstance(LocalSourceReader(source_root), SourceReader)
    assert isinstance(LocalOutputWriter(tmp_path / "output"), OutputWriter)
    assert isinstance(LocalBundlePublisher(tmp_path / "bundles"), BundlePublisher)


def test_source_reader_returns_exact_bounded_bytes(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    source_root.mkdir()
    expected = b"\x00exact\r\nbytes\xff"
    (source_root / "sample.md").write_bytes(expected)
    reader = LocalSourceReader(source_root)

    assert reader.read_bytes("sample.md", max_bytes=len(expected)) == expected

    with pytest.raises(SourceTooLarge, match="exceeds the configured byte limit"):
        reader.read_bytes("sample.md", max_bytes=len(expected) - 1)


@pytest.mark.parametrize("invalid_limit", [0, -1, True])
def test_source_reader_requires_a_positive_integer_limit(
    tmp_path: Path,
    invalid_limit: int,
) -> None:
    source_root = tmp_path / "source"
    source_root.mkdir()
    (source_root / "sample.md").write_bytes(b"x")
    reader = LocalSourceReader(source_root)

    with pytest.raises(ValueError, match="max_bytes must be a positive integer"):
        reader.read_bytes("sample.md", max_bytes=invalid_limit)


@pytest.mark.parametrize(
    "invalid_path",
    [
        "",
        "/absolute.md",
        "../escape.md",
        "a/../escape.md",
        "a/./sample.md",
        "a//sample.md",
        "a\\sample.md",
        "directory/",
    ],
)
def test_source_reader_rejects_noncanonical_paths(
    tmp_path: Path,
    invalid_path: str,
) -> None:
    source_root = tmp_path / "source"
    source_root.mkdir()
    reader = LocalSourceReader(source_root)

    with pytest.raises(InvalidRelativePath):
        reader.read_bytes(invalid_path, max_bytes=1)


def test_source_reader_rejects_symlink_escape(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    source_root.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_bytes(b"private")
    (source_root / "linked.md").symlink_to(outside)

    with pytest.raises(InvalidRelativePath, match="escaped"):
        LocalSourceReader(source_root).read_bytes("linked.md", max_bytes=100)


def test_output_writer_atomically_creates_private_immutable_bytes(
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "output"
    writer = LocalOutputWriter(output_root)
    destination = writer.write_new_bytes("dataset/v1/raw.jsonl", b"{}\n")

    assert destination.read_bytes() == b"{}\n"
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600
    assert not list(destination.parent.glob(".dataset-builder-*"))

    with pytest.raises(OutputAlreadyExists, match="already exists"):
        writer.write_new_bytes("dataset/v1/raw.jsonl", b"changed\n")
    assert destination.read_bytes() == b"{}\n"


def test_output_writer_rejects_traversal_and_symlink_escape(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    output_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (output_root / "linked").symlink_to(outside, target_is_directory=True)
    writer = LocalOutputWriter(output_root)

    with pytest.raises(InvalidRelativePath):
        writer.write_new_bytes("../escape.json", b"unsafe")
    with pytest.raises(InvalidRelativePath, match="escaped"):
        writer.write_new_bytes("linked/escape.json", b"unsafe")
    assert not (outside / "escape.json").exists()


def test_bundle_publisher_atomically_creates_private_immutable_directory(
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "output"
    publisher = LocalBundlePublisher(output_root)
    destination = publisher.publish_new_bundle(
        "datasets/fixture-v1",
        {
            "dataset_manifest.json": b"{}\n",
            "nested/processed.jsonl": b'{"pair":1}\n',
        },
    )

    assert destination == output_root / "datasets" / "fixture-v1"
    assert (destination / "dataset_manifest.json").read_bytes() == b"{}\n"
    assert (destination / "nested" / "processed.jsonl").read_bytes() == b'{"pair":1}\n'
    assert stat.S_IMODE(destination.stat().st_mode) == 0o700
    assert stat.S_IMODE((destination / "dataset_manifest.json").stat().st_mode) == 0o600
    assert not list(destination.parent.glob(".*.staging-*"))
    assert not list(destination.parent.glob(".*.publish.lock"))

    with pytest.raises(OutputAlreadyExists, match="already exists"):
        publisher.publish_new_bundle(
            "datasets/fixture-v1",
            {"dataset_manifest.json": b"changed\n"},
        )
    assert (destination / "dataset_manifest.json").read_bytes() == b"{}\n"


def test_bundle_publisher_cleans_staging_after_a_write_failure(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    publisher = LocalBundlePublisher(output_root)

    with pytest.raises(FileExistsError):
        publisher.publish_new_bundle(
            "datasets/fixture-v1",
            {
                "conflict": b"file",
                "conflict/nested.json": b"cannot-create",
            },
        )

    destination_parent = output_root / "datasets"
    assert not (destination_parent / "fixture-v1").exists()
    assert not list(destination_parent.glob(".*.staging-*"))
    assert not list(destination_parent.glob(".*.publish.lock"))


def test_bundle_publisher_rejects_an_existing_destination_lock(tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    destination_parent = output_root / "datasets"
    destination_parent.mkdir(parents=True)
    (destination_parent / ".fixture-v1.publish.lock").write_bytes(b"")

    with pytest.raises(PublicationInProgress, match="another publisher"):
        LocalBundlePublisher(output_root).publish_new_bundle(
            "datasets/fixture-v1",
            {"dataset_manifest.json": b"{}\n"},
        )
    assert not (destination_parent / "fixture-v1").exists()
