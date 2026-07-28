#!/usr/bin/env python3
"""Build or verify the deterministic fake-only T1 tiny dataset fixture."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from dataset_builder.dataset import DatasetBundle, publish_dataset_bundle
from dataset_builder.filesystem import LocalBundlePublisher
from dataset_builder.fixture import build_tiny_fixture

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = PROJECT_ROOT / "fixtures"
FIXTURE_NAME = "tiny"


def verify_fixture(bundle: DatasetBundle) -> None:
    fixture_path = FIXTURE_ROOT / FIXTURE_NAME
    expected = bundle.files()
    actual_names = (
        {path.name for path in fixture_path.iterdir() if path.is_file()}
        if fixture_path.is_dir()
        else set()
    )
    if actual_names != set(expected):
        raise RuntimeError("tiny fixture file set differs from the deterministic build")
    for filename, expected_bytes in expected.items():
        if (fixture_path / filename).read_bytes() != expected_bytes:
            raise RuntimeError(f"{filename} differs from the deterministic build")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    mode = result.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    bundle = build_tiny_fixture()
    if args.write:
        publish_dataset_bundle(
            publisher=LocalBundlePublisher(FIXTURE_ROOT),
            relative_path=FIXTURE_NAME,
            bundle=bundle,
            allow_synthetic_fixture=True,
        )
        status = "written"
    else:
        verify_fixture(bundle)
        status = "verified"
    print(
        json.dumps(
            {
                "fileCount": len(bundle.files()),
                "fixture": FIXTURE_NAME,
                "status": status,
                "syntheticOnly": True,
            },
            separators=(",", ":"),
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
