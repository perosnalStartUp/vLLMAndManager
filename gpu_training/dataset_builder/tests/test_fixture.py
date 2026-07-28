from __future__ import annotations

from pathlib import Path

from dataset_builder.fixture import build_tiny_fixture

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = PROJECT_ROOT / "fixtures" / "tiny"


def test_checked_in_tiny_fixture_is_byte_reproducible() -> None:
    expected = build_tiny_fixture().files()
    actual_names = {path.name for path in FIXTURE_ROOT.iterdir() if path.is_file()}

    assert actual_names == set(expected)
    for filename, expected_bytes in expected.items():
        assert (FIXTURE_ROOT / filename).read_bytes() == expected_bytes
