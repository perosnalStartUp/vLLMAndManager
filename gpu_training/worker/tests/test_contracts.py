from __future__ import annotations

import json
from pathlib import Path

import pytest

from training_worker.contracts import (
    JOB_VERSION,
    MAX_MESSAGE_BYTES,
    JobContractError,
    parse_job_message,
    validate_bucket_name,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
T0_ROOT = REPOSITORY_ROOT / "contracts" / "t0"


def test_valid_frozen_job_is_typed_without_changing_exact_bytes(
    job_message_bytes: bytes,
) -> None:
    job = parse_job_message(job_message_bytes, "contract-fixture")

    assert job.schema_version == JOB_VERSION
    assert job.job_id == "00000000-0000-4000-8000-000000000001"
    assert job.dataset_id == "00000000-0000-4000-8000-000000000004"
    assert job.exact_bytes == job_message_bytes
    assert len(job.source_object_keys) == 1


@pytest.mark.parametrize(
    "filename",
    [
        "unknown-version.json",
        "wrong-adapter-prefix.json",
        "wrong-callback-job.json",
        "mismatched-source-dataset.json",
    ],
)
def test_t0_negative_job_fixtures_fail_before_ownership(filename: str) -> None:
    payload = (T0_ROOT / "examples" / "invalid" / filename).read_bytes()

    with pytest.raises(JobContractError):
        parse_job_message(payload, "contract-fixture")


def test_job_parser_bounds_raw_bytes_before_json_and_redacts_content() -> None:
    private = b"private-source-content"

    with pytest.raises(JobContractError, match="exceeds") as oversized:
        parse_job_message(private + b"x" * MAX_MESSAGE_BYTES, "contract-fixture")
    with pytest.raises(JobContractError, match="valid JSON") as malformed:
        parse_job_message(private, "contract-fixture")

    assert "private-source-content" not in str(oversized.value)
    assert "private-source-content" not in str(malformed.value)
    assert malformed.value.__cause__ is None


def test_unknown_fields_and_unconfigured_bucket_fail_closed(
    job_message_bytes: bytes,
) -> None:
    value = json.loads(job_message_bytes)
    value["unexpected"] = True

    with pytest.raises(JobContractError, match="fields differ"):
        parse_job_message(json.dumps(value).encode(), "contract-fixture")
    with pytest.raises(JobContractError, match="bucket is not configured"):
        parse_job_message(job_message_bytes, "other-bucket")
    with pytest.raises(ValueError, match="canonical S3 bucket"):
        validate_bucket_name("Invalid_Bucket")
