from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from dataset_builder.config import ConfigurationError
from dataset_builder.filesystem import LocalSourceReader
from dataset_builder.normalization import (
    MAX_PROFILE_SEQUENCE_TOKENS,
    MAX_T0_NORMALIZED_TEXT_BYTES,
    MAX_T0_RECORDS,
    MAX_T0_SOURCES,
    NormalizationLimits,
    NormalizationResult,
    PartialPublicationBlocked,
    RejectionCode,
    SourceDocument,
    SourceIdentity,
    SourceNormalizer,
    normalize_markdown_bytes,
    rejection_report,
    render_raw_jsonl,
)
from dataset_builder.tokenization import (
    TokenizationError,
    TokenizerIdentity,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT / "contracts" / "t0"))

from validate_dataset_contracts import (  # type: ignore[import-not-found] # noqa: E402
    validate_normalized_record,
    validate_source_lineage,
)

USER_ID = "00000000-0000-4000-8000-000000000002"
DATASET_ID = "00000000-0000-4000-8000-000000000004"
SOURCE_ID = "00000000-0000-4000-8000-000000000005"
OTHER_SOURCE_ID = "00000000-0000-4000-8000-000000000006"
TOKENIZER_IDENTITY = TokenizerIdentity(
    repo="Qwen/Qwen2.5-7B-Instruct",
    revision="a09a35458c702b33eeacc393d103063234e8bc28",
)


class CharacterTokenizer:
    def __init__(self, identity: TokenizerIdentity = TOKENIZER_IDENTITY) -> None:
        self.identity = identity

    def token_boundaries(self, text: str) -> Sequence[int]:
        return tuple(range(len(text) + 1))


class BrokenBoundaryTokenizer(CharacterTokenizer):
    def __init__(self, boundaries: Sequence[int]) -> None:
        super().__init__()
        self._boundaries = boundaries

    def token_boundaries(self, text: str) -> Sequence[int]:
        return self._boundaries


class FailingTokenizer(CharacterTokenizer):
    def token_boundaries(self, text: str) -> Sequence[int]:
        raise TokenizationError("must not leak source content")


def source_identity(
    *,
    source_id: str = SOURCE_ID,
    filename: str = "sample.md",
) -> SourceIdentity:
    return SourceIdentity(
        dataset_id=DATASET_ID,
        user_id=USER_ID,
        source_id=source_id,
        source_object_key=(f"datasets/{USER_ID}/{DATASET_ID}/source/{source_id}/{filename}"),
    )


def normalizer(
    *,
    tokenizer: CharacterTokenizer | None = None,
    max_source_bytes: int = 1_024,
    max_chunk_tokens: int = 4,
    max_chunk_text_bytes: int = MAX_T0_NORMALIZED_TEXT_BYTES,
    max_chunks_per_source: int = MAX_T0_RECORDS,
) -> SourceNormalizer:
    return SourceNormalizer(
        tokenizer=tokenizer or CharacterTokenizer(),
        limits=NormalizationLimits(
            max_source_bytes=max_source_bytes,
            max_chunk_tokens=max_chunk_tokens,
            max_chunk_text_bytes=max_chunk_text_bytes,
            max_chunks_per_source=max_chunks_per_source,
        ),
    )


def normalize(
    payload: bytes,
    *,
    identity: SourceIdentity | None = None,
    source_normalizer: SourceNormalizer | None = None,
) -> NormalizationResult:
    return (source_normalizer or normalizer()).normalize(
        SourceDocument(
            identity=identity or source_identity(),
            payload=payload,
        )
    )


def test_markdown_normalization_is_explicit_and_deterministic() -> None:
    payload = b"\xef\xbb\xbfCafe\xcc\x81  \r\n\r\n\r\nLine\t \r\n"

    first = normalize_markdown_bytes(payload)
    second = normalize_markdown_bytes(payload)

    assert first == "Café\n\nLine"
    assert second == first


def test_chunking_uses_token_boundaries_and_preserves_all_normalized_text() -> None:
    result = normalize(
        b"abcdefghi",
        source_normalizer=normalizer(max_chunk_tokens=4),
    )

    assert result.accepted
    assert result.rejection is None
    assert result.token_counts == (4, 4, 1)
    assert [record.chunk_index for record in result.records] == [0, 1, 2]
    assert [record.normalized_text for record in result.records] == [
        "abcd",
        "efgh",
        "i",
    ]
    assert "".join(record.normalized_text for record in result.records) == "abcdefghi"


def test_normalized_records_are_byte_reproducible_and_t0_compatible() -> None:
    document = SourceDocument(
        identity=source_identity(),
        payload=b"one two three",
    )
    builder = normalizer(max_chunk_tokens=5)

    first = builder.normalize(document)
    second = builder.normalize(document)

    assert first == second
    assert render_raw_jsonl((first,)) == render_raw_jsonl((second,))
    assert first.source_lineage is not None
    source = first.source_lineage.to_contract_dict()
    validate_source_lineage(
        source,
        expected_user_id=USER_ID,
        expected_dataset_id=DATASET_ID,
    )
    source_by_id = {SOURCE_ID: source}
    for record in first.records:
        validate_normalized_record(
            record.to_contract_dict(),
            source_by_id=source_by_id,
            expected_user_id=USER_ID,
            expected_dataset_id=DATASET_ID,
        )


def test_source_hash_uses_exact_pre_normalization_bytes() -> None:
    lf = normalize(b"same\n")
    crlf = normalize(b"same\r\n")

    assert lf.accepted and crlf.accepted
    assert [record.normalized_text for record in lf.records] == [
        record.normalized_text for record in crlf.records
    ]
    assert lf.source_lineage is not None
    assert crlf.source_lineage is not None
    assert lf.source_lineage.source_sha256 != crlf.source_lineage.source_sha256
    assert [record.chunk_id for record in lf.records] != [
        record.chunk_id for record in crlf.records
    ]


def test_normalize_from_reader_uses_the_validated_key_and_exact_limit(
    tmp_path: Path,
) -> None:
    identity = source_identity()
    source_root = tmp_path / "source"
    source_path = source_root / identity.source_object_key
    source_path.parent.mkdir(parents=True)
    source_path.write_bytes(b"bounded")

    result = normalizer(max_source_bytes=7).normalize_from_reader(
        LocalSourceReader(source_root),
        identity,
    )

    assert result.accepted
    assert "".join(record.normalized_text for record in result.records) == "bounded"


def test_normalize_from_reader_reports_oversize_without_returning_records(
    tmp_path: Path,
) -> None:
    identity = source_identity()
    source_root = tmp_path / "source"
    source_path = source_root / identity.source_object_key
    source_path.parent.mkdir(parents=True)
    source_path.write_bytes(b"oversized")

    result = normalizer(max_source_bytes=4).normalize_from_reader(
        LocalSourceReader(source_root),
        identity,
    )

    assert result.rejection is not None
    assert result.rejection.code is RejectionCode.SOURCE_TOO_LARGE
    assert result.records == ()


@pytest.mark.parametrize(
    ("payload", "expected_code"),
    [
        (b"\xff", RejectionCode.INVALID_UTF8),
        (b"safe\x00unsafe", RejectionCode.FORBIDDEN_CONTROL_CHARACTER),
        (b" \r\n\t\r\n", RejectionCode.EMPTY_AFTER_NORMALIZATION),
    ],
)
def test_malformed_sources_return_content_free_rejections(
    payload: bytes,
    expected_code: RejectionCode,
) -> None:
    result = normalize(payload)

    assert not result.accepted
    assert result.records == ()
    assert result.token_counts == ()
    assert result.source_lineage is None
    assert result.rejection is not None
    assert result.rejection.code is expected_code
    decoded_payload = payload.decode("utf-8", errors="ignore")
    if decoded_payload:
        assert decoded_payload not in result.rejection.message


def test_oversized_source_is_rejected_before_normalization() -> None:
    result = normalize(
        b"12345",
        source_normalizer=normalizer(max_source_bytes=4),
    )

    assert result.rejection is not None
    assert result.rejection.code is RejectionCode.SOURCE_TOO_LARGE
    assert result.records == ()


def test_unsupported_source_type_and_cross_scope_identity_are_distinct() -> None:
    unsupported = normalize(
        b"text",
        identity=source_identity(filename="sample.txt"),
    )
    cross_scope = normalize(
        b"text",
        identity=SourceIdentity(
            dataset_id=DATASET_ID,
            user_id=USER_ID,
            source_id=SOURCE_ID,
            source_object_key=(
                f"datasets/{USER_ID}/{DATASET_ID}/source/{OTHER_SOURCE_ID}/sample.md"
            ),
        ),
    )

    assert unsupported.rejection is not None
    assert unsupported.rejection.code is RejectionCode.UNSUPPORTED_SOURCE_TYPE
    assert cross_scope.rejection is not None
    assert cross_scope.rejection.code is RejectionCode.INVALID_SOURCE_IDENTITY


@pytest.mark.parametrize(
    "filename",
    [
        ".md",
        "percent%2fencoded.md",
        "control\nname.md",
    ],
)
def test_noncanonical_source_filenames_are_rejected(filename: str) -> None:
    result = normalize(b"text", identity=source_identity(filename=filename))

    assert result.rejection is not None
    assert result.rejection.code is RejectionCode.INVALID_SOURCE_IDENTITY
    assert result.records == ()


def test_invalid_source_id_is_not_copied_into_the_rejection_report() -> None:
    result = normalize(
        b"text",
        identity=source_identity(source_id="private-invalid-source-id"),
    )

    assert result.source_id is None
    assert result.rejection is not None
    assert "sourceId" not in result.rejection.to_public_dict()


def test_tokenizer_failure_and_invalid_boundaries_reject_without_records() -> None:
    failed = normalize(
        b"text",
        source_normalizer=normalizer(tokenizer=FailingTokenizer()),
    )
    invalid = normalize(
        b"text",
        source_normalizer=normalizer(tokenizer=BrokenBoundaryTokenizer((0, 3, 2, 4))),
    )

    assert failed.rejection is not None
    assert failed.rejection.code is RejectionCode.TOKENIZER_FAILURE
    assert failed.records == ()
    assert invalid.rejection is not None
    assert invalid.rejection.code is RejectionCode.INVALID_TOKEN_BOUNDARIES
    assert invalid.records == ()


def test_late_chunk_size_failure_discards_all_earlier_chunks() -> None:
    result = normalize(
        "aé".encode(),
        source_normalizer=normalizer(
            max_chunk_tokens=1,
            max_chunk_text_bytes=1,
        ),
    )

    assert result.rejection is not None
    assert result.rejection.code is RejectionCode.CHUNK_TEXT_TOO_LARGE
    assert result.records == ()
    assert result.token_counts == ()


def test_chunk_count_limit_is_enforced_before_records_are_returned() -> None:
    result = normalize(
        b"abc",
        source_normalizer=normalizer(
            max_chunk_tokens=1,
            max_chunks_per_source=2,
        ),
    )

    assert result.rejection is not None
    assert result.rejection.code is RejectionCode.TOO_MANY_CHUNKS
    assert result.records == ()


def test_raw_jsonl_is_canonical_sorted_and_blocks_partial_publication() -> None:
    first = normalize(b"first")
    second = normalize(
        b"second",
        identity=source_identity(source_id=OTHER_SOURCE_ID),
    )
    rejected = normalize(b"\xff")

    raw = render_raw_jsonl((first, second))
    parsed = [json.loads(line) for line in raw.splitlines()]
    assert raw.endswith(b"\n")
    assert [record["chunkId"] for record in parsed] == sorted(
        record["chunkId"] for record in parsed
    )
    assert all(
        line + b"\n"
        == json.dumps(
            json.loads(line),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
        + b"\n"
        for line in raw.splitlines()
    )

    with pytest.raises(PartialPublicationBlocked, match="any source is rejected"):
        render_raw_jsonl((first, rejected))
    with pytest.raises(PartialPublicationBlocked, match="source identities must be unique"):
        render_raw_jsonl((first, first))


def test_raw_jsonl_rejects_source_limit_duplicates_and_cross_scope_records() -> None:
    first = normalize(b"first")
    duplicate_id = normalize(
        b"different",
        identity=source_identity(filename="different.md"),
    )
    other_dataset_id = "00000000-0000-4000-8000-000000000007"
    cross_scope_identity = SourceIdentity(
        dataset_id=other_dataset_id,
        user_id=USER_ID,
        source_id=OTHER_SOURCE_ID,
        source_object_key=(
            f"datasets/{USER_ID}/{other_dataset_id}/source/{OTHER_SOURCE_ID}/sample.md"
        ),
    )
    cross_scope = normalize(b"other", identity=cross_scope_identity)

    with pytest.raises(PartialPublicationBlocked, match="source identities must be unique"):
        render_raw_jsonl((first, duplicate_id))
    with pytest.raises(PartialPublicationBlocked, match="share one user and dataset scope"):
        render_raw_jsonl((first, cross_scope))
    with pytest.raises(PartialPublicationBlocked, match="source count exceeds"):
        render_raw_jsonl(tuple(first for _ in range(MAX_T0_SOURCES + 1)))


def test_rejection_report_is_stable_sorted_and_contains_no_source_content() -> None:
    later = normalize(b"\xff", identity=source_identity(source_id=OTHER_SOURCE_ID))
    earlier = normalize(b"secret\x00content")

    report = rejection_report((later, earlier))

    assert [item["sourceId"] for item in report] == [SOURCE_ID, OTHER_SOURCE_ID]
    serialized = json.dumps(report)
    assert "secret" not in serialized
    assert all(item["retryable"] is False for item in report)


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        ({"max_source_bytes": 0}, "max_source_bytes must be a positive integer"),
        (
            {"max_chunk_tokens": MAX_PROFILE_SEQUENCE_TOKENS + 1},
            "exceeds the frozen Training profile sequence limit",
        ),
        (
            {"max_chunk_text_bytes": MAX_T0_NORMALIZED_TEXT_BYTES + 1},
            "exceeds the T0 normalized-text limit",
        ),
        (
            {"max_chunks_per_source": MAX_T0_RECORDS + 1},
            "exceeds the T0 record/index limit",
        ),
    ],
)
def test_limits_fail_closed_against_frozen_contracts(
    overrides: dict[str, int],
    expected_message: str,
) -> None:
    values = {
        "max_source_bytes": 1_024,
        "max_chunk_tokens": 4,
        "max_chunk_text_bytes": MAX_T0_NORMALIZED_TEXT_BYTES,
        "max_chunks_per_source": MAX_T0_RECORDS,
        **overrides,
    }

    with pytest.raises(ConfigurationError, match=expected_message):
        NormalizationLimits(**values)


def test_tokenizer_identity_must_match_the_frozen_revision() -> None:
    changed = TokenizerIdentity(repo=TOKENIZER_IDENTITY.repo, revision="main")

    with pytest.raises(
        ConfigurationError,
        match="tokenizer identity does not match",
    ):
        normalizer(tokenizer=CharacterTokenizer(changed))
