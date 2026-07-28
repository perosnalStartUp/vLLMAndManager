"""Deterministic Markdown normalization and T0-compatible chunk records."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from typing import NoReturn
from uuid import UUID

from dataset_builder.config import ConfigurationError
from dataset_builder.ports import SourceReader, SourceTooLarge
from dataset_builder.tokenization import (
    TokenBoundaryTokenizer,
    TokenizationError,
    TokenizerIdentity,
)

SOURCE_LINEAGE_VERSION = "source-lineage-v1"
NORMALIZED_RECORD_VERSION = "normalized-record-v1"
MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
MAX_PROFILE_SEQUENCE_TOKENS = 2_048
MAX_T0_SOURCES = 128
MAX_T0_RECORDS = 100_000
MAX_T0_NORMALIZED_TEXT_BYTES = 131_072
MAX_T0_CANONICAL_LINE_BYTES = 262_144
PINNED_TOKENIZER_IDENTITY = TokenizerIdentity(
    repo=MODEL_REPO,
    revision=MODEL_REVISION,
)


class RejectionCode(StrEnum):
    INVALID_SOURCE_IDENTITY = "invalid-source-identity"
    UNSUPPORTED_SOURCE_TYPE = "unsupported-source-type"
    SOURCE_TOO_LARGE = "source-too-large"
    INVALID_UTF8 = "invalid-utf8"
    FORBIDDEN_CONTROL_CHARACTER = "forbidden-control-character"
    EMPTY_AFTER_NORMALIZATION = "empty-after-normalization"
    TOKENIZER_FAILURE = "tokenizer-failure"
    INVALID_TOKEN_BOUNDARIES = "invalid-token-boundaries"  # noqa: S105
    TOO_MANY_CHUNKS = "too-many-chunks"
    CHUNK_TEXT_TOO_LARGE = "chunk-text-too-large"


REJECTION_MESSAGES = {
    RejectionCode.INVALID_SOURCE_IDENTITY: "source identity or object key is invalid",
    RejectionCode.UNSUPPORTED_SOURCE_TYPE: "source object must use the .md extension",
    RejectionCode.SOURCE_TOO_LARGE: "source object exceeds the configured byte limit",
    RejectionCode.INVALID_UTF8: "source object must be valid UTF-8",
    RejectionCode.FORBIDDEN_CONTROL_CHARACTER: (
        "source text contains a forbidden control character"
    ),
    RejectionCode.EMPTY_AFTER_NORMALIZATION: "source text is empty after normalization",
    RejectionCode.TOKENIZER_FAILURE: "tokenizer could not process normalized text",
    RejectionCode.INVALID_TOKEN_BOUNDARIES: (
        "tokenizer returned invalid or non-contiguous boundaries"
    ),
    RejectionCode.TOO_MANY_CHUNKS: "source produces too many normalized chunks",
    RejectionCode.CHUNK_TEXT_TOO_LARGE: (
        "normalized chunk exceeds the configured UTF-8 byte limit"
    ),
}


class PartialPublicationBlocked(RuntimeError):
    """Raised when rejected input would otherwise produce partial raw JSONL."""


class _SourceRejected(Exception):
    def __init__(self, code: RejectionCode) -> None:
        self.code = code
        super().__init__(REJECTION_MESSAGES[code])


def _reject(code: RejectionCode) -> NoReturn:
    raise _SourceRejected(code)


def _positive_integer(value: int, label: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigurationError(f"{label} must be a positive integer")


@dataclass(frozen=True, slots=True)
class NormalizationLimits:
    """Explicit source and chunk bounds; no production capacity is implied."""

    max_source_bytes: int
    max_chunk_tokens: int
    max_chunk_text_bytes: int = MAX_T0_NORMALIZED_TEXT_BYTES
    max_chunks_per_source: int = MAX_T0_RECORDS

    def __post_init__(self) -> None:
        _positive_integer(self.max_source_bytes, "max_source_bytes")
        _positive_integer(self.max_chunk_tokens, "max_chunk_tokens")
        _positive_integer(self.max_chunk_text_bytes, "max_chunk_text_bytes")
        _positive_integer(self.max_chunks_per_source, "max_chunks_per_source")
        if self.max_chunk_tokens > MAX_PROFILE_SEQUENCE_TOKENS:
            raise ConfigurationError(
                "max_chunk_tokens exceeds the frozen Training profile sequence limit"
            )
        if self.max_chunk_text_bytes > MAX_T0_NORMALIZED_TEXT_BYTES:
            raise ConfigurationError("max_chunk_text_bytes exceeds the T0 normalized-text limit")
        if self.max_chunks_per_source > MAX_T0_RECORDS:
            raise ConfigurationError("max_chunks_per_source exceeds the T0 record/index limit")


@dataclass(frozen=True, slots=True)
class SourceIdentity:
    dataset_id: str
    user_id: str
    source_id: str
    source_object_key: str


@dataclass(frozen=True, slots=True)
class SourceDocument:
    identity: SourceIdentity
    payload: bytes


@dataclass(frozen=True, slots=True)
class SourceLineage:
    dataset_id: str
    user_id: str
    source_id: str
    source_object_key: str
    source_sha256: str

    def to_contract_dict(self) -> dict[str, object]:
        return {
            "schemaVersion": SOURCE_LINEAGE_VERSION,
            "datasetId": self.dataset_id,
            "userId": self.user_id,
            "sourceId": self.source_id,
            "sourceObjectKey": self.source_object_key,
            "sourceSha256": self.source_sha256,
        }


@dataclass(frozen=True, slots=True)
class NormalizedRecord:
    source: SourceLineage
    chunk_id: str
    chunk_index: int
    normalized_text: str
    content_sha256: str
    lineage_sha256: str

    def to_contract_dict(self) -> dict[str, object]:
        return {
            **self.source.to_contract_dict(),
            "schemaVersion": NORMALIZED_RECORD_VERSION,
            "chunkId": self.chunk_id,
            "chunkIndex": self.chunk_index,
            "normalizedText": self.normalized_text,
            "contentSha256": self.content_sha256,
            "lineageSha256": self.lineage_sha256,
        }


@dataclass(frozen=True, slots=True)
class SourceRejection:
    code: RejectionCode
    source_id: str | None

    @property
    def message(self) -> str:
        return REJECTION_MESSAGES[self.code]

    def to_public_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "code": self.code.value,
            "message": self.message,
            "retryable": False,
        }
        if self.source_id is not None:
            result["sourceId"] = self.source_id
        return result


@dataclass(frozen=True, slots=True)
class NormalizationResult:
    source_id: str | None
    source_lineage: SourceLineage | None
    records: tuple[NormalizedRecord, ...]
    token_counts: tuple[int, ...]
    rejection: SourceRejection | None

    @property
    def accepted(self) -> bool:
        return self.rejection is None


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _canonical_uuid(value: str) -> str:
    try:
        parsed = UUID(value)
    except (AttributeError, ValueError):
        _reject(RejectionCode.INVALID_SOURCE_IDENTITY)
    if str(parsed) != value or parsed.version not in {1, 2, 3, 4, 5}:
        _reject(RejectionCode.INVALID_SOURCE_IDENTITY)
    return value


def _safe_source_id(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = UUID(value)
    except ValueError:
        return None
    if str(parsed) != value or parsed.version not in {1, 2, 3, 4, 5}:
        return None
    return value


def _validate_identity(identity: SourceIdentity) -> SourceIdentity:
    dataset_id = _canonical_uuid(identity.dataset_id)
    user_id = _canonical_uuid(identity.user_id)
    source_id = _canonical_uuid(identity.source_id)
    key = identity.source_object_key
    if not isinstance(key, str) or not key or len(key) > 1_024 or "\\" in key:
        _reject(RejectionCode.INVALID_SOURCE_IDENTITY)
    prefix = f"datasets/{user_id}/{dataset_id}/source/{source_id}/"
    if not key.startswith(prefix):
        _reject(RejectionCode.INVALID_SOURCE_IDENTITY)
    filename = key.removeprefix(prefix)
    if (
        len(filename) <= len(".md")
        or "/" in filename
        or "%" in filename
        or any(ord(character) < 32 for character in filename)
    ):
        _reject(RejectionCode.INVALID_SOURCE_IDENTITY)
    if not filename.endswith(".md"):
        _reject(RejectionCode.UNSUPPORTED_SOURCE_TYPE)
    return SourceIdentity(
        dataset_id=dataset_id,
        user_id=user_id,
        source_id=source_id,
        source_object_key=key,
    )


def normalize_markdown_bytes(payload: bytes) -> str:
    """Normalize UTF-8 Markdown without interpreting or generating content."""
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError:
        _reject(RejectionCode.INVALID_UTF8)
    if text.startswith("\ufeff"):
        text = text[1:]
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    if any(
        unicodedata.category(character) == "Cc" and character not in {"\n", "\t"}
        for character in text
    ):
        _reject(RejectionCode.FORBIDDEN_CONTROL_CHARACTER)

    normalized_lines: list[str] = []
    blank_pending = False
    for raw_line in text.split("\n"):
        line = raw_line.rstrip(" \t")
        if not line:
            if normalized_lines:
                blank_pending = True
            continue
        if blank_pending:
            normalized_lines.append("")
            blank_pending = False
        normalized_lines.append(line)
    normalized = "\n".join(normalized_lines)
    if not normalized:
        _reject(RejectionCode.EMPTY_AFTER_NORMALIZATION)
    return normalized


def _validated_boundaries(
    tokenizer: TokenBoundaryTokenizer,
    normalized_text: str,
) -> tuple[int, ...]:
    try:
        raw_boundaries = tokenizer.token_boundaries(normalized_text)
    except TokenizationError:
        _reject(RejectionCode.TOKENIZER_FAILURE)
    boundaries = tuple(raw_boundaries)
    if (
        len(boundaries) < 2
        or boundaries[0] != 0
        or boundaries[-1] != len(normalized_text)
        or any(not isinstance(value, int) or isinstance(value, bool) for value in boundaries)
        or any(left >= right for left, right in pairwise(boundaries))
    ):
        _reject(RejectionCode.INVALID_TOKEN_BOUNDARIES)
    return boundaries


def _make_record(
    source: SourceLineage,
    normalized_text: str,
    chunk_index: int,
) -> NormalizedRecord:
    content_sha256 = _sha256_bytes(normalized_text.encode("utf-8"))
    lineage_payload = {
        "chunkIndex": chunk_index,
        "contentSha256": content_sha256,
        "sourceId": source.source_id,
        "sourceObjectKey": source.source_object_key,
        "sourceSha256": source.source_sha256,
    }
    lineage_sha256 = _sha256_bytes(_canonical_json_bytes(lineage_payload))
    return NormalizedRecord(
        source=source,
        chunk_id=f"chunk-{lineage_sha256}",
        chunk_index=chunk_index,
        normalized_text=normalized_text,
        content_sha256=content_sha256,
        lineage_sha256=lineage_sha256,
    )


class SourceNormalizer:
    """Normalize one source atomically into T0-compatible chunk records."""

    def __init__(
        self,
        *,
        tokenizer: TokenBoundaryTokenizer,
        limits: NormalizationLimits,
    ) -> None:
        if tokenizer.identity != PINNED_TOKENIZER_IDENTITY:
            raise ConfigurationError("tokenizer identity does not match the frozen Qwen revision")
        self._tokenizer = tokenizer
        self._limits = limits

    @staticmethod
    def _rejected(identity: SourceIdentity, code: RejectionCode) -> NormalizationResult:
        source_id = _safe_source_id(identity.source_id)
        return NormalizationResult(
            source_id=source_id,
            source_lineage=None,
            records=(),
            token_counts=(),
            rejection=SourceRejection(
                code=code,
                source_id=source_id,
            ),
        )

    def normalize(self, document: SourceDocument) -> NormalizationResult:
        try:
            return self._normalize(document)
        except _SourceRejected as error:
            return self._rejected(document.identity, error.code)

    def normalize_from_reader(
        self,
        reader: SourceReader,
        identity: SourceIdentity,
    ) -> NormalizationResult:
        """Validate identity, read bounded exact bytes and normalize one source."""
        try:
            validated_identity = _validate_identity(identity)
        except _SourceRejected as error:
            return self._rejected(identity, error.code)
        try:
            payload = reader.read_bytes(
                validated_identity.source_object_key,
                max_bytes=self._limits.max_source_bytes,
            )
        except SourceTooLarge:
            return self._rejected(validated_identity, RejectionCode.SOURCE_TOO_LARGE)
        return self.normalize(
            SourceDocument(
                identity=validated_identity,
                payload=payload,
            )
        )

    def _normalize(self, document: SourceDocument) -> NormalizationResult:
        if not isinstance(document.payload, bytes):
            raise TypeError("source payload must be bytes")
        identity = _validate_identity(document.identity)
        if len(document.payload) > self._limits.max_source_bytes:
            _reject(RejectionCode.SOURCE_TOO_LARGE)
        normalized_text = normalize_markdown_bytes(document.payload)
        boundaries = _validated_boundaries(self._tokenizer, normalized_text)
        token_count = len(boundaries) - 1
        chunk_count = (
            token_count + self._limits.max_chunk_tokens - 1
        ) // self._limits.max_chunk_tokens
        if chunk_count > self._limits.max_chunks_per_source:
            _reject(RejectionCode.TOO_MANY_CHUNKS)

        source = SourceLineage(
            dataset_id=identity.dataset_id,
            user_id=identity.user_id,
            source_id=identity.source_id,
            source_object_key=identity.source_object_key,
            source_sha256=_sha256_bytes(document.payload),
        )
        records: list[NormalizedRecord] = []
        token_counts: list[int] = []
        for chunk_index, token_start in enumerate(
            range(0, token_count, self._limits.max_chunk_tokens)
        ):
            token_end = min(
                token_start + self._limits.max_chunk_tokens,
                token_count,
            )
            chunk_text = normalized_text[boundaries[token_start] : boundaries[token_end]]
            if len(chunk_text.encode("utf-8")) > self._limits.max_chunk_text_bytes:
                _reject(RejectionCode.CHUNK_TEXT_TOO_LARGE)
            records.append(_make_record(source, chunk_text, chunk_index))
            token_counts.append(token_end - token_start)

        if not records or "".join(record.normalized_text for record in records) != normalized_text:
            _reject(RejectionCode.INVALID_TOKEN_BOUNDARIES)
        return NormalizationResult(
            source_id=identity.source_id,
            source_lineage=source,
            records=tuple(records),
            token_counts=tuple(token_counts),
            rejection=None,
        )


def render_raw_jsonl(results: Sequence[NormalizationResult]) -> bytes:
    """Render canonical raw JSONL only when every source was fully accepted."""
    if not results:
        raise PartialPublicationBlocked("cannot render an empty raw dataset")
    if any(not result.accepted for result in results):
        raise PartialPublicationBlocked("cannot render raw JSONL while any source is rejected")
    if len(results) > MAX_T0_SOURCES:
        raise PartialPublicationBlocked("raw source count exceeds the T0 limit")
    sources = [result.source_lineage for result in results]
    if any(source is None for source in sources):
        raise PartialPublicationBlocked("accepted source result is missing lineage")
    complete_sources = [source for source in sources if source is not None]
    scopes = {(source.user_id, source.dataset_id) for source in complete_sources}
    if len(scopes) != 1:
        raise PartialPublicationBlocked("raw sources must share one user and dataset scope")
    source_ids = [source.source_id for source in complete_sources]
    source_keys = [source.source_object_key for source in complete_sources]
    if len(source_ids) != len(set(source_ids)) or len(source_keys) != len(set(source_keys)):
        raise PartialPublicationBlocked("raw source identities must be unique")
    records = [record for result in results for record in result.records]
    if not records or len(records) > MAX_T0_RECORDS:
        raise PartialPublicationBlocked("raw record count is outside the T0 limit")
    chunk_ids = [record.chunk_id for record in records]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise PartialPublicationBlocked("raw chunk IDs must be unique")

    lines: list[bytes] = []
    for record in sorted(records, key=lambda item: item.chunk_id):
        line = _canonical_json_bytes(record.to_contract_dict()) + b"\n"
        if len(line) > MAX_T0_CANONICAL_LINE_BYTES:
            raise PartialPublicationBlocked("raw canonical line exceeds the T0 limit")
        lines.append(line)
    return b"".join(lines)


def rejection_report(results: Sequence[NormalizationResult]) -> tuple[dict[str, object], ...]:
    """Return stable content-free rejection records."""
    rejections = [
        result.rejection.to_public_dict() for result in results if result.rejection is not None
    ]
    return tuple(
        sorted(
            rejections,
            key=lambda value: (
                str(value.get("sourceId", "")),
                str(value["code"]),
            ),
        )
    )
