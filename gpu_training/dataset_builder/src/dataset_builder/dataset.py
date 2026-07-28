"""Deterministic fake-only dataset assembly for T1 worker fixtures."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from dataset_builder.normalization import (
    MAX_PROFILE_SEQUENCE_TOKENS,
    MAX_T0_CANONICAL_LINE_BYTES,
    MAX_T0_RECORDS,
    MAX_T0_SOURCES,
    PINNED_TOKENIZER_IDENTITY,
    NormalizationResult,
    SourceLineage,
    render_raw_jsonl,
)
from dataset_builder.pairing import PairDraft, PairingService, PairMessage
from dataset_builder.ports import BundlePublisher
from dataset_builder.tokenization import TokenizerIdentity

PAIRED_RECORD_VERSION = "paired-record-v1"
DATASET_MANIFEST_VERSION = "dataset-manifest-v1"
QUALITY_REPORT_VERSION = "dataset-quality-report-v1"
MODEL_ID = "qwen-7b"
MAX_PAIRED_LINE_BYTES = 524_288
MAX_MANIFEST_BYTES = 1_048_576
MAX_PROFILE_RECORDS = 10_000
MAX_PROFILE_TOTAL_TOKENS = 20_480_000
BUCKET_PATTERN = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")
VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
COUNTER_METHOD_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


class DatasetBuildError(RuntimeError):
    """Raised before any dataset bytes can be published."""


@dataclass(frozen=True, slots=True)
class SequenceCounterIdentity:
    method: str
    tokenizer: TokenizerIdentity
    verified_tokenizer: bool

    def __post_init__(self) -> None:
        if COUNTER_METHOD_PATTERN.fullmatch(self.method) is None:
            raise DatasetBuildError("sequence-counter method identity is invalid")


@runtime_checkable
class MessageSequenceCounter(Protocol):
    """Count one rendered training sequence, including template overhead."""

    @property
    def identity(self) -> SequenceCounterIdentity:
        """Return the exact counter/tokenizer identity."""
        ...

    def count(self, messages: tuple[PairMessage, ...]) -> int:
        """Return the training-sequence token count."""
        ...


class DeterministicFakeSequenceCounter:
    """Character counter for synthetic fixtures; never a Qwen token claim."""

    _identity = SequenceCounterIdentity(
        method="deterministic-fake-character-v1",
        tokenizer=PINNED_TOKENIZER_IDENTITY,
        verified_tokenizer=False,
    )

    @property
    def identity(self) -> SequenceCounterIdentity:
        return self._identity

    def count(self, messages: tuple[PairMessage, ...]) -> int:
        return sum(len(message.role) + len(message.content) + 2 for message in messages)


@dataclass(frozen=True, slots=True)
class DatasetBuildLimits:
    max_records: int = MAX_PROFILE_RECORDS
    max_sequence_tokens: int = MAX_PROFILE_SEQUENCE_TOKENS
    max_total_tokens: int = MAX_PROFILE_TOTAL_TOKENS

    def __post_init__(self) -> None:
        values = {
            "max_records": self.max_records,
            "max_sequence_tokens": self.max_sequence_tokens,
            "max_total_tokens": self.max_total_tokens,
        }
        for label, value in values.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise DatasetBuildError(f"{label} must be a positive integer")
        if self.max_records > MAX_PROFILE_RECORDS:
            raise DatasetBuildError("max_records exceeds the frozen Training profile limit")
        if self.max_sequence_tokens > MAX_PROFILE_SEQUENCE_TOKENS:
            raise DatasetBuildError("max_sequence_tokens exceeds the frozen Training profile limit")
        if self.max_total_tokens > MAX_PROFILE_TOTAL_TOKENS:
            raise DatasetBuildError("max_total_tokens exceeds the frozen Training profile limit")


@dataclass(frozen=True, slots=True)
class DatasetBuildConfig:
    configured_bucket: str
    dataset_version: str
    created_at: str
    eval_fraction: float
    limits: DatasetBuildLimits = DatasetBuildLimits()

    def __post_init__(self) -> None:
        if BUCKET_PATTERN.fullmatch(self.configured_bucket) is None:
            raise DatasetBuildError("configured_bucket is not a canonical S3 bucket name")
        if VERSION_PATTERN.fullmatch(
            self.dataset_version
        ) is None or not self.dataset_version.startswith("fixture-"):
            raise DatasetBuildError(
                "fake-only dataset_version must be canonical and start with fixture-"
            )
        if not isinstance(self.eval_fraction, float) or not 0.0 < self.eval_fraction < 1.0:
            raise DatasetBuildError("eval_fraction must be a float between zero and one")
        try:
            timestamp = datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        except ValueError as error:
            raise DatasetBuildError("created_at must be ISO-8601") from error
        if timestamp.tzinfo is None:
            raise DatasetBuildError("created_at must include a timezone")


@dataclass(frozen=True, slots=True)
class PairedRecord:
    dataset_id: str
    pair_id: str
    split: str
    source_ids: tuple[str, ...]
    chunk_ids: tuple[str, ...]
    messages: tuple[PairMessage, ...]
    input_sha256: str
    target_sha256: str
    lineage_sha256: str

    def to_contract_dict(self) -> dict[str, object]:
        return {
            "schemaVersion": PAIRED_RECORD_VERSION,
            "datasetId": self.dataset_id,
            "pairId": self.pair_id,
            "split": self.split,
            "sourceIds": list(self.source_ids),
            "chunkIds": list(self.chunk_ids),
            "messages": [message.to_contract_dict() for message in self.messages],
            "inputSha256": self.input_sha256,
            "targetSha256": self.target_sha256,
            "lineageSha256": self.lineage_sha256,
        }


@dataclass(frozen=True, slots=True)
class DatasetBundle:
    raw_bytes: bytes
    processed_bytes: bytes
    manifest_bytes: bytes
    quality_report_bytes: bytes
    synthetic_only: bool = True

    def files(self) -> Mapping[str, bytes]:
        return {
            "dataset_manifest.json": self.manifest_bytes,
            "processed.jsonl": self.processed_bytes,
            "quality_report.json": self.quality_report_bytes,
            "raw.jsonl": self.raw_bytes,
        }


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _canonical_json_line(value: object) -> bytes:
    return _canonical_json_bytes(value) + b"\n"


def _json_document(value: object) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _draft_content_identity(draft: PairDraft) -> str:
    return _sha256_bytes(
        _canonical_json_bytes([message.to_contract_dict() for message in draft.messages])
    )


def _deduplicate_drafts(drafts: Sequence[PairDraft]) -> tuple[list[PairDraft], int]:
    accepted: list[PairDraft] = []
    seen: set[str] = set()
    for draft in sorted(
        drafts,
        key=lambda item: (item.source_ids, item.chunk_ids),
    ):
        identity = _draft_content_identity(draft)
        if identity in seen:
            continue
        seen.add(identity)
        accepted.append(draft)
    return accepted, len(drafts) - len(accepted)


def _materialize_pair(draft: PairDraft, split: str) -> PairedRecord:
    source_ids = tuple(sorted(draft.source_ids))
    chunk_ids = tuple(sorted(draft.chunk_ids))
    messages = tuple(draft.messages)
    message_values = [message.to_contract_dict() for message in messages]
    lineage_sha256 = _sha256_bytes(
        _canonical_json_bytes(
            {
                "chunkIds": list(chunk_ids),
                "sourceIds": list(source_ids),
            }
        )
    )
    pair_sha256 = _sha256_bytes(
        _canonical_json_bytes(
            {
                "chunkIds": list(chunk_ids),
                "datasetId": draft.dataset_id,
                "messages": message_values,
                "sourceIds": list(source_ids),
            }
        )
    )
    return PairedRecord(
        dataset_id=draft.dataset_id,
        pair_id=f"pair-{pair_sha256}",
        split=split,
        source_ids=source_ids,
        chunk_ids=chunk_ids,
        messages=messages,
        input_sha256=_sha256_bytes(messages[1].content.encode("utf-8")),
        target_sha256=_sha256_bytes(messages[2].content.encode("utf-8")),
        lineage_sha256=lineage_sha256,
    )


def _source_split(
    *,
    dataset_id: str,
    dataset_version: str,
    source_ids: set[str],
    eval_fraction: float,
) -> tuple[set[str], set[str]]:
    if len(source_ids) < 2:
        raise DatasetBuildError("source-disjoint train/eval requires at least two paired sources")
    ordered = sorted(
        source_ids,
        key=lambda source_id: _sha256_bytes(
            f"{dataset_id}\0{dataset_version}\0{source_id}".encode()
        ),
    )
    eval_count = max(1, int(len(ordered) * eval_fraction))
    eval_count = min(eval_count, len(ordered) - 1)
    eval_sources = set(ordered[:eval_count])
    return set(ordered[eval_count:]), eval_sources


def _source_lineages(results: Sequence[NormalizationResult]) -> list[SourceLineage]:
    lineages = [result.source_lineage for result in results]
    if any(lineage is None for lineage in lineages):
        raise DatasetBuildError("accepted normalization result is missing source lineage")
    return sorted(
        (lineage for lineage in lineages if lineage is not None),
        key=lambda lineage: lineage.source_id,
    )


def build_dataset_bundle(
    *,
    normalization_results: Sequence[NormalizationResult],
    pairing: PairingService,
    sequence_counter: MessageSequenceCounter,
    config: DatasetBuildConfig,
) -> DatasetBundle:
    """Build byte-reproducible fake-only T0 dataset files without publishing them."""
    if (
        sequence_counter.identity.tokenizer != PINNED_TOKENIZER_IDENTITY
        or sequence_counter.identity.verified_tokenizer
    ):
        raise DatasetBuildError(
            "fake fixture counter must use the frozen identity and remain unverified"
        )
    raw_bytes = render_raw_jsonl(normalization_results)
    lineages = _source_lineages(normalization_results)
    if not lineages or len(lineages) > MAX_T0_SOURCES:
        raise DatasetBuildError("dataset source count is outside the T0 limit")
    dataset_ids = {lineage.dataset_id for lineage in lineages}
    user_ids = {lineage.user_id for lineage in lineages}
    if len(dataset_ids) != 1 or len(user_ids) != 1:
        raise DatasetBuildError("dataset sources do not share one scope")
    dataset_id = next(iter(dataset_ids))
    user_id = next(iter(user_ids))

    normalized_records = sorted(
        (record for result in normalization_results for record in result.records),
        key=lambda record: record.chunk_id,
    )
    drafts = [pairing.build(record) for record in normalized_records]
    accepted_drafts, duplicate_count = _deduplicate_drafts(drafts)
    if not accepted_drafts:
        raise DatasetBuildError("pair deduplication produced an empty dataset")
    if len(accepted_drafts) > config.limits.max_records:
        raise DatasetBuildError("paired record count exceeds the Training profile limit")
    paired_sources = {source_id for draft in accepted_drafts for source_id in draft.source_ids}
    train_sources, eval_sources = _source_split(
        dataset_id=dataset_id,
        dataset_version=config.dataset_version,
        source_ids=paired_sources,
        eval_fraction=config.eval_fraction,
    )

    pairs: list[PairedRecord] = []
    sequence_counts: list[int] = []
    for draft in accepted_drafts:
        if len(draft.source_ids) != 1 or len(draft.chunk_ids) != 1:
            raise DatasetBuildError("fake-only T1 pairs must reference one source and one chunk")
        source_id = draft.source_ids[0]
        split = "train" if source_id in train_sources else "eval"
        try:
            count = sequence_counter.count(draft.messages)
        except Exception:
            raise DatasetBuildError("sequence counter failed") from None
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            raise DatasetBuildError("sequence counter returned an invalid token count")
        if count > config.limits.max_sequence_tokens:
            raise DatasetBuildError("pair exceeds the Training profile sequence limit")
        sequence_counts.append(count)
        pairs.append(_materialize_pair(draft, split))
    if sum(sequence_counts) > config.limits.max_total_tokens:
        raise DatasetBuildError("dataset exceeds the Training profile total-token limit")

    pairs.sort(key=lambda pair: pair.pair_id)
    processed_lines = [_canonical_json_line(pair.to_contract_dict()) for pair in pairs]
    if any(len(line) > MAX_PAIRED_LINE_BYTES for line in processed_lines):
        raise DatasetBuildError("paired canonical line exceeds the T0 limit")
    processed_bytes = b"".join(processed_lines)
    if (
        not processed_bytes
        or len(pairs) > MAX_T0_RECORDS
        or any(len(line) > MAX_T0_CANONICAL_LINE_BYTES for line in raw_bytes.splitlines(True))
    ):
        raise DatasetBuildError("dataset file is outside the T0 record/line limits")

    source_values = [lineage.to_contract_dict() for lineage in lineages]
    split_pairs = {
        split: [pair for pair in pairs if pair.split == split] for split in ("train", "eval")
    }
    if any(not split_pairs[split] for split in ("train", "eval")):
        raise DatasetBuildError("train and eval splits must both be non-empty")
    dataset_prefix = f"s3://{config.configured_bucket}/datasets/{user_id}/{dataset_id}/"
    manifest = {
        "schemaVersion": DATASET_MANIFEST_VERSION,
        "datasetVersion": config.dataset_version,
        "datasetId": dataset_id,
        "userId": user_id,
        "modelId": MODEL_ID,
        "tokenizer": {
            "repo": PINNED_TOKENIZER_IDENTITY.repo,
            "revision": PINNED_TOKENIZER_IDENTITY.revision,
        },
        "sources": source_values,
        "sourceLineageSha256": _sha256_bytes(_canonical_json_line(source_values)),
        "files": {
            "raw.jsonl": {
                "uri": f"{dataset_prefix}raw.jsonl",
                "recordSchemaVersion": "normalized-record-v1",
                "recordCount": len(normalized_records),
                "sizeBytes": len(raw_bytes),
                "sha256": _sha256_bytes(raw_bytes),
            },
            "processed.jsonl": {
                "uri": f"{dataset_prefix}processed.jsonl",
                "recordSchemaVersion": PAIRED_RECORD_VERSION,
                "recordCount": len(pairs),
                "sizeBytes": len(processed_bytes),
                "sha256": _sha256_bytes(processed_bytes),
            },
        },
        "splits": {
            "strategy": "source-disjoint-v1",
            **{
                split: {
                    "recordCount": len(split_pairs[split]),
                    "sourceIds": sorted(
                        {source_id for pair in split_pairs[split] for source_id in pair.source_ids}
                    ),
                }
                for split in ("train", "eval")
            },
        },
        "createdAt": config.created_at,
    }
    manifest_bytes = _json_document(manifest)
    if len(manifest_bytes) > MAX_MANIFEST_BYTES:
        raise DatasetBuildError("dataset manifest exceeds the T0 byte limit")

    quality_report = {
        "schemaVersion": QUALITY_REPORT_VERSION,
        "datasetId": dataset_id,
        "datasetVersion": config.dataset_version,
        "createdAt": config.created_at,
        "syntheticOnly": True,
        "pairBuilder": {
            "method": pairing.identity.method,
            "privacyClass": pairing.identity.privacy_class.value,
        },
        "sequenceCounter": {
            "method": sequence_counter.identity.method,
            "tokenizerRepo": sequence_counter.identity.tokenizer.repo,
            "tokenizerRevision": sequence_counter.identity.tokenizer.revision,
            "verifiedTokenizer": sequence_counter.identity.verified_tokenizer,
        },
        "counts": {
            "sourceCount": len(lineages),
            "normalizedRecordCount": len(normalized_records),
            "pairCandidateCount": len(drafts),
            "duplicatePairCount": duplicate_count,
            "acceptedPairCount": len(pairs),
            "trainPairCount": len(split_pairs["train"]),
            "evalPairCount": len(split_pairs["eval"]),
            "totalSequenceTokens": sum(sequence_counts),
            "maximumSequenceTokens": max(sequence_counts),
        },
        "limits": {
            "maxRecords": config.limits.max_records,
            "maxSequenceTokens": config.limits.max_sequence_tokens,
            "maxTotalTokens": config.limits.max_total_tokens,
        },
    }
    return DatasetBundle(
        raw_bytes=raw_bytes,
        processed_bytes=processed_bytes,
        manifest_bytes=manifest_bytes,
        quality_report_bytes=_json_document(quality_report),
    )


def publish_dataset_bundle(
    *,
    publisher: BundlePublisher,
    relative_path: str,
    bundle: DatasetBundle,
    allow_synthetic_fixture: bool = False,
) -> Path:
    """Publish one bundle only when synthetic fixture use is explicit."""
    if bundle.synthetic_only and not allow_synthetic_fixture:
        raise DatasetBuildError("synthetic fixture publication requires explicit opt-in")
    return publisher.publish_new_bundle(relative_path, bundle.files())
