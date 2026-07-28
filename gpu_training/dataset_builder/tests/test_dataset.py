from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from dataset_builder.dataset import (
    DatasetBuildConfig,
    DatasetBuildError,
    DatasetBuildLimits,
    DeterministicFakeSequenceCounter,
    MessageSequenceCounter,
    SequenceCounterIdentity,
    build_dataset_bundle,
    publish_dataset_bundle,
)
from dataset_builder.filesystem import LocalBundlePublisher, OutputAlreadyExists
from dataset_builder.normalization import (
    PINNED_TOKENIZER_IDENTITY,
    NormalizationLimits,
    NormalizationResult,
    NormalizedRecord,
    SourceDocument,
    SourceIdentity,
    SourceNormalizer,
)
from dataset_builder.pairing import (
    DeterministicFakePairBuilder,
    PairBuilderIdentity,
    PairBuilderPrivacyClass,
    PairDraft,
    PairingService,
    PairMessage,
)
from dataset_builder.tokenization import TokenizerIdentity

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT / "contracts" / "t0"))

from validate_dataset_contracts import (  # type: ignore[import-not-found] # noqa: E402
    validate_dataset_bundle,
)

USER_ID = "00000000-0000-4000-8000-000000000002"
DATASET_ID = "00000000-0000-4000-8000-000000000004"
TRAIN_SOURCE_ID = "00000000-0000-4000-8000-000000000005"
EVAL_SOURCE_ID = "00000000-0000-4000-8000-000000000006"
CREATED_AT = "2026-07-27T19:00:00-04:00"


class CharacterTokenizer:
    identity = PINNED_TOKENIZER_IDENTITY

    def token_boundaries(self, text: str) -> Sequence[int]:
        return tuple(range(len(text) + 1))


def normalized_sources() -> tuple[NormalizationResult, ...]:
    normalizer = SourceNormalizer(
        tokenizer=CharacterTokenizer(),
        limits=NormalizationLimits(
            max_source_bytes=1_024,
            max_chunk_tokens=2_048,
        ),
    )
    results = []
    for source_id, filename, payload in (
        (TRAIN_SOURCE_ID, "train.md", b"Synthetic train source."),
        (EVAL_SOURCE_ID, "eval.md", b"Synthetic eval source."),
    ):
        results.append(
            normalizer.normalize(
                SourceDocument(
                    identity=SourceIdentity(
                        dataset_id=DATASET_ID,
                        user_id=USER_ID,
                        source_id=source_id,
                        source_object_key=(
                            f"datasets/{USER_ID}/{DATASET_ID}/source/{source_id}/{filename}"
                        ),
                    ),
                    payload=payload,
                )
            )
        )
    return tuple(results)


def build_config(**overrides: object) -> DatasetBuildConfig:
    values = {
        "configured_bucket": "dataset-fixture",
        "dataset_version": "fixture-v1",
        "created_at": CREATED_AT,
        "eval_fraction": 0.5,
        **overrides,
    }
    return DatasetBuildConfig(**values)  # type: ignore[arg-type]


def test_fake_bundle_is_byte_reproducible_and_t0_compatible() -> None:
    first = build_dataset_bundle(
        normalization_results=normalized_sources(),
        pairing=PairingService(DeterministicFakePairBuilder()),
        sequence_counter=DeterministicFakeSequenceCounter(),
        config=build_config(),
    )
    second = build_dataset_bundle(
        normalization_results=tuple(reversed(normalized_sources())),
        pairing=PairingService(DeterministicFakePairBuilder()),
        sequence_counter=DeterministicFakeSequenceCounter(),
        config=build_config(),
    )

    assert first == second
    assert first.synthetic_only
    validate_dataset_bundle(
        raw_bytes=first.raw_bytes,
        processed_bytes=first.processed_bytes,
        manifest_bytes=first.manifest_bytes,
        configured_bucket="dataset-fixture",
    )
    manifest = json.loads(first.manifest_bytes)
    quality = json.loads(first.quality_report_bytes)
    assert manifest["datasetVersion"] == "fixture-v1"
    assert set(manifest["splits"]) == {"strategy", "train", "eval"}
    assert set(manifest["splits"]["train"]["sourceIds"]).isdisjoint(
        manifest["splits"]["eval"]["sourceIds"]
    )
    assert quality["syntheticOnly"] is True
    assert quality["sequenceCounter"]["verifiedTokenizer"] is False
    assert quality["pairBuilder"]["privacyClass"] == "synthetic-only"
    serialized = b"".join(first.files().values())
    assert b"Synthetic train source." not in first.processed_bytes
    assert b"Synthetic eval source." not in first.processed_bytes
    assert b"private" not in serialized


def test_duplicate_pair_content_fails_when_too_few_sources_remain() -> None:
    class DuplicateBuilder:
        identity = PairBuilderIdentity(
            method="deterministic-duplicate-fake-v1",
            privacy_class=PairBuilderPrivacyClass.SYNTHETIC_ONLY,
        )

        def build(self, record: NormalizedRecord) -> PairDraft:
            return PairDraft(
                dataset_id=record.source.dataset_id,
                source_ids=(record.source.source_id,),
                chunk_ids=(record.chunk_id,),
                messages=(
                    PairMessage(role="system", content="Synthetic system."),
                    PairMessage(role="user", content="Synthetic duplicate input."),
                    PairMessage(role="assistant", content="Synthetic duplicate target."),
                ),
            )

    with pytest.raises(DatasetBuildError, match="at least two paired sources"):
        build_dataset_bundle(
            normalization_results=normalized_sources(),
            pairing=PairingService(DuplicateBuilder()),
            sequence_counter=DeterministicFakeSequenceCounter(),
            config=build_config(),
        )


def test_sequence_limits_fail_closed_without_qwen_token_claims() -> None:
    class OversizedCounter:
        identity = SequenceCounterIdentity(
            method="oversized-fake-v1",
            tokenizer=PINNED_TOKENIZER_IDENTITY,
            verified_tokenizer=False,
        )

        def count(self, messages: tuple[PairMessage, ...]) -> int:
            return 2_049

    assert isinstance(OversizedCounter(), MessageSequenceCounter)
    with pytest.raises(DatasetBuildError, match="sequence limit"):
        build_dataset_bundle(
            normalization_results=normalized_sources(),
            pairing=PairingService(DeterministicFakePairBuilder()),
            sequence_counter=OversizedCounter(),
            config=build_config(),
        )


def test_counter_identity_cannot_claim_an_unverified_fixture_is_verified() -> None:
    class WrongCounter:
        identity = SequenceCounterIdentity(
            method="incorrectly-verified-v1",
            tokenizer=TokenizerIdentity(
                repo=PINNED_TOKENIZER_IDENTITY.repo,
                revision=PINNED_TOKENIZER_IDENTITY.revision,
            ),
            verified_tokenizer=True,
        )

        def count(self, messages: tuple[PairMessage, ...]) -> int:
            return 1

    with pytest.raises(DatasetBuildError, match="remain unverified"):
        build_dataset_bundle(
            normalization_results=normalized_sources(),
            pairing=PairingService(DeterministicFakePairBuilder()),
            sequence_counter=WrongCounter(),
            config=build_config(),
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"dataset_version": "v1"}, "start with fixture-"),
        ({"eval_fraction": 0.0}, "between zero and one"),
        ({"created_at": "2026-07-27T19:00:00"}, "include a timezone"),
        ({"configured_bucket": "Invalid_Bucket"}, "canonical S3 bucket"),
    ],
)
def test_fake_bundle_configuration_is_explicit(
    overrides: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(DatasetBuildError, match=message):
        build_config(**overrides)


def test_profile_limits_cannot_be_relaxed() -> None:
    with pytest.raises(DatasetBuildError, match="max_records exceeds"):
        DatasetBuildLimits(max_records=10_001)
    with pytest.raises(DatasetBuildError, match="max_sequence_tokens exceeds"):
        DatasetBuildLimits(max_sequence_tokens=2_049)
    with pytest.raises(DatasetBuildError, match="max_total_tokens exceeds"):
        DatasetBuildLimits(max_total_tokens=20_480_001)


def test_synthetic_bundle_publication_requires_opt_in_and_is_immutable(
    tmp_path: Path,
) -> None:
    bundle = build_dataset_bundle(
        normalization_results=normalized_sources(),
        pairing=PairingService(DeterministicFakePairBuilder()),
        sequence_counter=DeterministicFakeSequenceCounter(),
        config=build_config(),
    )
    publisher = LocalBundlePublisher(tmp_path / "output")

    with pytest.raises(DatasetBuildError, match="explicit opt-in"):
        publish_dataset_bundle(
            publisher=publisher,
            relative_path="datasets/fixture-v1",
            bundle=bundle,
        )
    destination = publish_dataset_bundle(
        publisher=publisher,
        relative_path="datasets/fixture-v1",
        bundle=bundle,
        allow_synthetic_fixture=True,
    )
    assert sorted(path.name for path in destination.iterdir()) == [
        "dataset_manifest.json",
        "processed.jsonl",
        "quality_report.json",
        "raw.jsonl",
    ]
    with pytest.raises(OutputAlreadyExists):
        publish_dataset_bundle(
            publisher=publisher,
            relative_path="datasets/fixture-v1",
            bundle=bundle,
            allow_synthetic_fixture=True,
        )
