"""Deterministic synthetic T1 fixture construction."""

from __future__ import annotations

from collections.abc import Sequence

from dataset_builder.dataset import (
    DatasetBuildConfig,
    DatasetBundle,
    DeterministicFakeSequenceCounter,
    build_dataset_bundle,
)
from dataset_builder.normalization import (
    PINNED_TOKENIZER_IDENTITY,
    NormalizationLimits,
    NormalizationResult,
    SourceDocument,
    SourceIdentity,
    SourceNormalizer,
)
from dataset_builder.pairing import DeterministicFakePairBuilder, PairingService

FIXTURE_USER_ID = "00000000-0000-4000-8000-000000000002"
FIXTURE_DATASET_ID = "00000000-0000-4000-8000-000000000004"
FIXTURE_CREATED_AT = "2026-07-27T19:00:00-04:00"
FIXTURE_SOURCES = (
    (
        "00000000-0000-4000-8000-000000000005",
        "train.md",
        b"[SYNTHETIC_SOURCE_TRAIN]\n",
    ),
    (
        "00000000-0000-4000-8000-000000000006",
        "eval.md",
        b"[SYNTHETIC_SOURCE_EVAL]\n",
    ),
)


class FixtureCharacterTokenizer:
    """Test-only character boundary provider; not a Qwen tokenizer."""

    identity = PINNED_TOKENIZER_IDENTITY

    def token_boundaries(self, text: str) -> Sequence[int]:
        return tuple(range(len(text) + 1))


def build_tiny_fixture() -> DatasetBundle:
    """Build the fixed fake-only four-file worker fixture."""
    normalizer = SourceNormalizer(
        tokenizer=FixtureCharacterTokenizer(),
        limits=NormalizationLimits(
            max_source_bytes=1_024,
            max_chunk_tokens=2_048,
        ),
    )
    results: list[NormalizationResult] = []
    for source_id, filename, payload in FIXTURE_SOURCES:
        results.append(
            normalizer.normalize(
                SourceDocument(
                    identity=SourceIdentity(
                        dataset_id=FIXTURE_DATASET_ID,
                        user_id=FIXTURE_USER_ID,
                        source_id=source_id,
                        source_object_key=(
                            f"datasets/{FIXTURE_USER_ID}/{FIXTURE_DATASET_ID}/source/"
                            f"{source_id}/{filename}"
                        ),
                    ),
                    payload=payload,
                )
            )
        )
    return build_dataset_bundle(
        normalization_results=results,
        pairing=PairingService(DeterministicFakePairBuilder()),
        sequence_counter=DeterministicFakeSequenceCounter(),
        config=DatasetBuildConfig(
            configured_bucket="dataset-fixture",
            dataset_version="fixture-v1",
            created_at=FIXTURE_CREATED_AT,
            eval_fraction=0.5,
        ),
    )
