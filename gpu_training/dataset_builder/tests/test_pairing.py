from __future__ import annotations

import pytest

from dataset_builder.normalization import NormalizedRecord, SourceLineage
from dataset_builder.pairing import (
    DeterministicFakePairBuilder,
    PairBuilderIdentity,
    PairBuilderPrivacyClass,
    PairDraft,
    PairingApprovalError,
    PairingError,
    PairingService,
)

USER_ID = "00000000-0000-4000-8000-000000000002"
DATASET_ID = "00000000-0000-4000-8000-000000000004"
SOURCE_ID = "00000000-0000-4000-8000-000000000005"
CHUNK_ID = f"chunk-{'a' * 64}"


def normalized_record(text: str = "private normalized source text") -> NormalizedRecord:
    return NormalizedRecord(
        source=SourceLineage(
            dataset_id=DATASET_ID,
            user_id=USER_ID,
            source_id=SOURCE_ID,
            source_object_key=(f"datasets/{USER_ID}/{DATASET_ID}/source/{SOURCE_ID}/sample.md"),
            source_sha256="b" * 64,
        ),
        chunk_id=CHUNK_ID,
        chunk_index=0,
        normalized_text=text,
        content_sha256="c" * 64,
        lineage_sha256="a" * 64,
    )


def test_deterministic_fake_is_content_free_and_byte_stable() -> None:
    service = PairingService(DeterministicFakePairBuilder())
    record = normalized_record()

    first = service.build(record)
    second = service.build(record)

    assert first == second
    assert first.dataset_id == DATASET_ID
    assert first.source_ids == (SOURCE_ID,)
    assert first.chunk_ids == (CHUNK_ID,)
    serialized = repr(first)
    assert record.normalized_text not in serialized
    assert service.identity.method == "deterministic-fake-v1"
    assert service.identity.privacy_class is PairBuilderPrivacyClass.SYNTHETIC_ONLY


def test_unapproved_builder_is_blocked_before_receiving_source_text() -> None:
    class ExternalBuilder:
        identity = PairBuilderIdentity(
            method="external-unapproved-v1",
            privacy_class=PairBuilderPrivacyClass.EXTERNAL_PRIVATE_DATA,
        )

        def __init__(self) -> None:
            self.called = False

        def build(self, record: NormalizedRecord) -> PairDraft:
            self.called = True
            raise AssertionError(record.normalized_text)

    builder = ExternalBuilder()

    with pytest.raises(PairingApprovalError, match="product/privacy approval"):
        PairingService(builder)
    assert not builder.called


def test_builder_exception_is_redacted_without_a_chained_content_cause() -> None:
    class FailingBuilder:
        identity = PairBuilderIdentity(
            method="synthetic-failure-v1",
            privacy_class=PairBuilderPrivacyClass.SYNTHETIC_ONLY,
        )

        def build(self, record: NormalizedRecord) -> PairDraft:
            raise RuntimeError(record.normalized_text)

    with pytest.raises(PairingError, match="failed without returning") as captured:
        PairingService(FailingBuilder()).build(normalized_record())

    assert "private normalized source text" not in str(captured.value)
    assert captured.value.__cause__ is None


def test_builder_output_must_match_input_lineage_and_message_shape() -> None:
    class WrongLineageBuilder:
        identity = PairBuilderIdentity(
            method="synthetic-wrong-lineage-v1",
            privacy_class=PairBuilderPrivacyClass.SYNTHETIC_ONLY,
        )

        def build(self, record: NormalizedRecord) -> PairDraft:
            draft = DeterministicFakePairBuilder().build(record)
            return PairDraft(
                dataset_id=draft.dataset_id,
                source_ids=(SOURCE_ID,),
                chunk_ids=(f"chunk-{'d' * 64}",),
                messages=draft.messages,
            )

    with pytest.raises(PairingError, match="lineage does not match"):
        PairingService(WrongLineageBuilder()).build(normalized_record())
