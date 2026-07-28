"""Privacy-gated pair-builder boundary and deterministic synthetic fake."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

from dataset_builder.normalization import (
    MAX_T0_NORMALIZED_TEXT_BYTES,
    NormalizedRecord,
)

PAIR_BUILDER_METHOD_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
SYSTEM_MESSAGE = "Rewrite without inventing facts."


class PairingError(RuntimeError):
    """Raised when pair generation cannot return a safe validated draft."""


class PairingApprovalError(PairingError):
    """Raised before an unapproved pair builder can receive source text."""


class PairBuilderPrivacyClass(StrEnum):
    SYNTHETIC_ONLY = "synthetic-only"
    LOCAL_PRIVATE_DATA = "local-private-data"
    EXTERNAL_PRIVATE_DATA = "external-private-data"


@dataclass(frozen=True, slots=True)
class PairBuilderIdentity:
    method: str
    privacy_class: PairBuilderPrivacyClass

    def __post_init__(self) -> None:
        if PAIR_BUILDER_METHOD_PATTERN.fullmatch(self.method) is None:
            raise PairingError("pair-builder method identity is invalid")


@dataclass(frozen=True, slots=True)
class PairMessage:
    role: str
    content: str

    def to_contract_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True, slots=True)
class PairDraft:
    dataset_id: str
    source_ids: tuple[str, ...]
    chunk_ids: tuple[str, ...]
    messages: tuple[PairMessage, ...]


@runtime_checkable
class PairBuilder(Protocol):
    """Build one pair draft; callers enforce the privacy class before invocation."""

    @property
    def identity(self) -> PairBuilderIdentity:
        """Return the immutable method and privacy identity."""
        ...

    def build(self, record: NormalizedRecord) -> PairDraft:
        """Build one draft from one normalized record."""
        ...


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _contains_forbidden_control(text: str) -> bool:
    return any(
        unicodedata.category(character) == "Cc" and character not in {"\n", "\t"}
        for character in text
    )


def _validate_draft(draft: PairDraft, record: NormalizedRecord) -> PairDraft:
    expected_source_ids = (record.source.source_id,)
    expected_chunk_ids = (record.chunk_id,)
    if (
        draft.dataset_id != record.source.dataset_id
        or draft.source_ids != expected_source_ids
        or draft.chunk_ids != expected_chunk_ids
    ):
        raise PairingError("pair-builder output lineage does not match the input chunk")
    if tuple(message.role for message in draft.messages) != (
        "system",
        "user",
        "assistant",
    ):
        raise PairingError("pair-builder output must contain system/user/assistant messages")
    for message in draft.messages:
        if (
            not isinstance(message.content, str)
            or not message.content
            or len(message.content.encode("utf-8")) > MAX_T0_NORMALIZED_TEXT_BYTES
            or _contains_forbidden_control(message.content)
        ):
            raise PairingError("pair-builder output contains an invalid message")
    return draft


class PairingService:
    """Invoke only the currently approved fake-only pair-builder class."""

    def __init__(self, builder: PairBuilder) -> None:
        if builder.identity.privacy_class is not PairBuilderPrivacyClass.SYNTHETIC_ONLY:
            raise PairingApprovalError(
                "pair builder is blocked until explicit product/privacy approval exists"
            )
        self._builder = builder

    @property
    def identity(self) -> PairBuilderIdentity:
        return self._builder.identity

    def build(self, record: NormalizedRecord) -> PairDraft:
        try:
            draft = self._builder.build(record)
        except PairingError:
            raise
        except Exception:
            raise PairingError("pair builder failed without returning a draft") from None
        return _validate_draft(draft, record)


class DeterministicFakePairBuilder:
    """Create synthetic, content-free pairs for tests and worker fixtures only."""

    _identity = PairBuilderIdentity(
        method="deterministic-fake-v1",
        privacy_class=PairBuilderPrivacyClass.SYNTHETIC_ONLY,
    )

    @property
    def identity(self) -> PairBuilderIdentity:
        return self._identity

    def build(self, record: NormalizedRecord) -> PairDraft:
        fingerprint = hashlib.sha256(
            _canonical_json_bytes(
                {
                    "chunkId": record.chunk_id,
                    "contentSha256": record.content_sha256,
                }
            )
        ).hexdigest()[:16]
        return PairDraft(
            dataset_id=record.source.dataset_id,
            source_ids=(record.source.source_id,),
            chunk_ids=(record.chunk_id,),
            messages=(
                PairMessage(role="system", content=SYSTEM_MESSAGE),
                PairMessage(
                    role="user",
                    content=f"[SYNTHETIC_NEUTRAL_INPUT_{fingerprint}]",
                ),
                PairMessage(
                    role="assistant",
                    content=f"[SYNTHETIC_TARGET_OUTPUT_{fingerprint}]",
                ),
            ),
        )
