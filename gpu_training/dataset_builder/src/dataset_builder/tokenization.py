"""Tokenizer boundary port and offset-mapping adapter."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class TokenizerIdentity:
    """Immutable tokenizer repository and revision identity."""

    repo: str
    revision: str


class TokenizationError(RuntimeError):
    """Raised when a tokenizer cannot provide safe deterministic boundaries."""


@runtime_checkable
class TokenBoundaryTokenizer(Protocol):
    """Return contiguous Python-character boundaries for tokenizer tokens."""

    @property
    def identity(self) -> TokenizerIdentity:
        """Return the exact tokenizer identity represented by this adapter."""
        ...

    def token_boundaries(self, text: str) -> Sequence[int]:
        """Return ``token_count + 1`` boundaries from zero through ``len(text)``."""
        ...


class OffsetEncoder(Protocol):
    """Minimal structural interface provided by a fast Hugging Face tokenizer."""

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool,
    ) -> Mapping[str, object]:
        """Encode text and return an ``offset_mapping`` sequence."""
        ...


class OffsetMappingTokenizer:
    """Adapt tokenizer offset mappings without importing a tokenizer dependency."""

    def __init__(
        self,
        *,
        encoder: OffsetEncoder,
        identity: TokenizerIdentity,
    ) -> None:
        self._encoder = encoder
        self._identity = identity

    @property
    def identity(self) -> TokenizerIdentity:
        return self._identity

    def token_boundaries(self, text: str) -> tuple[int, ...]:
        try:
            encoded = self._encoder(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
        except Exception:
            raise TokenizationError("tokenizer failed to encode normalized text") from None
        raw_offsets = encoded.get("offset_mapping")
        if not isinstance(raw_offsets, (list, tuple)) or not raw_offsets:
            raise TokenizationError("tokenizer returned no offset mapping")

        boundaries = [0]
        previous_end = 0
        for raw_offset in raw_offsets:
            if not isinstance(raw_offset, (list, tuple)) or len(raw_offset) != 2:
                raise TokenizationError("tokenizer returned an invalid offset entry")
            start, end = raw_offset
            if (
                not isinstance(start, int)
                or isinstance(start, bool)
                or not isinstance(end, int)
                or isinstance(end, bool)
                or start < previous_end
                or end <= previous_end
                or start > end
                or end > len(text)
            ):
                raise TokenizationError("tokenizer offsets are invalid or overlapping")
            boundaries.append(end)
            previous_end = end

        if boundaries[-1] < len(text):
            boundaries[-1] = len(text)
        return tuple(boundaries)
