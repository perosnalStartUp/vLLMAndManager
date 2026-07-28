from __future__ import annotations

from collections.abc import Mapping

import pytest

from dataset_builder.tokenization import (
    OffsetMappingTokenizer,
    TokenBoundaryTokenizer,
    TokenizationError,
    TokenizerIdentity,
)

IDENTITY = TokenizerIdentity(
    repo="Qwen/Qwen2.5-7B-Instruct",
    revision="a09a35458c702b33eeacc393d103063234e8bc28",
)


class RecordingEncoder:
    def __init__(self, offsets: object) -> None:
        self.offsets = offsets
        self.calls: list[tuple[str, bool, bool]] = []

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_offsets_mapping: bool,
    ) -> Mapping[str, object]:
        self.calls.append((text, add_special_tokens, return_offsets_mapping))
        return {"offset_mapping": self.offsets}


def test_offset_adapter_exposes_the_tokenizer_port_and_preserves_gaps() -> None:
    encoder = RecordingEncoder([(0, 1), (2, 4)])
    tokenizer = OffsetMappingTokenizer(encoder=encoder, identity=IDENTITY)

    assert isinstance(tokenizer, TokenBoundaryTokenizer)
    assert tokenizer.identity == IDENTITY
    assert tokenizer.token_boundaries("a bc ") == (0, 1, 5)
    assert encoder.calls == [("a bc ", False, True)]


@pytest.mark.parametrize(
    "offsets",
    [
        None,
        [],
        [(0, 1), (0, 2)],
        [(0, 0)],
        [(0, 99)],
        [("0", 1)],
        [(0, 1, 2)],
    ],
)
def test_offset_adapter_rejects_invalid_mappings(offsets: object) -> None:
    tokenizer = OffsetMappingTokenizer(
        encoder=RecordingEncoder(offsets),
        identity=IDENTITY,
    )

    with pytest.raises(TokenizationError):
        tokenizer.token_boundaries("text")


def test_offset_adapter_redacts_encoder_exception_details() -> None:
    class FailingEncoder:
        def __call__(
            self,
            text: str,
            *,
            add_special_tokens: bool,
            return_offsets_mapping: bool,
        ) -> Mapping[str, object]:
            raise RuntimeError(f"must not leak {text}")

    tokenizer = OffsetMappingTokenizer(encoder=FailingEncoder(), identity=IDENTITY)

    with pytest.raises(
        TokenizationError,
        match="tokenizer failed to encode normalized text",
    ) as captured:
        tokenizer.token_boundaries("private-source-content")
    assert "private-source-content" not in str(captured.value)
    assert captured.value.__cause__ is None
