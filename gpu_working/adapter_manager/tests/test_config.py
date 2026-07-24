from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from adapter_manager.config import ConfigurationError, Settings


def test_private_http_mode_rejects_a_reusable_secret_identifier(settings: Settings) -> None:
    with pytest.raises(ConfigurationError):
        replace(settings, working_api_key_secret_id="arn:aws:secretsmanager:fixture")


def test_bearer_mode_requires_a_secret_identifier(settings: Settings) -> None:
    with pytest.raises(ConfigurationError):
        replace(settings, auth_mode="https-bearer", working_api_key_secret_id=None)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("adapter_s3_prefix", "../adapters/"),
        ("adapter_s3_prefix", "adapters//"),
        ("vllm_internal_base_url", "https://user:secret@vllm.internal"),
        ("w0_contract_root", Path("relative-contracts")),
        ("cache_root", Path("relative-cache")),
        ("max_lora_rank", 0),
        ("max_cache_bytes", 2 * 1024 * 1024),
    ],
)
def test_unsafe_runtime_configuration_fails_closed(
    settings: Settings,
    field: str,
    value: object,
) -> None:
    with pytest.raises(ConfigurationError):
        replace(settings, **{field: value})
