from __future__ import annotations

import asyncio
from typing import Any, Protocol

import boto3
from botocore.exceptions import BotoCoreError, ClientError


class SecretResolver(Protocol):
    async def resolve(self, secret_id: str) -> str: ...


class AwsSecretResolver:
    def __init__(self, *, region: str, clients: dict[str, Any] | None = None) -> None:
        self._region = region
        self._clients = clients or {}

    async def resolve(self, secret_id: str) -> str:
        return await asyncio.to_thread(self._resolve_sync, secret_id)

    def _resolve_sync(self, secret_id: str) -> str:
        parts = secret_id.split(":", 5)
        if len(parts) < 6 or parts[0] != "arn" or parts[2] not in {"secretsmanager", "ssm"}:
            raise RuntimeError(
                "WORKING_API_KEY_SECRET_ID must be a Secrets Manager or SSM parameter ARN"
            )
        service = parts[2]
        client = self._clients.get(service)
        if client is None:
            client = boto3.client(service, region_name=self._region)
            self._clients[service] = client
        try:
            if service == "secretsmanager":
                response = client.get_secret_value(SecretId=secret_id)
                value = response.get("SecretString")
            else:
                response = client.get_parameter(Name=secret_id, WithDecryption=True)
                value = response.get("Parameter", {}).get("Value")
        except (BotoCoreError, ClientError) as error:
            raise RuntimeError("cannot resolve the configured Working API credential") from error
        if not isinstance(value, str) or not value:
            raise RuntimeError("configured Working API credential is empty or binary")
        return value


class StaticSecretResolver:
    """Test-only resolver; do not construct it from an environment secret value."""

    def __init__(self, value: str) -> None:
        self._value = value

    async def resolve(self, _secret_id: str) -> str:
        return self._value
