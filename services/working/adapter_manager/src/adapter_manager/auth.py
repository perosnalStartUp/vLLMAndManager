from __future__ import annotations

import hmac

from fastapi import Request

from adapter_manager.config import Settings
from adapter_manager.errors import AdapterManagerError, ErrorCode
from adapter_manager.secrets import SecretResolver


class AuthPolicy:
    def __init__(self, settings: Settings, resolver: SecretResolver) -> None:
        self._settings = settings
        self._resolver = resolver
        self._api_key: str | None = None

    async def initialize(self) -> None:
        if self._settings.auth_mode == "https-bearer":
            secret_id = self._settings.working_api_key_secret_id
            if secret_id is None:
                raise RuntimeError("bearer authentication is missing its secret identifier")
            self._api_key = await self._resolver.resolve(secret_id)

    async def verify(self, request: Request) -> None:
        authorization = request.headers.get("authorization")
        if self._settings.auth_mode == "private-http-no-secret":
            if authorization is not None:
                raise AdapterManagerError(
                    ErrorCode.AUTHENTICATION_REQUIRED,
                    "credentials are disabled in private-http-no-secret development mode",
                )
            return

        if request.url.scheme != "https":
            raise AdapterManagerError(
                ErrorCode.AUTHENTICATION_REQUIRED,
                "bearer authentication requires an encrypted transport",
            )
        if self._api_key is None:
            raise AdapterManagerError(
                ErrorCode.AUTHENTICATION_REQUIRED,
                "Working API credential is unavailable",
            )
        scheme, separator, value = (authorization or "").partition(" ")
        if (
            separator != " "
            or scheme.lower() != "bearer"
            or not value
            or not hmac.compare_digest(value, self._api_key)
        ):
            raise AdapterManagerError(
                ErrorCode.AUTHENTICATION_REQUIRED,
                "valid bearer authentication is required",
            )
