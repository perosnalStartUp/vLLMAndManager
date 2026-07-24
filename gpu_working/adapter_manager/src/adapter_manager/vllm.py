from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol, cast

import httpx


class VllmError(Exception):
    pass


class VllmUnavailable(VllmError):
    pass


class VllmLoadRejected(VllmError):
    def __init__(self, *, transient: bool) -> None:
        super().__init__("vLLM rejected the adapter load")
        self.transient = transient


class VllmRequestRejected(VllmError):
    def __init__(self, *, status_code: int, unknown_model: bool) -> None:
        super().__init__("vLLM rejected the generation request")
        self.status_code = status_code
        self.unknown_model = unknown_model


@dataclass(frozen=True, slots=True)
class RuntimeReply:
    status_code: int
    content: bytes
    content_type: str


class RuntimeStream(Protocol):
    @property
    def content_type(self) -> str: ...

    def __aiter__(self) -> Any: ...

    async def close(self) -> None: ...


class VllmClient(Protocol):
    async def list_models(self) -> set[str]: ...

    async def load_adapter(self, runtime_name: str, local_path: PathLike) -> None: ...

    async def unload_adapter(self, runtime_name: str) -> bool: ...

    async def chat(self, payload: dict[str, Any]) -> RuntimeReply: ...

    async def stream_chat(self, payload: dict[str, Any]) -> RuntimeStream: ...

    async def close(self) -> None: ...


PathLike = str


class _HttpRuntimeStream:
    def __init__(self, response: httpx.Response) -> None:
        self._response = response
        self._closed = False

    @property
    def content_type(self) -> str:
        return cast(
            str,
            self._response.headers.get("content-type", "application/octet-stream"),
        )

    def __aiter__(self) -> Any:
        return self._response.aiter_bytes()

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self._response.aclose()


class HttpVllmClient:
    def __init__(self, *, base_url: str, timeout_seconds: float) -> None:
        timeout = httpx.Timeout(timeout_seconds)
        self._client = httpx.AsyncClient(base_url=base_url, timeout=timeout)

    async def list_models(self) -> set[str]:
        try:
            response = await self._client.get("/v1/models")
        except httpx.HTTPError as error:
            raise VllmUnavailable("vLLM model list is unavailable") from error
        if response.status_code != 200:
            raise VllmUnavailable("vLLM model list is unavailable")
        try:
            body = response.json()
            data = body["data"]
            return {
                item["id"]
                for item in data
                if isinstance(item, dict) and isinstance(item.get("id"), str)
            }
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise VllmUnavailable("vLLM returned an invalid model list") from error

    async def load_adapter(self, runtime_name: str, local_path: PathLike) -> None:
        try:
            response = await self._client.post(
                "/v1/load_lora_adapter",
                json={"lora_name": runtime_name, "lora_path": local_path},
            )
        except httpx.HTTPError as error:
            raise VllmUnavailable("vLLM load endpoint is unavailable") from error
        if response.status_code < 200 or response.status_code >= 300:
            raise VllmLoadRejected(transient=response.status_code >= 500)

    async def unload_adapter(self, runtime_name: str) -> bool:
        try:
            response = await self._client.post(
                "/v1/unload_lora_adapter",
                json={"lora_name": runtime_name},
            )
        except httpx.HTTPError as error:
            raise VllmUnavailable("vLLM unload endpoint is unavailable") from error
        if response.status_code in {404, 409}:
            return False
        if response.status_code < 200 or response.status_code >= 300:
            raise VllmUnavailable("vLLM unload endpoint rejected the request")
        return True

    async def chat(self, payload: dict[str, Any]) -> RuntimeReply:
        try:
            response = await self._client.post("/v1/chat/completions", json=payload)
        except httpx.HTTPError as error:
            raise VllmUnavailable("vLLM generation endpoint is unavailable") from error
        self._raise_for_chat_status(response)
        return RuntimeReply(
            status_code=response.status_code,
            content=response.content,
            content_type=response.headers.get("content-type", "application/json"),
        )

    async def stream_chat(self, payload: dict[str, Any]) -> RuntimeStream:
        request = self._client.build_request("POST", "/v1/chat/completions", json=payload)
        try:
            response = await self._client.send(request, stream=True)
        except httpx.HTTPError as error:
            raise VllmUnavailable("vLLM streaming endpoint is unavailable") from error
        try:
            self._raise_for_chat_status(response)
        except VllmRequestRejected:
            await response.aclose()
            raise
        return _HttpRuntimeStream(response)

    async def close(self) -> None:
        await self._client.aclose()

    @staticmethod
    def _raise_for_chat_status(response: httpx.Response) -> None:
        if 200 <= response.status_code < 300:
            return
        unknown_model = response.status_code in {400, 404}
        raise VllmRequestRejected(
            status_code=response.status_code,
            unknown_model=unknown_model,
        )
