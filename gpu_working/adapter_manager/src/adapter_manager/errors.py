from __future__ import annotations

from enum import StrEnum
from typing import Any

from fastapi.responses import JSONResponse


class ErrorCode(StrEnum):
    AUTHENTICATION_REQUIRED = "AUTHENTICATION_REQUIRED"
    INVALID_REQUEST = "INVALID_REQUEST"
    ADAPTER_SOURCE_FORBIDDEN = "ADAPTER_SOURCE_FORBIDDEN"
    ADAPTER_NOT_READY = "ADAPTER_NOT_READY"
    ADAPTER_NOT_LOADED = "ADAPTER_NOT_LOADED"
    ADAPTER_IN_USE = "ADAPTER_IN_USE"
    ARTIFACT_INCOMPATIBLE = "ARTIFACT_INCOMPATIBLE"
    ARTIFACT_CORRUPT = "ARTIFACT_CORRUPT"
    ADAPTER_LOAD_FAILED = "ADAPTER_LOAD_FAILED"
    SATURATED = "SATURATED"
    VLLM_UNAVAILABLE = "VLLM_UNAVAILABLE"
    INTERNAL_ERROR = "INTERNAL_ERROR"


DEFAULT_ERROR_PROPERTIES: dict[ErrorCode, tuple[int, bool]] = {
    ErrorCode.AUTHENTICATION_REQUIRED: (401, False),
    ErrorCode.INVALID_REQUEST: (400, False),
    ErrorCode.ADAPTER_SOURCE_FORBIDDEN: (403, False),
    ErrorCode.ADAPTER_NOT_READY: (409, True),
    ErrorCode.ADAPTER_NOT_LOADED: (409, True),
    ErrorCode.ADAPTER_IN_USE: (409, True),
    ErrorCode.ARTIFACT_INCOMPATIBLE: (422, False),
    ErrorCode.ARTIFACT_CORRUPT: (422, False),
    ErrorCode.ADAPTER_LOAD_FAILED: (503, True),
    ErrorCode.SATURATED: (429, True),
    ErrorCode.VLLM_UNAVAILABLE: (503, True),
    ErrorCode.INTERNAL_ERROR: (500, False),
}


class AdapterManagerError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        default_status, default_retryable = DEFAULT_ERROR_PROPERTIES[code]
        self.code = code
        self.message = message
        self.status_code = default_status if status_code is None else status_code
        self.retryable = default_retryable if retryable is None else retryable

    def body(self, request_id: str) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code.value,
                "message": self.message,
                "retryable": self.retryable,
                "requestId": request_id,
            }
        }

    def response(self, request_id: str) -> JSONResponse:
        return JSONResponse(status_code=self.status_code, content=self.body(request_id))
