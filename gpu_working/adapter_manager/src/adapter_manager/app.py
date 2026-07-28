from __future__ import annotations

import logging
import re
import sys
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

from adapter_manager.api_models import (
    ChatCompletionRequest,
    LiveResponse,
    LoadLoraRequest,
    LoadLoraResponse,
    ReadyResponse,
    UnloadLoraRequest,
    UnloadLoraResponse,
)
from adapter_manager.auth import AuthPolicy
from adapter_manager.cache import CacheManager
from adapter_manager.config import Settings
from adapter_manager.contracts import ContractValidator
from adapter_manager.errors import AdapterManagerError, ErrorCode
from adapter_manager.events import EventLogger, StructuredEventLogger
from adapter_manager.metrics import Metrics
from adapter_manager.secrets import AwsSecretResolver, SecretResolver
from adapter_manager.service import AdapterManager
from adapter_manager.source import ArtifactSource, S3ArtifactSource
from adapter_manager.telemetry import GpuTelemetry, NvidiaSmiGpuTelemetry
from adapter_manager.vllm import HttpVllmClient, VllmClient

LOGGER = logging.getLogger("adapter_manager")
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def create_app(
    settings: Settings,
    *,
    source: ArtifactSource | None = None,
    vllm: VllmClient | None = None,
    secret_resolver: SecretResolver | None = None,
    contract_root: Path | None = None,
    events: EventLogger | None = None,
    gpu_telemetry: GpuTelemetry | None = None,
) -> FastAPI:
    source = source or S3ArtifactSource(
        region=settings.aws_region,
        timeout_seconds=settings.download_timeout_seconds,
    )
    vllm = vllm or HttpVllmClient(
        base_url=settings.vllm_internal_base_url,
        timeout_seconds=settings.vllm_timeout_seconds,
    )
    secret_resolver = secret_resolver or AwsSecretResolver(region=settings.aws_region)
    events = events or StructuredEventLogger(sys.stdout)
    gpu_telemetry = gpu_telemetry or NvidiaSmiGpuTelemetry()
    validator = ContractValidator(contract_root or settings.w0_contract_root)
    metrics = Metrics()
    manager = AdapterManager(
        settings=settings,
        source=source,
        cache=CacheManager(settings.cache_root),
        validator=validator,
        vllm=vllm,
        auth=AuthPolicy(settings, secret_resolver),
        metrics=metrics,
        events=events,
        gpu_telemetry=gpu_telemetry,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await manager.initialize()
        try:
            yield
        finally:
            await manager.close()

    app = FastAPI(
        title="Personal LoRA Working Adapter Manager",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.manager = manager

    @app.middleware("http")
    async def request_context(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        incoming = request.headers.get("x-request-id", "")
        request_id = incoming if REQUEST_ID_PATTERN.fullmatch(incoming) else str(uuid.uuid4())
        request.state.request_id = request_id
        try:
            response = await call_next(request)
        except Exception:
            LOGGER.exception(
                "unhandled Adapter Manager exception requestId=%s method=%s path=%s",
                request_id,
                request.method,
                request.url.path,
            )
            error = AdapterManagerError(
                ErrorCode.INTERNAL_ERROR,
                "internal Adapter Manager error",
            )
            metrics.record_error(error.code.value)
            response = error.response(request_id)
        response.headers["x-request-id"] = request_id
        metrics.record_request(request.url.path, response.status_code)
        return response

    @app.exception_handler(AdapterManagerError)
    async def adapter_manager_error_handler(
        request: Request,
        error: AdapterManagerError,
    ) -> JSONResponse:
        metrics.record_error(error.code.value)
        return error.response(_request_id(request))

    @app.exception_handler(RequestValidationError)
    async def request_validation_error_handler(
        request: Request,
        _error: RequestValidationError,
    ) -> JSONResponse:
        error = AdapterManagerError(
            ErrorCode.INVALID_REQUEST,
            "request body violates the frozen W0 contract",
        )
        metrics.record_error(error.code.value)
        return error.response(_request_id(request))

    async def authorize(request: Request) -> None:
        await manager.auth.verify(request)

    @app.post(
        "/v1/load_lora_adapter",
        response_model=LoadLoraResponse,
        dependencies=[Depends(authorize)],
    )
    async def load_lora_adapter(payload: LoadLoraRequest) -> LoadLoraResponse:
        return await manager.load_adapter(payload)

    @app.post(
        "/v1/unload_lora_adapter",
        response_model=UnloadLoraResponse,
        dependencies=[Depends(authorize)],
    )
    async def unload_lora_adapter(payload: UnloadLoraRequest) -> UnloadLoraResponse:
        return await manager.unload_adapter(payload)

    @app.post(
        "/v1/chat/completions",
        dependencies=[Depends(authorize)],
        response_model=None,
    )
    async def chat_completions(payload: ChatCompletionRequest) -> Response:
        if payload.stream:
            stream = await manager.stream_chat(payload)
            return StreamingResponse(
                stream,
                status_code=200,
                headers={"content-type": stream.content_type},
            )
        reply = await manager.chat(payload)
        return Response(
            content=reply.content,
            status_code=reply.status_code,
            headers={"content-type": reply.content_type},
        )

    @app.get("/health/live", response_model=LiveResponse)
    async def health_live() -> LiveResponse:
        return LiveResponse()

    @app.get("/health/ready", response_model=ReadyResponse)
    async def health_ready() -> ReadyResponse:
        return await manager.readiness()

    @app.get("/metrics", response_model=None)
    async def prometheus_metrics() -> PlainTextResponse:
        manager.sync_concurrency_metrics()
        return PlainTextResponse(
            metrics.render(),
            media_type="text/plain; version=0.0.4",
        )

    return app


def create_app_from_env() -> FastAPI:
    return create_app(Settings.from_env())


def _request_id(request: Request) -> str:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) and value else str(uuid.uuid4())
