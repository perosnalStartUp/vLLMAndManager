from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast

from adapter_manager.api_models import (
    ChatCompletionRequest,
    LoadLoraRequest,
    LoadLoraResponse,
    ReadyResponse,
    UnloadLoraRequest,
    UnloadLoraResponse,
)
from adapter_manager.artifact import ArtifactMaterializer, MaterializedArtifact
from adapter_manager.auth import AuthPolicy
from adapter_manager.cache import CacheEntry, CacheManager
from adapter_manager.config import Settings
from adapter_manager.contracts import CHAT_TEMPLATE_SHA256, MODEL_REVISION, ContractValidator
from adapter_manager.errors import AdapterManagerError, ErrorCode
from adapter_manager.limiter import BoundedConcurrency
from adapter_manager.metrics import Metrics
from adapter_manager.registry import (
    AdapterIdentity,
    AdapterLease,
    AdapterRegistry,
    SingleFlight,
)
from adapter_manager.source import (
    ArtifactSource,
    SourceError,
)
from adapter_manager.vllm import (
    RuntimeReply,
    RuntimeStream,
    VllmClient,
    VllmLoadRejected,
    VllmRequestRejected,
    VllmUnavailable,
)


class RequestAdmission:
    def __init__(self, manager: AdapterManager) -> None:
        self._manager = manager
        self._released = False

    @classmethod
    async def acquire(cls, manager: AdapterManager) -> RequestAdmission:
        await manager.request_limiter.acquire()
        manager._sync_concurrency_metrics()
        return cls(manager)

    async def release(self) -> None:
        if not self._released:
            self._released = True
            await self._manager.request_limiter.release()
            self._manager._sync_concurrency_metrics()

    async def __aenter__(self) -> RequestAdmission:
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.release()


class ManagedChatStream:
    def __init__(
        self,
        upstream: RuntimeStream,
        adapter_lease: AdapterLease,
        admission: RequestAdmission,
    ) -> None:
        self._upstream = upstream
        self._adapter_lease = adapter_lease
        self._admission = admission
        self._closed = False

    @property
    def content_type(self) -> str:
        return self._upstream.content_type

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._upstream:
                yield chunk
        finally:
            await self.close()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await self._upstream.close()
        finally:
            try:
                await self._adapter_lease.release()
            finally:
                await self._admission.release()


class AdapterManager:
    def __init__(
        self,
        *,
        settings: Settings,
        source: ArtifactSource,
        cache: CacheManager,
        validator: ContractValidator,
        vllm: VllmClient,
        auth: AuthPolicy,
        metrics: Metrics,
    ) -> None:
        self.settings = settings
        self.source = source
        self.cache = cache
        self.validator = validator
        self.vllm = vllm
        self.auth = auth
        self.metrics = metrics
        self.registry = AdapterRegistry()
        self.single_flight: SingleFlight[LoadLoraResponse] = SingleFlight()
        self.request_limiter = BoundedConcurrency(
            limit=settings.request_concurrency,
            queue_limit=settings.request_queue_limit,
        )
        self.load_limiter = asyncio.Semaphore(settings.load_concurrency)
        self.materializer = ArtifactMaterializer(settings, source, cache, validator)
        self._model_manifest: dict[str, Any] | None = None
        self._initialization_error: str | None = None
        self._initialize_lock = asyncio.Lock()

    async def initialize(self) -> None:
        await self._try_initialize_dependencies()

    async def close(self) -> None:
        await self.vllm.close()

    async def load_adapter(self, request: LoadLoraRequest) -> LoadLoraResponse:
        admission = await RequestAdmission.acquire(self)
        try:
            self._require_initialized()
            # Only identical publication descriptors may share a result. Hash identity still
            # coordinates valid callers, while a conflicting path/version/name must be validated
            # and rejected independently instead of inheriting another caller's success.
            key = (
                request.loraId,
                request.artifactSha256,
                request.artifactVersion,
                request.lora_name,
                request.lora_path,
                request.modelId,
            )
            return await self.single_flight.do(key, lambda: self._load_once(request))
        finally:
            await admission.release()

    async def unload_adapter(self, request: UnloadLoraRequest) -> UnloadLoraResponse:
        admission = await RequestAdmission.acquire(self)
        try:
            identity = await self.registry.begin_unload(request.lora_name)
            if identity is None:
                return UnloadLoraResponse(
                    status="notLoaded",
                    runtimeLoraName=request.lora_name,
                )
            try:
                removed = await self.vllm.unload_adapter(identity.runtime_name)
            except VllmUnavailable as error:
                await self.registry.finish_unload(identity.runtime_name, remove=False)
                raise AdapterManagerError(
                    ErrorCode.VLLM_UNAVAILABLE,
                    "vLLM is unavailable while unloading the adapter",
                ) from error
            await self.registry.finish_unload(identity.runtime_name, remove=True)
            return UnloadLoraResponse(
                status="unloaded" if removed else "notLoaded",
                runtimeLoraName=request.lora_name,
            )
        finally:
            await admission.release()

    async def chat(self, request: ChatCompletionRequest) -> RuntimeReply:
        admission = await RequestAdmission.acquire(self)
        lease: AdapterLease | None = None
        try:
            self._validate_chat_limits(request)
            lease = await self._acquire_runtime_adapter(request.model)
            reply = await self.vllm.chat(request.upstream_payload())
            self._validate_chat_response(request.model, reply)
            return reply
        except VllmRequestRejected as error:
            if error.unknown_model:
                if lease is not None:
                    await lease.release()
                    lease = None
                await self.registry.invalidate(request.model)
                raise AdapterManagerError(
                    ErrorCode.ADAPTER_NOT_LOADED,
                    "vLLM no longer has the requested adapter loaded",
                ) from error
            raise AdapterManagerError(
                ErrorCode.VLLM_UNAVAILABLE,
                "vLLM rejected the generation request",
            ) from error
        except VllmUnavailable as error:
            raise AdapterManagerError(
                ErrorCode.VLLM_UNAVAILABLE,
                "vLLM generation endpoint is unavailable",
            ) from error
        finally:
            if lease is not None:
                await lease.release()
            await admission.release()

    async def stream_chat(self, request: ChatCompletionRequest) -> ManagedChatStream:
        admission: RequestAdmission | None = await RequestAdmission.acquire(self)
        lease: AdapterLease | None = None
        try:
            self._validate_chat_limits(request)
            lease = await self._acquire_runtime_adapter(request.model)
            upstream = await self.vllm.stream_chat(request.upstream_payload())
            if not upstream.content_type.lower().startswith("text/event-stream"):
                await upstream.close()
                raise AdapterManagerError(
                    ErrorCode.VLLM_UNAVAILABLE,
                    "vLLM streaming response has an unexpected content type",
                )
            assert admission is not None
            stream = ManagedChatStream(upstream, lease, admission)
            lease = None
            admission = None
            return stream
        except VllmRequestRejected as error:
            if error.unknown_model:
                if lease is not None:
                    await lease.release()
                    lease = None
                await self.registry.invalidate(request.model)
                raise AdapterManagerError(
                    ErrorCode.ADAPTER_NOT_LOADED,
                    "vLLM no longer has the requested adapter loaded",
                ) from error
            raise AdapterManagerError(
                ErrorCode.VLLM_UNAVAILABLE,
                "vLLM rejected the generation request",
            ) from error
        except VllmUnavailable as error:
            raise AdapterManagerError(
                ErrorCode.VLLM_UNAVAILABLE,
                "vLLM streaming endpoint is unavailable",
            ) from error
        finally:
            if lease is not None:
                await lease.release()
            if admission is not None:
                await admission.release()

    async def readiness(self) -> ReadyResponse:
        if self._model_manifest is None or self._initialization_error is not None:
            await self._try_initialize_dependencies()
        if self._model_manifest is None:
            raise AdapterManagerError(
                ErrorCode.VLLM_UNAVAILABLE,
                "Adapter Manager initialization is incomplete",
            )
        if not self.cache.writable(self.settings.disk_fatal_free_bytes):
            raise AdapterManagerError(
                ErrorCode.VLLM_UNAVAILABLE,
                "adapter cache is not writable or is below the fatal free-space threshold",
            )
        try:
            models = await self.vllm.list_models()
        except VllmUnavailable as error:
            raise AdapterManagerError(
                ErrorCode.VLLM_UNAVAILABLE,
                "vLLM is not reachable",
            ) from error
        if self._model_manifest["modelId"] not in models:
            raise AdapterManagerError(
                ErrorCode.VLLM_UNAVAILABLE,
                "vLLM is not serving the frozen base model identity",
            )
        return ReadyResponse(
            modelRevision=MODEL_REVISION,
            tokenizerRevision=MODEL_REVISION,
            chatTemplateSha256=CHAT_TEMPLATE_SHA256,
        )

    @asynccontextmanager
    async def admitted(self) -> AsyncIterator[None]:
        admission = await RequestAdmission.acquire(self)
        try:
            yield
        finally:
            await admission.release()

    async def _try_initialize_dependencies(self) -> None:
        async with self._initialize_lock:
            self._initialization_error = None
            try:
                self.cache.initialize()
                await self.auth.initialize()
                model_bytes = await self.source.read_bytes(
                    self.settings.model_manifest_s3_uri,
                    max_bytes=self.settings.max_manifest_bytes,
                )
                model_manifest = self.validator.validate_model_manifest(model_bytes)
                self.cache.write_model_manifest(model_bytes)
                models = await self.vllm.list_models()
                if model_manifest["modelId"] not in models:
                    raise RuntimeError("vLLM does not expose the frozen base model identity")
                for runtime_name in models - {model_manifest["modelId"]}:
                    await self.vllm.unload_adapter(runtime_name)
                self._model_manifest = model_manifest
            except (
                SourceError,
                AdapterManagerError,
                VllmUnavailable,
                RuntimeError,
                OSError,
            ) as error:
                self._initialization_error = type(error).__name__
                self._model_manifest = None

    async def _load_once(self, request: LoadLoraRequest) -> LoadLoraResponse:
        model_manifest = self._require_initialized()
        candidate = AdapterIdentity(
            lora_id=request.loraId,
            artifact_sha256=request.artifactSha256,
            runtime_name=request.lora_name,
            local_path=self.cache.entry_path(request.loraId, request.artifactSha256),
        )
        existing = await self.registry.ensure_name_available(candidate)
        if existing is not None and existing.state == "loaded":
            if existing.in_flight > 0:
                models = await self._list_models_or_error()
                if request.lora_name not in models:
                    raise AdapterManagerError(
                        ErrorCode.ADAPTER_IN_USE,
                        "adapter runtime state changed while requests are in flight",
                    )
            else:
                models = await self._list_models_or_error()
                if request.lora_name not in models:
                    await self.registry.invalidate(request.lora_name)
                    existing = None
            if existing is not None:
                self.cache.touch(existing.identity.local_path)
                self.metrics.record_load("hit")
                return LoadLoraResponse(
                    runtimeLoraName=request.lora_name,
                    artifactSha256=request.artifactSha256,
                    cacheStatus="hit",
                )

        async with self.load_limiter:
            materialized = await self.materializer.materialize(request, model_manifest)
            identity = AdapterIdentity(
                lora_id=materialized.publication.lora_id,
                artifact_sha256=materialized.publication.artifact_sha256,
                runtime_name=materialized.publication.runtime_lora_name,
                local_path=materialized.local_path,
            )
            await self.registry.ensure_name_available(identity)
            models = await self._list_models_or_error()
            if identity.runtime_name in models:
                try:
                    await self.vllm.unload_adapter(identity.runtime_name)
                except VllmUnavailable as error:
                    raise AdapterManagerError(
                        ErrorCode.VLLM_UNAVAILABLE,
                        "vLLM cannot clear stale adapter state",
                    ) from error
            try:
                await self.vllm.load_adapter(identity.runtime_name, str(identity.local_path))
            except VllmLoadRejected as error:
                raise AdapterManagerError(
                    ErrorCode.ADAPTER_LOAD_FAILED,
                    "vLLM rejected the validated adapter",
                    retryable=error.transient,
                ) from error
            except VllmUnavailable as error:
                raise AdapterManagerError(
                    ErrorCode.VLLM_UNAVAILABLE,
                    "vLLM load endpoint is unavailable",
                ) from error
            models = await self._list_models_or_error()
            if identity.runtime_name not in models:
                raise AdapterManagerError(
                    ErrorCode.ADAPTER_LOAD_FAILED,
                    "vLLM did not expose the adapter after accepting the load",
                )
            await self.registry.register_loaded(identity)
            await self._evict_to_limit(protected=identity)
            self.metrics.record_load(materialized.cache_status)
            return self._load_response(materialized)

    async def _acquire_runtime_adapter(self, runtime_name: str) -> AdapterLease:
        lease = await self.registry.acquire(runtime_name)
        try:
            models = await self._list_models_or_error()
            if runtime_name not in models:
                await lease.release()
                await self.registry.invalidate(runtime_name)
                raise AdapterManagerError(
                    ErrorCode.ADAPTER_NOT_LOADED,
                    "requested adapter is no longer loaded in vLLM",
                )
            self.cache.touch(lease.identity.local_path)
            return lease
        except BaseException:
            await lease.release()
            raise

    async def _list_models_or_error(self) -> set[str]:
        try:
            return await self.vllm.list_models()
        except VllmUnavailable as error:
            raise AdapterManagerError(
                ErrorCode.VLLM_UNAVAILABLE,
                "vLLM is unavailable",
            ) from error

    async def _evict_to_limit(self, *, protected: AdapterIdentity) -> None:
        entries = sorted(self.cache.entries(), key=lambda item: item.last_used)
        total = sum(entry.size_bytes for entry in entries)
        for entry in entries:
            if total <= self.settings.max_cache_bytes:
                return
            if (
                entry.lora_id == protected.lora_id
                and entry.artifact_sha256 == protected.artifact_sha256
            ):
                continue
            if await self._evict_entry(entry):
                total -= entry.size_bytes

    async def _evict_entry(self, entry: CacheEntry) -> bool:
        snapshot = await self.registry.find_by_artifact(entry.lora_id, entry.artifact_sha256)
        if snapshot is not None:
            if snapshot.in_flight > 0 or snapshot.state != "loaded":
                return False
            identity = await self.registry.begin_unload(snapshot.identity.runtime_name)
            if identity is None:
                return False
            try:
                await self.vllm.unload_adapter(identity.runtime_name)
            except VllmUnavailable:
                await self.registry.finish_unload(identity.runtime_name, remove=False)
                return False
            await self.registry.finish_unload(identity.runtime_name, remove=True)
        self.cache.remove_entry(entry.lora_id, entry.artifact_sha256)
        return True

    def _require_initialized(self) -> dict[str, Any]:
        if self._model_manifest is None:
            raise AdapterManagerError(
                ErrorCode.VLLM_UNAVAILABLE,
                "Adapter Manager is not ready",
            )
        return self._model_manifest

    def _validate_chat_limits(self, request: ChatCompletionRequest) -> None:
        if request.max_tokens is not None and request.max_tokens > self.settings.max_output_tokens:
            raise AdapterManagerError(
                ErrorCode.INVALID_REQUEST,
                "max_tokens exceeds the configured Working output limit",
            )

    @staticmethod
    def _validate_chat_response(runtime_name: str, reply: RuntimeReply) -> None:
        if not reply.content_type.lower().startswith("application/json"):
            raise AdapterManagerError(
                ErrorCode.VLLM_UNAVAILABLE,
                "vLLM returned an unexpected response content type",
            )
        try:
            body = json.loads(reply.content)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise AdapterManagerError(
                ErrorCode.VLLM_UNAVAILABLE,
                "vLLM returned invalid JSON",
            ) from error
        if (
            not isinstance(body, dict)
            or body.get("model") != runtime_name
            or not isinstance(body.get("choices"), list)
            or not body["choices"]
        ):
            raise AdapterManagerError(
                ErrorCode.VLLM_UNAVAILABLE,
                "vLLM response does not identify the requested adapter",
            )

    @staticmethod
    def _load_response(materialized: MaterializedArtifact) -> LoadLoraResponse:
        cache_status = cast(Any, materialized.cache_status)
        return LoadLoraResponse(
            runtimeLoraName=materialized.publication.runtime_lora_name,
            artifactSha256=materialized.publication.artifact_sha256,
            cacheStatus=cache_status,
        )

    def _sync_concurrency_metrics(self) -> None:
        self.metrics.in_flight = self.request_limiter.active
        self.metrics.queue_depth = self.request_limiter.waiting

    def sync_concurrency_metrics(self) -> None:
        self._sync_concurrency_metrics()
