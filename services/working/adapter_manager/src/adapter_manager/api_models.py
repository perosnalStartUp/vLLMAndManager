from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr
from pydantic.types import StringConstraints

UUID_PATTERN = r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
SHA256_PATTERN = r"^[0-9a-f]{64}$"
RUNTIME_LORA_NAME_PATTERN = (
    r"^lora-[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-"
    r"[89ab][0-9a-f]{3}-[0-9a-f]{12}-[0-9a-f]{12}$"
)
ARTIFACT_VERSION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
S3_PREFIX_PATTERN = r"^s3://[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]/.+/$"

UuidString = Annotated[str, StringConstraints(pattern=UUID_PATTERN)]
Sha256String = Annotated[str, StringConstraints(pattern=SHA256_PATTERN)]
RuntimeLoraName = Annotated[str, StringConstraints(pattern=RUNTIME_LORA_NAME_PATTERN)]
ArtifactVersion = Annotated[str, StringConstraints(pattern=ARTIFACT_VERSION_PATTERN)]
S3Prefix = Annotated[str, StringConstraints(pattern=S3_PREFIX_PATTERN)]


class StrictContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class LoadLoraRequest(StrictContractModel):
    lora_name: RuntimeLoraName
    lora_path: S3Prefix
    loraId: UuidString
    artifactVersion: ArtifactVersion
    artifactSha256: Sha256String
    modelId: Literal["qwen-7b"]


class LoadLoraResponse(StrictContractModel):
    status: Literal["loaded"] = "loaded"
    runtimeLoraName: RuntimeLoraName
    artifactSha256: Sha256String
    modelId: Literal["qwen-7b"] = "qwen-7b"
    cacheStatus: Literal["hit", "downloaded"]


class UnloadLoraRequest(StrictContractModel):
    lora_name: RuntimeLoraName


class UnloadLoraResponse(StrictContractModel):
    status: Literal["unloaded", "notLoaded"]
    runtimeLoraName: RuntimeLoraName


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    role: Literal["system", "user", "assistant", "tool"]
    content: StrictStr


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    model: RuntimeLoraName
    messages: Annotated[list[ChatMessage], Field(min_length=1)]
    max_tokens: Annotated[StrictInt, Field(ge=1)] | None = None
    temperature: Annotated[float, Field(ge=0)] | None = None
    top_p: Annotated[float, Field(gt=0, le=1)] | None = None
    stream: StrictBool = False

    def upstream_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=True)


class LiveResponse(StrictContractModel):
    status: Literal["live"] = "live"


class ReadyResponse(StrictContractModel):
    status: Literal["ready"] = "ready"
    modelId: Literal["qwen-7b"] = "qwen-7b"
    modelRevision: Literal["a09a35458c702b33eeacc393d103063234e8bc28"]
    tokenizerRevision: Literal["a09a35458c702b33eeacc393d103063234e8bc28"]
    chatTemplateSha256: Literal["cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f"]
    vllmReachable: Literal[True] = True
    cacheWritable: Literal[True] = True
