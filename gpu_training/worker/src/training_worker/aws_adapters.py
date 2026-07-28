"""AWS/HTTPS adapters kept behind the tested worker ports."""

from __future__ import annotations

import json
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, cast
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from training_worker.callbacks import (
    CallbackHttpError,
    CallbackTransportError,
)
from training_worker.ports import ReceivedMessage

MAX_SECRET_BYTES = 16_384
MAX_BACKEND_RESPONSE_BYTES = 16_384


class AwsAdapterError(RuntimeError):
    """Stable content-free AWS adapter failure."""


def _error_code(error: Exception) -> str | None:
    response = getattr(error, "response", None)
    if not isinstance(response, dict):
        return None
    error_value = response.get("Error")
    if not isinstance(error_value, dict):
        return None
    code = error_value.get("Code")
    return code if isinstance(code, str) else None


class AwsQueueAdapter:
    def __init__(
        self,
        *,
        client: Any,
        queue_url: str,
        initial_visibility_seconds: int,
    ) -> None:
        if not 1 <= initial_visibility_seconds <= 43_200:
            raise ValueError("initial visibility must be between 1 and 43200 seconds")
        self._client = client
        self._queue_url = queue_url
        self._initial_visibility_seconds = initial_visibility_seconds

    def receive_one(self, *, wait_seconds: int) -> ReceivedMessage | None:
        try:
            response = self._client.receive_message(
                QueueUrl=self._queue_url,
                MaxNumberOfMessages=1,
                WaitTimeSeconds=wait_seconds,
                VisibilityTimeout=self._initial_visibility_seconds,
                MessageAttributeNames=[],
                MessageSystemAttributeNames=[],
            )
        except Exception:
            raise AwsAdapterError("SQS receive failed") from None
        messages = response.get("Messages", [])
        if not isinstance(messages, list) or len(messages) > 1:
            raise AwsAdapterError("SQS receive response is invalid")
        if not messages:
            return None
        message = messages[0]
        if not isinstance(message, dict):
            raise AwsAdapterError("SQS message is invalid")
        message_id = message.get("MessageId")
        receipt_handle = message.get("ReceiptHandle")
        body = message.get("Body")
        if not all(isinstance(item, str) and item for item in [message_id, receipt_handle, body]):
            raise AwsAdapterError("SQS message fields are invalid")
        return ReceivedMessage(
            message_id=cast(str, message_id),
            receipt_handle=cast(str, receipt_handle),
            body=cast(str, body).encode("utf-8"),
        )

    def change_visibility(self, receipt_handle: str, *, timeout_seconds: int) -> None:
        try:
            self._client.change_message_visibility(
                QueueUrl=self._queue_url,
                ReceiptHandle=receipt_handle,
                VisibilityTimeout=timeout_seconds,
            )
        except Exception:
            raise AwsAdapterError("SQS visibility renewal failed") from None

    def delete(self, receipt_handle: str) -> None:
        try:
            self._client.delete_message(
                QueueUrl=self._queue_url,
                ReceiptHandle=receipt_handle,
            )
        except Exception:
            raise AwsAdapterError("SQS delete failed") from None


def _s3_key(uri: str, *, bucket: str, allowed_prefixes: tuple[str, ...]) -> str:
    parsed = urlparse(uri)
    key = parsed.path.lstrip("/")
    if (
        parsed.scheme != "s3"
        or parsed.netloc != bucket
        or not key
        or parsed.query
        or parsed.fragment
        or "%" in parsed.path
        or "\\" in key
        or "//" in key
        or any(segment in {"", ".", ".."} for segment in key.split("/"))
        or not any(key.startswith(prefix) for prefix in allowed_prefixes)
    ):
        raise AwsAdapterError("S3 URI is outside configured storage scope")
    return key


class AwsObjectStoreAdapter:
    def __init__(
        self,
        *,
        client: Any,
        bucket: str,
        kms_key_arn: str,
        allowed_prefixes: tuple[str, ...] = (
            "datasets/",
            "adapters/",
            "checkpoints/",
            "training-logs/",
        ),
    ) -> None:
        if not allowed_prefixes or any(
            not prefix or not prefix.endswith("/") for prefix in allowed_prefixes
        ):
            raise ValueError("allowed S3 prefixes must be non-empty prefixes ending in /")
        self._client = client
        self._bucket = bucket
        self._kms_key_arn = kms_key_arn
        self._allowed_prefixes = allowed_prefixes

    def read_bytes(self, uri: str, *, max_bytes: int) -> bytes:
        key = _s3_key(
            uri,
            bucket=self._bucket,
            allowed_prefixes=self._allowed_prefixes,
        )
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=key)
            content_length = response.get("ContentLength")
            if (
                not isinstance(content_length, int)
                or isinstance(content_length, bool)
                or content_length < 0
                or content_length > max_bytes
            ):
                raise AwsAdapterError("S3 object exceeds the configured read limit")
            body = response["Body"]
            payload = body.read(max_bytes + 1)
        except AwsAdapterError:
            raise
        except Exception:
            raise AwsAdapterError("S3 object read failed") from None
        if not isinstance(payload, bytes) or len(payload) != content_length:
            raise AwsAdapterError("S3 object body length differs")
        return payload

    def write_new_bytes(self, uri: str, payload: bytes) -> None:
        key = _s3_key(
            uri,
            bucket=self._bucket,
            allowed_prefixes=self._allowed_prefixes,
        )
        try:
            self._client.put_object(
                Bucket=self._bucket,
                Key=key,
                Body=payload,
                ContentLength=len(payload),
                IfNoneMatch="*",
                ServerSideEncryption="aws:kms",
                SSEKMSKeyId=self._kms_key_arn,
            )
        except Exception as error:
            if _error_code(error) in {"PreconditionFailed", "ConditionalRequestConflict"}:
                raise AwsAdapterError("immutable S3 object already exists") from None
            raise AwsAdapterError("S3 object write failed") from None

    def exists(self, uri: str) -> bool:
        key = _s3_key(
            uri,
            bucket=self._bucket,
            allowed_prefixes=self._allowed_prefixes,
        )
        try:
            self._client.head_object(Bucket=self._bucket, Key=key)
        except Exception as error:
            if _error_code(error) in {"404", "NoSuchKey", "NotFound"}:
                return False
            raise AwsAdapterError("S3 object existence check failed") from None
        return True


class AwsInstanceProtectionAdapter:
    def __init__(
        self,
        *,
        client: Any,
        asg_name: str,
        instance_id: str,
    ) -> None:
        self._client = client
        self._asg_name = asg_name
        self._instance_id = instance_id

    def set_protected(self, protected: bool) -> None:
        try:
            self._client.set_instance_protection(
                InstanceIds=[self._instance_id],
                AutoScalingGroupName=self._asg_name,
                ProtectedFromScaleIn=protected,
            )
        except Exception:
            raise AwsAdapterError("ASG instance-protection update failed") from None


class SecretTokenProvider(Protocol):
    def token(self) -> str:
        """Return an in-memory bearer token without logging it."""
        ...


class AwsSecretsTokenProvider:
    def __init__(
        self,
        *,
        client: Any,
        secret_arn: str,
        json_field: str,
    ) -> None:
        self._client = client
        self._secret_arn = secret_arn
        self._json_field = json_field
        self._cached: str | None = None

    def token(self) -> str:
        if self._cached is not None:
            return self._cached
        try:
            response = self._client.get_secret_value(SecretId=self._secret_arn)
            secret = response.get("SecretString")
            if (
                not isinstance(secret, str)
                or not secret
                or len(secret.encode("utf-8")) > MAX_SECRET_BYTES
            ):
                raise AwsAdapterError("callback secret value is invalid")
            value = json.loads(secret)
        except AwsAdapterError:
            raise
        except Exception:
            raise AwsAdapterError("callback secret retrieval failed") from None
        if not isinstance(value, dict):
            raise AwsAdapterError("callback secret JSON is invalid")
        token = value.get(self._json_field)
        if (
            not isinstance(token, str)
            or not token
            or token != token.strip()
            or any(ord(character) < 33 for character in token)
        ):
            raise AwsAdapterError("callback bearer token is invalid")
        self._cached = token
        return token


@dataclass(frozen=True, slots=True)
class HttpResponse:
    status: int
    body: bytes


class HttpTransport(Protocol):
    def request(
        self,
        *,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout_seconds: float,
        max_response_bytes: int,
    ) -> HttpResponse: ...


class UrllibHttpTransport:
    def request(
        self,
        *,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout_seconds: float,
        max_response_bytes: int,
    ) -> HttpResponse:
        request = Request(  # noqa: S310 -- strict configured HTTPS origin
            url=url,
            data=body,
            headers=headers,
            method=method,
        )
        try:
            with urlopen(  # noqa: S310 -- origin is strict deployment configuration
                request,
                timeout=timeout_seconds,
                context=ssl.create_default_context(),
            ) as response:
                payload = response.read(max_response_bytes + 1)
                status = response.status
        except HTTPError as error:
            payload = error.read(max_response_bytes + 1)
            status = error.code
        except (URLError, TimeoutError, OSError):
            raise CallbackTransportError("backend transport failed") from None
        if len(payload) > max_response_bytes:
            raise CallbackTransportError("backend response exceeds the byte limit")
        return HttpResponse(status=status, body=payload)


class BackendHttpAdapter:
    def __init__(
        self,
        *,
        base_url: str,
        tokens: SecretTokenProvider,
        transport: HttpTransport,
        timeout_seconds: float = 10.0,
        control_max_attempts: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("backend timeout must be positive")
        if (
            not isinstance(control_max_attempts, int)
            or isinstance(control_max_attempts, bool)
            or control_max_attempts <= 0
        ):
            raise ValueError("control_max_attempts must be a positive integer")
        self._base_url = base_url
        self._tokens = tokens
        self._transport = transport
        self._timeout_seconds = timeout_seconds
        self._control_max_attempts = control_max_attempts
        self._sleep = sleep

    def post(self, *, path: str, idempotency_key: str, body: bytes) -> bytes:
        response = self._transport.request(
            method="POST",
            url=f"{self._base_url}{path}",
            headers={
                "Authorization": f"Bearer {self._tokens.token()}",
                "Content-Type": "application/json",
                "Idempotency-Key": idempotency_key,
            },
            body=body,
            timeout_seconds=self._timeout_seconds,
            max_response_bytes=MAX_BACKEND_RESPONSE_BYTES,
        )
        if not 200 <= response.status < 300:
            raise CallbackHttpError(response.status)
        return response.body

    def get(self, *, job_id: str) -> bytes:
        path = f"/api/v1/internal/training-jobs/{job_id}"
        for attempt in range(1, self._control_max_attempts + 1):
            try:
                response = self._transport.request(
                    method="GET",
                    url=f"{self._base_url}{path}",
                    headers={
                        "Authorization": f"Bearer {self._tokens.token()}",
                        "Accept": "application/json",
                    },
                    body=None,
                    timeout_seconds=self._timeout_seconds,
                    max_response_bytes=MAX_BACKEND_RESPONSE_BYTES,
                )
            except CallbackTransportError:
                if attempt == self._control_max_attempts:
                    raise AwsAdapterError("Backend control transport failed") from None
            else:
                if 200 <= response.status < 300:
                    return response.body
                retryable = response.status in {408, 425, 429} or response.status >= 500
                if not retryable or attempt == self._control_max_attempts:
                    raise AwsAdapterError("Backend control request failed")
            self._sleep(min(2 ** (attempt - 1), 5))
        raise AssertionError("control retry loop exhausted without returning")
