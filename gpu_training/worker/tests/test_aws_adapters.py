from __future__ import annotations

import json
from io import BytesIO
from typing import Any

import pytest
from conftest import JOB_ID

from training_worker.aws_adapters import (
    AwsAdapterError,
    AwsInstanceProtectionAdapter,
    AwsObjectStoreAdapter,
    AwsQueueAdapter,
    AwsSecretsTokenProvider,
    BackendHttpAdapter,
    HttpResponse,
)
from training_worker.callbacks import CallbackHttpError


class FakeAwsError(RuntimeError):
    def __init__(self, code: str) -> None:
        self.response = {"Error": {"Code": code}}
        super().__init__("synthetic AWS error")


class FakeSqs:
    def __init__(self) -> None:
        self.response: dict[str, Any] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def receive_message(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("receive", kwargs))
        return self.response

    def change_message_visibility(self, **kwargs: Any) -> None:
        self.calls.append(("visibility", kwargs))

    def delete_message(self, **kwargs: Any) -> None:
        self.calls.append(("delete", kwargs))


def test_sqs_adapter_receives_exactly_one_and_uses_explicit_visibility() -> None:
    client = FakeSqs()
    client.response = {
        "Messages": [
            {
                "MessageId": "message-1",
                "ReceiptHandle": "receipt-1",
                "Body": '{"schemaVersion":"training-job-v1"}',
            }
        ]
    }
    adapter = AwsQueueAdapter(
        client=client,
        queue_url="https://sqs.us-east-1.amazonaws.com/123456789012/queue",
        initial_visibility_seconds=120,
    )

    message = adapter.receive_one(wait_seconds=20)
    assert message is not None
    assert message.body == b'{"schemaVersion":"training-job-v1"}'
    assert client.calls[0][1]["MaxNumberOfMessages"] == 1
    assert client.calls[0][1]["WaitTimeSeconds"] == 20
    assert client.calls[0][1]["VisibilityTimeout"] == 120

    adapter.change_visibility("receipt-1", timeout_seconds=300)
    adapter.delete("receipt-1")
    assert [name for name, _ in client.calls] == ["receive", "visibility", "delete"]


class FakeS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.put_calls: list[dict[str, Any]] = []

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        payload = self.objects[(Bucket, Key)]
        return {"ContentLength": len(payload), "Body": BytesIO(payload)}

    def put_object(self, **kwargs: Any) -> dict[str, str]:
        self.put_calls.append(kwargs)
        identity = (kwargs["Bucket"], kwargs["Key"])
        if identity in self.objects:
            raise FakeAwsError("PreconditionFailed")
        self.objects[identity] = kwargs["Body"]
        return {"ETag": '"synthetic"'}

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, str]:
        if (Bucket, Key) not in self.objects:
            raise FakeAwsError("404")
        return {"ETag": '"synthetic"'}


def _s3_adapter(client: FakeS3) -> AwsObjectStoreAdapter:
    return AwsObjectStoreAdapter(
        client=client,
        bucket="personal-lora-dev",
        kms_key_arn=("arn:aws:kms:us-east-1:123456789012:key/00000000-0000-4000-8000-000000000007"),
    )


def test_s3_adapter_is_scope_bound_create_only_bounded_and_explicitly_kms() -> None:
    client = FakeS3()
    adapter = _s3_adapter(client)
    uri = "s3://personal-lora-dev/checkpoints/job/checkpoint.bin"

    adapter.write_new_bytes(uri, b"checkpoint")

    assert adapter.exists(uri) is True
    assert adapter.read_bytes(uri, max_bytes=100) == b"checkpoint"
    put = client.put_calls[0]
    assert put["IfNoneMatch"] == "*"
    assert put["ServerSideEncryption"] == "aws:kms"
    assert put["SSEKMSKeyId"].startswith("arn:aws:kms:")
    with pytest.raises(AwsAdapterError, match="already exists"):
        adapter.write_new_bytes(uri, b"changed")
    with pytest.raises(AwsAdapterError, match="read limit"):
        adapter.read_bytes(uri, max_bytes=1)
    with pytest.raises(AwsAdapterError, match="outside"):
        adapter.exists("s3://other-bucket/checkpoints/job/checkpoint.bin")
    with pytest.raises(AwsAdapterError, match="outside"):
        adapter.exists("s3://personal-lora-dev/unauthorized/object")


def test_instance_protection_targets_only_configured_instance_and_asg() -> None:
    class FakeAsg:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def set_instance_protection(self, **kwargs: Any) -> None:
            self.calls.append(kwargs)

    client = FakeAsg()
    adapter = AwsInstanceProtectionAdapter(
        client=client,
        asg_name="personal-lora-dev-gpu-training",
        instance_id="i-00000000000000001",
    )

    adapter.set_protected(True)
    adapter.set_protected(False)

    assert client.calls == [
        {
            "InstanceIds": ["i-00000000000000001"],
            "AutoScalingGroupName": "personal-lora-dev-gpu-training",
            "ProtectedFromScaleIn": True,
        },
        {
            "InstanceIds": ["i-00000000000000001"],
            "AutoScalingGroupName": "personal-lora-dev-gpu-training",
            "ProtectedFromScaleIn": False,
        },
    ]


def test_secret_provider_caches_only_valid_json_field_without_logging_token() -> None:
    private_token = "private-callback-token"  # noqa: S105

    class FakeSecrets:
        def __init__(self) -> None:
            self.calls = 0

        def get_secret_value(self, *, SecretId: str) -> dict[str, str]:
            assert SecretId.startswith("arn:aws:secretsmanager:")
            self.calls += 1
            return {"SecretString": json.dumps({"token": private_token})}

    client = FakeSecrets()
    secret_identifier = (
        "arn:aws:secretsmanager:us-east-1:123456789012:"  # noqa: S105
        "secret:personal-lora/dev/callback"
    )
    provider = AwsSecretsTokenProvider(
        client=client,
        secret_arn=secret_identifier,
        json_field="token",
    )

    assert provider.token() == private_token
    assert provider.token() == private_token
    assert client.calls == 1
    assert private_token not in repr(provider)


class StaticToken:
    def token(self) -> str:
        return "private-callback-token"


class FakeTransport:
    def __init__(self, responses: list[HttpResponse]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def request(self, **kwargs: Any) -> HttpResponse:
        self.calls.append(kwargs)
        return self.responses.pop(0)


def test_backend_adapter_injects_auth_at_runtime_and_bounds_paths() -> None:
    callback_body = b'{"status":"running"}'
    transport = FakeTransport(
        [
            HttpResponse(status=200, body=b'{"disposition":"accepted"}'),
            HttpResponse(status=200, body=b'{"action":"continue"}'),
        ]
    )
    adapter = BackendHttpAdapter(
        base_url="https://backend.internal.example",
        tokens=StaticToken(),
        transport=transport,
    )

    assert (
        adapter.post(
            path=f"/api/v1/internal/training-jobs/{JOB_ID}/status",
            idempotency_key="00000000-0000-4000-8000-000000000008",
            body=callback_body,
        )
        == b'{"disposition":"accepted"}'
    )
    assert adapter.get(job_id=JOB_ID) == b'{"action":"continue"}'

    post = transport.calls[0]
    assert post["url"] == (
        f"https://backend.internal.example/api/v1/internal/training-jobs/{JOB_ID}/status"
    )
    assert post["headers"]["Authorization"] == "Bearer private-callback-token"
    assert post["body"] == callback_body
    get = transport.calls[1]
    assert get["url"].endswith(f"/api/v1/internal/training-jobs/{JOB_ID}")
    assert get["body"] is None


def test_backend_non_success_status_is_content_free() -> None:
    adapter = BackendHttpAdapter(
        base_url="https://backend.internal.example",
        tokens=StaticToken(),
        transport=FakeTransport([HttpResponse(status=403, body=b"private response")]),
    )

    with pytest.raises(CallbackHttpError) as error:
        adapter.post(
            path=f"/api/v1/internal/training-jobs/{JOB_ID}/status",
            idempotency_key="00000000-0000-4000-8000-000000000008",
            body=b"private callback",
        )

    assert "private" not in str(error.value)


def test_backend_control_retries_transient_status_before_returning_exact_bytes() -> None:
    delays: list[float] = []
    adapter = BackendHttpAdapter(
        base_url="https://backend.internal.example",
        tokens=StaticToken(),
        transport=FakeTransport(
            [
                HttpResponse(status=503, body=b"transient"),
                HttpResponse(status=200, body=b'{"action":"continue"}'),
            ]
        ),
        control_max_attempts=2,
        sleep=delays.append,
    )

    assert adapter.get(job_id=JOB_ID) == b'{"action":"continue"}'
    assert delays == [1]


def test_backend_control_does_not_retry_non_retryable_status() -> None:
    delays: list[float] = []
    adapter = BackendHttpAdapter(
        base_url="https://backend.internal.example",
        tokens=StaticToken(),
        transport=FakeTransport([HttpResponse(status=403, body=b"private response")]),
        control_max_attempts=3,
        sleep=delays.append,
    )

    with pytest.raises(AwsAdapterError):
        adapter.get(job_id=JOB_ID)

    assert delays == []
