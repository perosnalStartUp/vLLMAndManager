from __future__ import annotations

from dataclasses import replace

from conftest import FakeArtifactSource, FakeVllm, PublishedFixture
from fastapi.testclient import TestClient

from adapter_manager.app import create_app
from adapter_manager.config import Settings
from adapter_manager.secrets import StaticSecretResolver


def test_api_load_chat_unload_health_and_metrics(
    settings: Settings,
    model_manifest_bytes: bytes,
    published_fixture: PublishedFixture,
) -> None:
    source = FakeArtifactSource(
        {
            settings.model_manifest_s3_uri: model_manifest_bytes,
            **published_fixture.objects,
        }
    )
    vllm = FakeVllm()
    app = create_app(settings, source=source, vllm=vllm)

    with TestClient(app) as client:
        assert client.get("/health/live").json() == {"status": "live"}
        assert client.get("/health/ready").status_code == 200

        loaded = client.post(
            "/v1/load_lora_adapter",
            json=published_fixture.request.model_dump(),
        )
        assert loaded.status_code == 200
        assert loaded.json()["cacheStatus"] == "downloaded"

        chat = client.post(
            "/v1/chat/completions",
            json={
                "model": published_fixture.request.lora_name,
                "messages": [{"role": "user", "content": "fixture"}],
            },
        )
        assert chat.status_code == 200
        assert chat.json()["model"] == published_fixture.request.lora_name

        unloaded = client.post(
            "/v1/unload_lora_adapter",
            json={"lora_name": published_fixture.request.lora_name},
        )
        assert unloaded.status_code == 200
        assert unloaded.json()["status"] == "unloaded"

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "adapter_manager_requests_total" in metrics.text


def test_runtime_route_set_matches_the_frozen_w0_contract(
    settings: Settings,
    model_manifest_bytes: bytes,
) -> None:
    source = FakeArtifactSource({settings.model_manifest_s3_uri: model_manifest_bytes})
    app = create_app(settings, source=source, vllm=FakeVllm())
    actual = {
        (method, route.path) for route in app.routes for method in getattr(route, "methods", set())
    }

    assert actual == {
        ("POST", "/v1/load_lora_adapter"),
        ("POST", "/v1/unload_lora_adapter"),
        ("POST", "/v1/chat/completions"),
        ("GET", "/health/live"),
        ("GET", "/health/ready"),
        ("GET", "/metrics"),
    }


def test_invalid_request_uses_frozen_error_shape(
    settings: Settings,
    model_manifest_bytes: bytes,
) -> None:
    source = FakeArtifactSource({settings.model_manifest_s3_uri: model_manifest_bytes})
    app = create_app(settings, source=source, vllm=FakeVllm())

    with TestClient(app) as client:
        response = client.post("/v1/load_lora_adapter", json={"lora_name": "display-name"})

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_REQUEST"
    assert response.json()["error"]["retryable"] is False
    assert response.json()["error"]["requestId"]


def test_chat_output_limit_returns_invalid_request_without_calling_vllm(
    settings: Settings,
    model_manifest_bytes: bytes,
    published_fixture: PublishedFixture,
) -> None:
    source = FakeArtifactSource(
        {
            settings.model_manifest_s3_uri: model_manifest_bytes,
            **published_fixture.objects,
        }
    )
    vllm = FakeVllm()
    app = create_app(settings, source=source, vllm=vllm)

    with TestClient(app) as client:
        loaded = client.post(
            "/v1/load_lora_adapter",
            json=published_fixture.request.model_dump(),
        )
        assert loaded.status_code == 200
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": published_fixture.request.lora_name,
                "messages": [{"role": "user", "content": "fixture"}],
                "max_tokens": settings.max_output_tokens + 1,
            },
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_REQUEST"
    assert vllm.chat_calls == []


def test_https_bearer_mode_fails_closed_and_accepts_only_the_resolved_secret(
    settings: Settings,
    model_manifest_bytes: bytes,
) -> None:
    secure = replace(
        settings,
        auth_mode="https-bearer",
        working_api_key_secret_id=(
            "arn:aws:secretsmanager:us-east-1:000000000000:secret:working-api"
        ),
    )
    source = FakeArtifactSource({secure.model_manifest_s3_uri: model_manifest_bytes})
    app = create_app(
        secure,
        source=source,
        vllm=FakeVllm(),
        secret_resolver=StaticSecretResolver("fixture-secret"),
    )

    with TestClient(app, base_url="https://testserver") as client:
        missing = client.post(
            "/v1/unload_lora_adapter",
            json={"lora_name": ("lora-00000000-0000-4000-8000-000000000003-aaaaaaaaaaaa")},
        )
        invalid = client.post(
            "/v1/unload_lora_adapter",
            headers={"authorization": "Bearer wrong"},
            json={"lora_name": ("lora-00000000-0000-4000-8000-000000000003-aaaaaaaaaaaa")},
        )
        valid = client.post(
            "/v1/unload_lora_adapter",
            headers={"authorization": "Bearer fixture-secret"},
            json={"lora_name": ("lora-00000000-0000-4000-8000-000000000003-aaaaaaaaaaaa")},
        )

    assert missing.status_code == 401
    assert invalid.status_code == 401
    assert invalid.json()["error"]["code"] == "AUTHENTICATION_REQUIRED"
    assert valid.status_code == 200
    assert valid.json()["status"] == "notLoaded"
