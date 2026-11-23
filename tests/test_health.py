import httpx
from fastapi.testclient import TestClient

from agentflow.api.app import create_app
from agentflow.api.health import (
    ComponentHealth,
    HealthCheck,
    check_gemini,
    check_ollama,
    get_health_checks,
)
from agentflow.config import Settings


def make_settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


def fixed(status: str, detail: str | None = None) -> HealthCheck:
    async def check(_settings: Settings) -> ComponentHealth:
        return ComponentHealth(status=status, detail=detail)  # type: ignore[arg-type]

    return check


def client_with(checks: dict[str, HealthCheck]) -> TestClient:
    app = create_app(make_settings())
    app.dependency_overrides[get_health_checks] = lambda: checks
    return TestClient(app)


def test_health_ok_when_every_component_is_healthy() -> None:
    response = client_with({"ollama": fixed("ok"), "gemini": fixed("configured")}).get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"]
    assert body["components"]["gemini"]["status"] == "configured"


def test_not_configured_component_does_not_degrade_health() -> None:
    response = client_with({"chroma": fixed("not_configured")}).get("/health")

    assert response.json()["status"] == "ok"


def test_health_is_degraded_but_still_200_when_a_component_is_unreachable() -> None:
    checks = {"ollama": fixed("unreachable", "connection refused"), "gemini": fixed("configured")}
    response = client_with(checks).get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["components"]["ollama"] == {"status": "unreachable", "detail": "connection refused"}


def test_a_check_that_raises_is_reported_as_error_not_500() -> None:
    async def broken(_settings: Settings) -> ComponentHealth:
        raise RuntimeError("kaput")

    response = client_with({"chroma": broken}).get("/health")

    assert response.status_code == 200
    component = response.json()["components"]["chroma"]
    assert component["status"] == "error"
    assert "kaput" in component["detail"]


def test_default_checks_cover_every_dependency() -> None:
    assert set(get_health_checks()) == {"ollama", "gemini", "chroma"}


def ollama_client(transport: httpx.MockTransport) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=transport)


async def test_check_ollama_reports_pulled_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": "mistral:7b-instruct"}]})

    async with ollama_client(httpx.MockTransport(handler)) as client:
        result = await check_ollama(make_settings(), client)

    assert result.status == "ok"
    assert result.detail == "model mistral:7b-instruct available"


async def test_check_ollama_notes_model_not_pulled() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": []})

    async with ollama_client(httpx.MockTransport(handler)) as client:
        result = await check_ollama(make_settings(), client)

    assert result.status == "ok"
    assert result.detail is not None and "not pulled" in result.detail


async def test_check_ollama_unreachable_on_connection_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with ollama_client(httpx.MockTransport(handler)) as client:
        result = await check_ollama(make_settings(), client)

    assert result.status == "unreachable"
    assert result.detail is not None and "ConnectError" in result.detail


async def test_check_ollama_unreachable_on_http_error_status() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    async with ollama_client(httpx.MockTransport(handler)) as client:
        result = await check_ollama(make_settings(), client)

    assert result.status == "unreachable"


async def test_check_gemini_depends_on_api_key() -> None:
    assert (await check_gemini(make_settings(gemini_api_key=None))).status == "not_configured"
    assert (await check_gemini(make_settings(gemini_api_key=""))).status == "not_configured"
    assert (await check_gemini(make_settings(gemini_api_key="test-key"))).status == "configured"
