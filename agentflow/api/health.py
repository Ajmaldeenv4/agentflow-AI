"""`GET /health`: reports the status of every service AgentFlow depends on.

The endpoint always answers 200 while the API process is alive. A dependency that is down
turns the overall status to "degraded" instead of failing the request.
"""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Annotated, Literal

import httpx
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from agentflow import __version__
from agentflow.config import Settings

ComponentStatus = Literal["ok", "configured", "not_configured", "unreachable", "error"]


class ComponentHealth(BaseModel):
    status: ComponentStatus
    detail: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    components: dict[str, ComponentHealth]


HealthCheck = Callable[[Settings], Awaitable[ComponentHealth]]

OLLAMA_TIMEOUT_S = 2.0
_FAILED_STATUSES = frozenset({"unreachable", "error"})


def _describe(exc: Exception) -> str:
    message = str(exc)
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


async def check_ollama(
    settings: Settings, client: httpx.AsyncClient | None = None
) -> ComponentHealth:
    url = f"{settings.ollama_base_url.rstrip('/')}/api/tags"
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=OLLAMA_TIMEOUT_S)
    try:
        response = await http.get(url)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return ComponentHealth(status="unreachable", detail=_describe(exc))
    finally:
        if owns_client:
            await http.aclose()

    pulled = {model.get("name") for model in response.json().get("models", [])}
    state = "available" if settings.ollama_model in pulled else "not pulled"
    return ComponentHealth(status="ok", detail=f"model {settings.ollama_model} {state}")


async def check_gemini(settings: Settings) -> ComponentHealth:
    if settings.gemini_api_key is None or not settings.gemini_api_key.get_secret_value():
        return ComponentHealth(
            status="not_configured", detail="GEMINI_API_KEY not set; Mistral will judge"
        )
    return ComponentHealth(status="configured", detail=f"model {settings.gemini_model}")


async def check_chroma(settings: Settings) -> ComponentHealth:
    return ComponentHealth(status="not_configured", detail="vector store arrives in Phase 1")


def get_health_checks() -> dict[str, HealthCheck]:
    return {"ollama": check_ollama, "gemini": check_gemini, "chroma": check_chroma}


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


async def _run_check(check: HealthCheck, settings: Settings) -> ComponentHealth:
    # A broken check must never take /health itself down.
    try:
        return await check(settings)
    except Exception as exc:
        return ComponentHealth(status="error", detail=_describe(exc))


router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(
    settings: Annotated[Settings, Depends(get_app_settings)],
    checks: Annotated[dict[str, HealthCheck], Depends(get_health_checks)],
) -> HealthResponse:
    names = list(checks)
    results = await asyncio.gather(*(_run_check(checks[name], settings) for name in names))
    degraded = any(result.status in _FAILED_STATUSES for result in results)
    return HealthResponse(
        status="degraded" if degraded else "ok",
        version=__version__,
        components=dict(zip(names, results, strict=True)),
    )
