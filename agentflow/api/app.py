"""FastAPI application factory. Run with `uvicorn agentflow.api.app:app`."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agentflow import __version__
from agentflow.agents.loader import AgentSpec, load_agent_specs
from agentflow.api.guard import RequestGuard
from agentflow.api.health import router as health_router
from agentflow.api.routes.documents import MAX_CONCURRENT_UPLOADS, MAX_UPLOAD_BYTES
from agentflow.api.routes.documents import router as documents_router
from agentflow.api.routes.memory import router as memory_router
from agentflow.api.routes.runs import router as runs_router
from agentflow.api.routes.ws import router as ws_router
from agentflow.config import Settings, get_settings
from agentflow.llm.base import LLMClient
from agentflow.llm.gemini import GeminiClient
from agentflow.llm.ollama import OllamaClient
from agentflow.memory.artifacts import CacheSettings
from agentflow.memory.bus import MemoryBus, persistent_client
from agentflow.orchestration.autogen_engine import AutoGenOrchestrator
from agentflow.orchestration.base import Orchestrator, RunRequest
from agentflow.orchestration.crewai_engine import CrewAIOrchestrator
from agentflow.orchestration.runner import RunManager
from agentflow.storage.run_store import RunStore
from agentflow.tools.web_search import web_search


def select_judge(settings: Settings, fallback: LLMClient) -> tuple[LLMClient, str]:
    """Gemini judges claims when a key is set; otherwise the local model does (spec §4.4)."""
    key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else ""
    if key:
        return GeminiClient(key, settings.gemini_model), f"gemini:{settings.gemini_model}"
    return fallback, f"ollama:{fallback.model} (fallback: GEMINI_API_KEY not set)"


def build_orchestrator(
    request: RunRequest,
    settings: Settings,
    *,
    llm: LLMClient,
    bus: MemoryBus,
    specs: dict[str, AgentSpec],
    judge: tuple[LLMClient, str],
) -> Orchestrator:
    """Both engines get the same agents, tools, judge and limits, so they compare fairly."""
    common: dict[str, Any] = {
        "judge_llm": judge[0],
        "judge_name": judge[1],
        "max_corrections": settings.max_corrections,
        "retrieval_k": settings.retrieval_k,
        "web_search": web_search if settings.web_search_enabled else None,
        "context_window": settings.ollama_num_ctx,
        "cache": CacheSettings(
            enabled=settings.artifact_cache_enabled,
            threshold=settings.artifact_sim_threshold,
            ttl_seconds=settings.artifact_ttl_hours * 3600,
        ),
    }
    if request.engine == "autogen":
        return AutoGenOrchestrator(llm, bus, specs, **common)
    return CrewAIOrchestrator(llm, bus, specs, mode=request.mode, **common)


def create_app(
    settings: Settings | None = None,
    *,
    memory_bus: MemoryBus | None = None,
    run_manager: RunManager | None = None,
) -> FastAPI:
    """Build the app. Tests inject `memory_bus` or `run_manager`; otherwise startup builds them."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        ollama: OllamaClient | None = None
        store: RunStore | None = None
        owned_manager: RunManager | None = None

        def get_ollama() -> OllamaClient:
            nonlocal ollama
            if ollama is None:
                ollama = OllamaClient(
                    settings.ollama_base_url,
                    settings.ollama_model,
                    settings.embed_model,
                    timeout=settings.ollama_timeout_s,
                    num_ctx=settings.ollama_num_ctx,
                )
            return ollama

        if app.state.memory_bus is None:
            app.state.memory_bus = MemoryBus(persistent_client(settings.chroma_path), get_ollama())
        if app.state.run_manager is None:
            store = RunStore(settings.database_url)
            specs = load_agent_specs()
            bus: MemoryBus = app.state.memory_bus
            llm = get_ollama()
            judge_llm, judge_name = select_judge(settings, llm)

            def build(request: RunRequest) -> Orchestrator:
                return build_orchestrator(
                    request, settings, llm=llm, bus=bus, specs=specs, judge=(judge_llm, judge_name)
                )

            owned_manager = RunManager(
                store,
                build,
                max_concurrent=settings.max_concurrent_runs,
                max_queued=settings.max_queued_runs,
            )
            app.state.run_manager = owned_manager
        try:
            yield
        finally:
            if owned_manager is not None:
                await owned_manager.shutdown()
            if store is not None:
                store.close()
            if ollama is not None:
                await ollama.aclose()

    app = FastAPI(title="AgentFlow AI", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.memory_bus = memory_bus
    app.state.run_manager = run_manager
    app.state.upload_slots = asyncio.Semaphore(MAX_CONCURRENT_UPLOADS)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(  # added last, so it runs first
        RequestGuard,
        allowed_hosts=settings.allowed_hosts,
        allowed_origins=settings.cors_origins,
        max_body_bytes=MAX_UPLOAD_BYTES + 1024 * 1024,  # room for the multipart wrapper
    )
    app.include_router(health_router)
    app.include_router(documents_router)
    app.include_router(memory_router)
    app.include_router(runs_router)
    app.include_router(ws_router)
    return app


app = create_app()
