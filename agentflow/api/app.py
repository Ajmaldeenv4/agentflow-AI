"""FastAPI application factory. Run with `uvicorn agentflow.api.app:app`."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agentflow import __version__
from agentflow.api.health import router as health_router
from agentflow.api.routes.documents import router as documents_router
from agentflow.config import Settings, get_settings
from agentflow.llm.ollama import OllamaClient
from agentflow.memory.bus import MemoryBus, persistent_client


def create_app(settings: Settings | None = None, *, memory_bus: MemoryBus | None = None) -> FastAPI:
    """Build the app. Pass `memory_bus` to inject one (tests); otherwise it's created at startup."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned_embedder: OllamaClient | None = None
        if app.state.memory_bus is None:
            owned_embedder = OllamaClient(
                settings.ollama_base_url, settings.ollama_model, settings.embed_model
            )
            app.state.memory_bus = MemoryBus(
                persistent_client(settings.chroma_path), owned_embedder
            )
        try:
            yield
        finally:
            if owned_embedder is not None:
                await owned_embedder.aclose()

    app = FastAPI(title="AgentFlow AI", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.memory_bus = memory_bus
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health_router)
    app.include_router(documents_router)
    return app


app = create_app()
