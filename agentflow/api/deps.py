"""FastAPI dependency providers. Tests inject their own objects through app state."""

from fastapi import HTTPException, Request, status

from agentflow.memory.bus import MemoryBus
from agentflow.orchestration.runner import RunManager


def get_memory_bus(request: Request) -> MemoryBus:
    bus: MemoryBus | None = getattr(request.app.state, "memory_bus", None)
    if bus is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Memory bus is not initialised")
    return bus


def get_run_manager(request: Request) -> RunManager:
    manager: RunManager | None = getattr(request.app.state, "run_manager", None)
    if manager is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Run manager is not initialised")
    return manager
