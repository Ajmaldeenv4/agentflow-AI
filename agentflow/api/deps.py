"""FastAPI dependency providers. Tests swap these out via app.dependency_overrides or app state."""

from fastapi import HTTPException, Request, status

from agentflow.memory.bus import MemoryBus


def get_memory_bus(request: Request) -> MemoryBus:
    bus: MemoryBus | None = getattr(request.app.state, "memory_bus", None)
    if bus is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Memory bus is not initialised")
    return bus
