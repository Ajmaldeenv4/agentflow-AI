"""`DELETE /memory/artifacts`: forget cached LLM work, e.g. before measuring a cold first run."""

from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from agentflow.api.deps import get_memory_bus
from agentflow.memory.bus import MemoryBus

router = APIRouter(prefix="/memory", tags=["memory"])


class Cleared(BaseModel):
    deleted: int


@router.delete("/artifacts")
async def clear_artifacts(bus: Annotated[MemoryBus, Depends(get_memory_bus)]) -> Cleared:
    return Cleared(deleted=await bus.clear_artifacts())
