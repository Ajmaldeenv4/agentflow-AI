"""Run events (spec §4.5). The asyncio EventBus with WebSocket fan-out arrives in Phase 6."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol

from pydantic import BaseModel, Field


class EventType(StrEnum):
    RUN_STARTED = "run_started"
    AGENT_STARTED = "agent_started"
    TOOL_CALLED = "tool_called"
    MEMORY_HIT = "memory_hit"
    LLM_CALL = "llm_call"
    CLAIM_FLAGGED = "claim_flagged"
    CORRECTION = "correction"
    AGENT_FINISHED = "agent_finished"
    RUN_FINISHED = "run_finished"
    ERROR = "error"


class Event(BaseModel):
    run_id: str
    type: EventType
    ts: datetime = Field(default_factory=lambda: datetime.now(UTC))
    agent: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    tokens: int = 0
    latency_ms: float = 0.0


class EventSink(Protocol):
    async def emit(self, event: Event) -> None: ...


class EventLog:
    """Collects events in memory."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    async def emit(self, event: Event) -> None:
        self.events.append(event)

    def types(self) -> list[EventType]:
        return [event.type for event in self.events]
