"""Run events and the EventBus that streams them (spec §4.5).

The EventBus persists every event (which gives it a per-run sequence number) and then fans it out
to live subscribers, i.e. the WebSocket connections watching that run.
"""

import asyncio
import contextlib
from collections import defaultdict
from collections.abc import AsyncIterator, Awaitable, Callable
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
    seq: int | None = Field(default=None, description="Order within the run, set when stored")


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


Persist = Callable[[Event], Awaitable[int | None]]


class EventBus:
    """asyncio pub/sub: persist each event, then hand it to every subscriber of its run."""

    def __init__(self, persist: Persist | None = None, *, queue_size: int = 1000) -> None:
        self._persist = persist
        self._queue_size = queue_size
        self._subscribers: dict[str, set[asyncio.Queue[Event]]] = defaultdict(set)

    async def emit(self, event: Event) -> None:
        if self._persist is not None:
            event = event.model_copy(update={"seq": await self._persist(event)})
        for queue in list(self._subscribers.get(event.run_id, ())):
            # A subscriber that can't keep up misses live events; it can re-read them from the
            # store, so a slow browser tab never slows a run down.
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(event)

    @contextlib.asynccontextmanager
    async def subscribe(self, run_id: str) -> AsyncIterator[asyncio.Queue[Event]]:
        queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=self._queue_size)
        self._subscribers[run_id].add(queue)
        try:
            yield queue
        finally:
            self._subscribers[run_id].discard(queue)
            if not self._subscribers[run_id]:
                del self._subscribers[run_id]

    def subscriber_count(self, run_id: str) -> int:
        return len(self._subscribers.get(run_id, ()))
