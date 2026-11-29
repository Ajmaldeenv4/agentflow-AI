"""Starts runs in the background, limits how many run at once, and records the outcome."""

import asyncio
import logging
import uuid
from collections.abc import Callable

from agentflow.events import Event, EventBus, EventType
from agentflow.orchestration.base import Orchestrator, RunRequest
from agentflow.orchestration.common import public_error
from agentflow.storage.run_store import RunStore

logger = logging.getLogger(__name__)

OrchestratorFactory = Callable[[RunRequest], Orchestrator]

# AutoGen has one mode: a selector group chat (requested as "sequential", the default).
SUPPORTED_COMBINATIONS = frozenset(
    {("crewai", "sequential"), ("crewai", "hierarchical"), ("autogen", "sequential")}
)


class UnsupportedRunError(ValueError):
    """The requested engine/mode combination isn't available."""


class QueueFullError(RuntimeError):
    """Too many runs are already running or waiting."""


class RunManager:
    def __init__(
        self,
        store: RunStore,
        factory: OrchestratorFactory,
        *,
        max_concurrent: int = 1,
        max_queued: int = 20,
        supported: frozenset[tuple[str, str]] = SUPPORTED_COMBINATIONS,
    ) -> None:
        self._max_active = max_concurrent + max_queued
        self._starting = 0
        self.store = store
        self.events = EventBus(store.add_event)
        self._factory = factory
        self._slots = asyncio.Semaphore(max_concurrent)
        self._supported = supported
        self._tasks: dict[str, asyncio.Task[None]] = {}

    async def start(self, request: RunRequest) -> str:
        if (request.engine, request.mode) not in self._supported:
            available = ", ".join(f"{e}/{m}" for e, m in sorted(self._supported))
            raise UnsupportedRunError(
                f"engine={request.engine} with mode={request.mode} is not available yet. "
                f"Available: {available}"
            )
        if len(self._tasks) + self._starting >= self._max_active:
            raise QueueFullError(
                f"{self._max_active} runs are already running or queued. Try again later."
            )
        run_id = uuid.uuid4().hex
        self._starting += 1  # holds the place while the run is being stored
        try:
            await self.store.create(run_id, request)
            task = asyncio.create_task(self._execute(run_id, request), name=f"run-{run_id}")
            self._tasks[run_id] = task
        finally:
            self._starting -= 1
        task.add_done_callback(lambda _: self._tasks.pop(run_id, None))
        return run_id

    async def wait(self, run_id: str) -> None:
        task = self._tasks.get(run_id)
        if task is not None:
            await task

    async def shutdown(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _execute(self, run_id: str, request: RunRequest) -> None:
        try:
            async with self._slots:
                await self.store.mark_running(run_id)
                orchestrator = self._factory(request)
                result = await orchestrator.run(run_id, request, self.events)
                await self.store.finish(result)
        except asyncio.CancelledError:
            await self._fail(run_id, "Cancelled: the server shut down during the run")
            raise
        except Exception as exc:
            logger.exception("Run %s crashed", run_id)
            await self._fail(run_id, public_error(exc))

    async def _fail(self, run_id: str, error: str) -> None:
        # Watchers (the dashboard) learn the run is over even when the engine crashed. The
        # events go out before the status changes, so a finished status implies they were sent.
        await self.events.emit(
            Event(run_id=run_id, type=EventType.ERROR, payload={"message": error})
        )
        await self.events.emit(
            Event(run_id=run_id, type=EventType.RUN_FINISHED, payload={"status": "failed"})
        )
        await self.store.fail(run_id, error)
