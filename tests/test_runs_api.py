import asyncio
import time
from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from agentflow.agents.schemas import Claim, Report
from agentflow.api.app import create_app
from agentflow.config import Settings
from agentflow.events import Event, EventSink, EventType
from agentflow.memory.bus import MemoryBus
from agentflow.memory.models import Evidence
from agentflow.orchestration.base import Orchestrator, RunRequest, RunResult
from agentflow.orchestration.runner import RunManager, UnsupportedRunError
from agentflow.storage.run_store import RunStore


class StubOrchestrator(Orchestrator):
    def __init__(self, *, error: Exception | None = None, gate: asyncio.Event | None = None):
        self.error = error
        self.gate = gate
        self.running = 0
        self.max_running = 0

    async def run(self, run_id: str, request: RunRequest, events: EventSink) -> RunResult:
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        try:
            await events.emit(Event(run_id=run_id, type=EventType.RUN_STARTED))
            if self.gate is not None:
                await self.gate.wait()
            if self.error is not None:
                raise self.error
            return RunResult(
                run_id=run_id,
                status="succeeded",
                report=Report(title="LFP", claims=[Claim(text="Cheap.", evidence_ids=["E1"])]),
                report_markdown="# LFP\n",
                evidence=[
                    Evidence(
                        id="E1",
                        run_id=run_id,
                        claim="Cheap.",
                        source="cells.pdf p.1",
                        snippet="LFP is cheap",
                        agent="researcher",
                        created_at=datetime(2026, 1, 1, tzinfo=UTC),
                    )
                ],
                metrics={"llm_calls": 5},
            )
        finally:
            self.running -= 1


_open_clients: list[TestClient] = []


@pytest.fixture(autouse=True)
def _close_clients() -> Iterator[None]:
    yield
    while _open_clients:
        _open_clients.pop().__exit__(None, None, None)


def make_client(memory_bus: MemoryBus, orchestrator: Orchestrator) -> tuple[TestClient, RunStore]:
    store = RunStore("sqlite://")
    manager = RunManager(store, lambda request: orchestrator)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    client = TestClient(create_app(settings, memory_bus=memory_bus, run_manager=manager))
    # Entering the client keeps one event loop alive, so background runs aren't cancelled.
    client.__enter__()
    _open_clients.append(client)
    return client, store


def wait_for_status(client: TestClient, run_id: str, *, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/runs/{run_id}").json()
        if body["status"] in ("succeeded", "failed"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"run {run_id} did not finish")


def test_post_run_then_fetch_its_report(memory_bus: MemoryBus) -> None:
    client, store = make_client(memory_bus, StubOrchestrator())

    response = client.post("/runs", json={"question": "Which battery for a scooter?"})

    assert response.status_code == 202
    run_id = response.json()["run_id"]
    body = wait_for_status(client, run_id)
    assert body["status"] == "succeeded"
    assert body["question"] == "Which battery for a scooter?"
    assert (body["engine"], body["mode"]) == ("crewai", "sequential")
    assert body["report"]["claims"][0]["evidence_ids"] == ["E1"]
    assert body["report_markdown"] == "# LFP\n"
    assert body["evidence"][0]["snippet"] == "LFP is cheap"
    assert body["metrics"] == {"llm_calls": 5}
    events = asyncio.run(store.events(run_id))
    assert [e.type for e in events] == [EventType.RUN_STARTED]


def test_list_runs_returns_newest_first(memory_bus: MemoryBus) -> None:
    client, _ = make_client(memory_bus, StubOrchestrator())
    first = client.post("/runs", json={"question": "First question?"}).json()["run_id"]
    second = client.post("/runs", json={"question": "Second question?"}).json()["run_id"]
    wait_for_status(client, first)
    wait_for_status(client, second)

    runs = client.get("/runs", params={"limit": 10}).json()

    assert [run["id"] for run in runs] == [second, first]


def test_unknown_run_is_404(memory_bus: MemoryBus) -> None:
    client, _ = make_client(memory_bus, StubOrchestrator())

    assert client.get("/runs/missing").status_code == 404


@pytest.mark.parametrize(
    "payload",
    [
        {"question": "Which battery?"},
        {"question": "Which battery?", "mode": "hierarchical"},
        {"question": "Which battery?", "engine": "autogen"},
    ],
)
def test_all_three_engine_combinations_are_accepted(memory_bus: MemoryBus, payload: dict) -> None:
    client, _ = make_client(memory_bus, StubOrchestrator())

    response = client.post("/runs", json=payload)

    assert response.status_code == 202
    body = wait_for_status(client, response.json()["run_id"])
    assert (body["engine"], body["mode"]) == (
        payload.get("engine", "crewai"),
        payload.get("mode", "sequential"),
    )


def test_autogen_has_no_hierarchical_mode(memory_bus: MemoryBus) -> None:
    client, _ = make_client(memory_bus, StubOrchestrator())

    response = client.post(
        "/runs", json={"question": "Which battery?", "engine": "autogen", "mode": "hierarchical"}
    )

    assert response.status_code == 422
    assert "not available yet" in response.json()["detail"]


@pytest.mark.parametrize(
    "payload",
    [{"question": "  "}, {"question": "Which?", "engine": "langgraph"}, {}],
)
def test_invalid_requests_are_rejected(memory_bus: MemoryBus, payload: dict) -> None:
    client, _ = make_client(memory_bus, StubOrchestrator())

    assert client.post("/runs", json=payload).status_code == 422


def test_crashing_orchestrator_marks_the_run_failed(memory_bus: MemoryBus) -> None:
    client, _ = make_client(memory_bus, StubOrchestrator(error=RuntimeError("boom")))

    run_id = client.post("/runs", json={"question": "Which battery?"}).json()["run_id"]

    body = wait_for_status(client, run_id)
    assert body["status"] == "failed"
    assert body["error"] == "RuntimeError: boom"


async def test_manager_runs_one_at_a_time_by_default() -> None:
    gate = asyncio.Event()
    orchestrator = StubOrchestrator(gate=gate)
    manager = RunManager(RunStore("sqlite://"), lambda request: orchestrator)

    ids = [await manager.start(RunRequest(question=f"Question {i}?")) for i in range(3)]
    await asyncio.sleep(0.05)
    statuses = [(await manager.store.get(run_id)).status for run_id in ids]  # type: ignore[union-attr]
    gate.set()
    for run_id in ids:
        await manager.wait(run_id)

    assert statuses.count("running") == 1
    assert statuses.count("queued") == 2
    assert orchestrator.max_running == 1


async def test_shutdown_marks_unfinished_runs_failed() -> None:
    manager = RunManager(
        RunStore("sqlite://"), lambda request: StubOrchestrator(gate=asyncio.Event())
    )
    run_id = await manager.start(RunRequest(question="Which battery?"))
    await asyncio.sleep(0.05)

    await manager.shutdown()

    run = await manager.store.get(run_id)
    assert run is not None
    assert run.status == "failed"
    assert run.error is not None and "Cancelled" in run.error


async def test_unsupported_combination_raises_before_creating_a_run() -> None:
    manager = RunManager(RunStore("sqlite://"), lambda request: StubOrchestrator())

    with pytest.raises(UnsupportedRunError):
        await manager.start(
            RunRequest(question="Which battery?", engine="autogen", mode="hierarchical")
        )
    assert await manager.store.list_runs() == []
