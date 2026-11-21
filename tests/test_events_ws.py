import asyncio
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from agentflow.agents.schemas import Report
from agentflow.api.app import create_app
from agentflow.config import Settings
from agentflow.events import Event, EventBus, EventSink, EventType
from agentflow.memory.bus import MemoryBus
from agentflow.orchestration.base import Orchestrator, RunRequest, RunResult
from agentflow.orchestration.runner import RunManager
from agentflow.storage.run_store import RunStore


class StreamingOrchestrator(Orchestrator):
    """Emits one event, waits until someone watches the run, then emits the rest."""

    def __init__(self, manager_ref: list[RunManager], *, crash: bool = False) -> None:
        self.manager_ref = manager_ref
        self.crash = crash

    async def run(self, run_id: str, request: RunRequest, events: EventSink) -> RunResult:
        await events.emit(Event(run_id=run_id, type=EventType.RUN_STARTED))
        bus = self.manager_ref[0].events
        for _ in range(500):
            if bus.subscriber_count(run_id):
                break
            await asyncio.sleep(0.01)
        if self.crash:
            raise RuntimeError("engine exploded")
        await events.emit(Event(run_id=run_id, type=EventType.AGENT_STARTED, agent="researcher"))
        await events.emit(
            Event(run_id=run_id, type=EventType.LLM_CALL, agent="researcher", tokens=42)
        )
        await events.emit(Event(run_id=run_id, type=EventType.RUN_FINISHED))
        return RunResult(run_id=run_id, status="succeeded", report=Report(title="T"))


@pytest.fixture
def make_api(memory_bus: MemoryBus) -> Iterator:
    clients: list[TestClient] = []

    def factory(*, crash: bool = False) -> TestClient:
        ref: list[RunManager] = []
        manager = RunManager(
            RunStore("sqlite://"), lambda r: StreamingOrchestrator(ref, crash=crash)
        )
        ref.append(manager)
        app = create_app(Settings(_env_file=None), memory_bus=memory_bus, run_manager=manager)  # type: ignore[call-arg]
        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.__exit__(None, None, None)


def read_until_finished(ws) -> list[dict]:  # type: ignore[no-untyped-def]
    received = []
    while True:
        data = ws.receive_json()
        received.append(data)
        if data["type"] == "run_finished":
            return received


def test_websocket_streams_a_run_live_without_gaps_or_duplicates(make_api) -> None:  # type: ignore[no-untyped-def]
    client = make_api()
    run_id = client.post("/runs", json={"question": "Which battery?"}).json()["run_id"]

    with client.websocket_connect(f"/ws/runs/{run_id}") as ws:
        received = read_until_finished(ws)

    assert [e["type"] for e in received] == [
        "run_started",
        "agent_started",
        "llm_call",
        "run_finished",
    ]
    seqs = [e["seq"] for e in received]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    assert received[2]["tokens"] == 42
    assert received[1]["agent"] == "researcher"


def test_a_finished_run_is_replayed_then_closed(make_api) -> None:  # type: ignore[no-untyped-def]
    client = make_api()
    run_id = client.post("/runs", json={"question": "Which battery?"}).json()["run_id"]
    with client.websocket_connect(f"/ws/runs/{run_id}") as ws:
        live = read_until_finished(ws)

    with client.websocket_connect(f"/ws/runs/{run_id}") as ws:
        replayed = read_until_finished(ws)
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()

    assert replayed == live


def test_unknown_runs_are_refused(make_api) -> None:  # type: ignore[no-untyped-def]
    client = make_api()

    with (
        client.websocket_connect("/ws/runs/missing") as ws,
        pytest.raises(WebSocketDisconnect) as closed,
    ):
        ws.receive_json()

    assert closed.value.code == 4404


def test_events_are_also_available_over_rest(make_api) -> None:  # type: ignore[no-untyped-def]
    client = make_api()
    run_id = client.post("/runs", json={"question": "Which battery?"}).json()["run_id"]
    with client.websocket_connect(f"/ws/runs/{run_id}") as ws:
        read_until_finished(ws)

    events = client.get(f"/runs/{run_id}/events").json()

    assert events[0]["type"] == "run_started"
    assert all(isinstance(e["seq"], int) for e in events)
    assert client.get("/runs/missing/events").status_code == 404


def test_a_crashed_run_still_tells_watchers_it_is_over(make_api) -> None:  # type: ignore[no-untyped-def]
    client = make_api(crash=True)
    run_id = client.post("/runs", json={"question": "Which battery?"}).json()["run_id"]

    with client.websocket_connect(f"/ws/runs/{run_id}") as ws:
        received = read_until_finished(ws)

    assert [e["type"] for e in received] == ["run_started", "error", "run_finished"]
    assert "engine exploded" in received[1]["payload"]["message"]
    assert received[2]["payload"] == {"status": "failed"}


async def test_event_bus_persists_then_fans_out_per_run() -> None:
    stored: list[Event] = []

    async def persist(event: Event) -> int:
        stored.append(event)
        return len(stored)

    bus = EventBus(persist)
    async with bus.subscribe("run-a") as a, bus.subscribe("run-b") as b:
        await bus.emit(Event(run_id="run-a", type=EventType.RUN_STARTED))
        assert bus.subscriber_count("run-a") == 1
        received = a.get_nowait()

    assert received.seq == 1
    assert b.empty()
    assert len(stored) == 1
    assert bus.subscriber_count("run-a") == 0


async def test_a_slow_subscriber_never_blocks_the_run() -> None:
    bus = EventBus(queue_size=1)
    async with bus.subscribe("run-a") as queue:
        await bus.emit(Event(run_id="run-a", type=EventType.RUN_STARTED))
        await bus.emit(Event(run_id="run-a", type=EventType.LLM_CALL))  # dropped, not awaited

        assert queue.qsize() == 1
        assert queue.get_nowait().type == EventType.RUN_STARTED
