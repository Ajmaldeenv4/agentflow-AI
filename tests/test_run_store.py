from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentflow.agents.schemas import Claim, Report
from agentflow.events import Event, EventType
from agentflow.memory.models import Evidence
from agentflow.orchestration.base import RunRequest, RunResult
from agentflow.storage.run_store import RunStore, StoreEventSink


@pytest.fixture
def store() -> RunStore:
    return RunStore("sqlite://")


def evidence(evidence_id: str) -> Evidence:
    return Evidence(
        id=evidence_id,
        run_id="run-1",
        claim=f"claim {evidence_id}",
        source="cells.pdf p.1",
        snippet="snippet",
        agent="researcher",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


async def test_run_lifecycle_round_trip(store: RunStore) -> None:
    await store.create("run-1", RunRequest(question="Which battery?"))
    queued = await store.get("run-1")
    assert queued is not None and queued.status == "queued"
    assert queued.created_at.tzinfo is not None

    await store.mark_running("run-1")
    report = Report(title="T", claims=[Claim(text="LFP is cheap.", evidence_ids=["E1"])])
    await store.finish(
        RunResult(
            run_id="run-1",
            status="succeeded",
            report=report,
            report_markdown="# T\n",
            evidence=[evidence("E10"), evidence("E2")],
            agent_outputs={"reporter": "{}"},
            metrics={"llm_calls": 4, "seconds": 1.5},
        )
    )

    run = await store.get("run-1")
    assert run is not None
    assert run.status == "succeeded"
    assert run.report == report
    assert run.report_markdown == "# T\n"
    assert [e.id for e in run.evidence] == ["E2", "E10"]
    assert run.evidence[0].created_at == datetime(2026, 1, 1, tzinfo=UTC)
    assert run.metrics == {"llm_calls": 4, "seconds": 1.5}
    assert run.agent_outputs == {"reporter": "{}"}
    assert run.started_at is not None and run.finished_at is not None


async def test_failed_run_keeps_the_error(store: RunStore) -> None:
    await store.create("run-2", RunRequest(question="Which battery?"))

    await store.fail("run-2", "LLMError: Ollama down")

    run = await store.get("run-2")
    assert run is not None
    assert (run.status, run.error) == ("failed", "LLMError: Ollama down")


async def test_missing_run_returns_none(store: RunStore) -> None:
    assert await store.get("nope") is None


async def test_list_runs_is_newest_first_and_limited(store: RunStore) -> None:
    for i in range(3):
        await store.create(f"run-{i}", RunRequest(question=f"Question {i}?"))

    runs = await store.list_runs(limit=2)

    assert [run.id for run in runs] == ["run-2", "run-1"]


async def test_events_round_trip_in_order(store: RunStore) -> None:
    await store.create("run-1", RunRequest(question="Which battery?"))
    sink = StoreEventSink(store)
    await sink.emit(Event(run_id="run-1", type=EventType.RUN_STARTED, payload={"q": 1}))
    await sink.emit(
        Event(run_id="run-1", type=EventType.LLM_CALL, agent="analyzer", tokens=9, latency_ms=12.5)
    )

    events = await store.events("run-1")

    assert [e.type for e in events] == [EventType.RUN_STARTED, EventType.LLM_CALL]
    assert events[0].payload == {"q": 1}
    assert (events[1].agent, events[1].tokens, events[1].latency_ms) == ("analyzer", 9, 12.5)
    assert events[0].ts.tzinfo is not None


async def test_file_database_creates_its_directory(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "runs.db"
    store = RunStore(f"sqlite:///{path.as_posix()}")
    await store.create("run-1", RunRequest(question="Which battery?"))
    store.close()

    assert path.exists()
    assert await RunStore(f"sqlite:///{path.as_posix()}").get("run-1") is not None
