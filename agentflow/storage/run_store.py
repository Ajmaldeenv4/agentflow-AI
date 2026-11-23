"""Persist runs, their events, evidence and reports in SQLite.

SQLAlchemy is synchronous here; every public method runs it in a worker thread.
"""

import asyncio
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, Field
from sqlalchemy import Engine, create_engine, delete, inspect, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from agentflow.agents.schemas import Report
from agentflow.events import Event, EventType
from agentflow.memory.models import Evidence
from agentflow.orchestration.base import RunRequest, RunResult, RunStatus
from agentflow.storage.models import ADDED_RUN_COLUMNS, Base, EventRow, EvidenceRow, RunRow

T = TypeVar("T")


class RunSummary(BaseModel):
    id: str
    question: str
    engine: str
    mode: str
    validation: bool = True
    judge: str | None = None
    status: RunStatus
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    metrics: dict[str, float | int] = Field(default_factory=dict)


class RunDetail(RunSummary):
    report: Report | None = None
    report_markdown: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    agent_outputs: dict[str, str] = Field(default_factory=dict)
    error: str | None = None


def _now() -> datetime:
    return datetime.now(UTC)


def _utc(value: datetime | None) -> datetime | None:
    # SQLite drops tzinfo; everything is written in UTC, so restore it on read.
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


def make_engine(url: str) -> Engine:
    if not url.startswith("sqlite"):
        return create_engine(url)
    database = make_url(url).database
    if database in (None, "", ":memory:"):
        return create_engine(url, connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Path(database).parent.mkdir(parents=True, exist_ok=True)
    return create_engine(url, connect_args={"check_same_thread": False})


class RunStore:
    def __init__(self, url: str) -> None:
        self.engine = make_engine(url)
        Base.metadata.create_all(self.engine)
        _add_missing_columns(self.engine)
        self._session = sessionmaker(self.engine, expire_on_commit=False)
        # One operation at a time: in-memory SQLite shares a single connection across threads,
        # and without this a reader could see a half-written run.
        self._lock = threading.Lock()

    def close(self) -> None:
        self.engine.dispose()

    # Writes

    async def create(self, run_id: str, request: RunRequest) -> None:
        def write(session: Session) -> None:
            session.add(
                RunRow(
                    id=run_id,
                    question=request.question,
                    engine=request.engine,
                    mode=request.mode,
                    validation=request.validation,
                    status="queued",
                    created_at=_now(),
                    metrics={},
                    agent_outputs={},
                )
            )

        await self._write(write)

    async def mark_running(self, run_id: str) -> None:
        await self._update(run_id, status="running", started_at=_now())

    async def finish(self, result: RunResult) -> None:
        def write(session: Session) -> None:
            row = session.get(RunRow, result.run_id)
            if row is None:
                raise KeyError(result.run_id)
            row.status = result.status
            row.finished_at = _now()
            row.metrics = dict(result.metrics)
            row.report = result.report.model_dump(mode="json") if result.report else None
            row.report_markdown = result.report_markdown
            row.agent_outputs = dict(result.agent_outputs)
            row.error = result.error
            row.judge = result.judge
            session.execute(delete(EvidenceRow).where(EvidenceRow.run_id == result.run_id))
            session.add_all(
                EvidenceRow(
                    run_id=item.run_id,
                    id=item.id,
                    claim=item.claim,
                    source=item.source,
                    snippet=item.snippet,
                    agent=item.agent,
                    created_at=item.created_at,
                )
                for item in result.evidence
            )

        await self._write(write)

    async def fail(self, run_id: str, error: str) -> None:
        await self._update(run_id, status="failed", finished_at=_now(), error=error)

    async def add_event(self, event: Event) -> int:
        """Store an event; returns its sequence number (the row id)."""

        def write() -> int:
            with self._session.begin() as session:
                row = EventRow(
                    run_id=event.run_id,
                    ts=event.ts,
                    type=event.type.value,
                    agent=event.agent,
                    payload=event.payload,
                    tokens=event.tokens,
                    latency_ms=event.latency_ms,
                )
                session.add(row)
                session.flush()
                return row.id

        return await self._serialized(write)

    # Reads

    async def get(self, run_id: str) -> RunDetail | None:
        def read() -> RunDetail | None:
            with self._session() as session:
                row = session.get(RunRow, run_id)
                if row is None:
                    return None
                evidence = session.scalars(
                    select(EvidenceRow).where(EvidenceRow.run_id == run_id)
                ).all()
                return RunDetail(
                    **_summary_fields(row),
                    report=Report.model_validate(row.report) if row.report else None,
                    report_markdown=row.report_markdown,
                    evidence=sorted(
                        (
                            Evidence(
                                id=e.id,
                                run_id=e.run_id,
                                claim=e.claim,
                                source=e.source,
                                snippet=e.snippet,
                                agent=e.agent,
                                created_at=_utc(e.created_at) or _now(),
                            )
                            for e in evidence
                        ),
                        key=lambda e: int(e.id[1:]) if e.id[1:].isdigit() else 0,
                    ),
                    agent_outputs=row.agent_outputs or {},
                    error=row.error,
                )

        return await self._serialized(read)

    async def list_runs(self, limit: int = 20) -> list[RunSummary]:
        def read() -> list[RunSummary]:
            with self._session() as session:
                rows = session.scalars(
                    select(RunRow).order_by(RunRow.created_at.desc()).limit(limit)
                ).all()
                return [RunSummary(**_summary_fields(row)) for row in rows]

        return await self._serialized(read)

    async def events(self, run_id: str) -> list[Event]:
        def read() -> list[Event]:
            with self._session() as session:
                rows = session.scalars(
                    select(EventRow).where(EventRow.run_id == run_id).order_by(EventRow.id)
                ).all()
                return [
                    Event(
                        run_id=row.run_id,
                        type=EventType(row.type),
                        ts=_utc(row.ts) or _now(),
                        agent=row.agent,
                        payload=row.payload or {},
                        tokens=row.tokens,
                        latency_ms=row.latency_ms,
                        seq=row.id,
                    )
                    for row in rows
                ]

        return await self._serialized(read)

    # Helpers

    async def _serialized(self, operation: Callable[[], T]) -> T:
        def locked() -> T:
            with self._lock:
                return operation()

        return await asyncio.to_thread(locked)

    async def _write(self, write: Any) -> None:
        def run() -> None:
            with self._session.begin() as session:
                write(session)

        await self._serialized(run)

    async def _update(self, run_id: str, **fields: Any) -> None:
        def write(session: Session) -> None:
            row = session.get(RunRow, run_id)
            if row is None:
                raise KeyError(run_id)
            for name, value in fields.items():
                setattr(row, name, value)

        await self._write(write)


def _summary_fields(row: RunRow) -> dict[str, Any]:
    return {
        "id": row.id,
        "question": row.question,
        "engine": row.engine,
        "mode": row.mode,
        "validation": bool(row.validation),
        "judge": row.judge,
        "status": row.status,
        "created_at": _utc(row.created_at),
        "started_at": _utc(row.started_at),
        "finished_at": _utc(row.finished_at),
        "metrics": row.metrics or {},
    }


class StoreEventSink:
    """Writes every event to the run store."""

    def __init__(self, store: RunStore) -> None:
        self.store = store

    async def emit(self, event: Event) -> None:
        await self.store.add_event(event)


def _add_missing_columns(engine: Engine) -> None:
    """Bring an existing database up to date: create_all() never alters existing tables."""
    existing = {column["name"] for column in inspect(engine).get_columns("runs")}
    with engine.begin() as connection:
        for name, ddl in ADDED_RUN_COLUMNS.items():
            if name not in existing:
                connection.execute(text(f"ALTER TABLE runs ADD COLUMN {name} {ddl}"))
