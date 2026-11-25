"""`POST /runs`, `GET /runs`, `GET /runs/{id}` (spec §4.5)."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel

from agentflow.api.deps import get_run_manager
from agentflow.events import Event
from agentflow.orchestration.base import RunRequest
from agentflow.orchestration.runner import QueueFullError, RunManager, UnsupportedRunError
from agentflow.storage.run_store import RunDetail, RunSummary

router = APIRouter(prefix="/runs", tags=["runs"])


class RunCreated(BaseModel):
    run_id: str
    status: Literal["queued"] = "queued"


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def create_run(
    request: RunRequest, manager: Annotated[RunManager, Depends(get_run_manager)]
) -> RunCreated:
    try:
        run_id = await manager.start(request)
    except UnsupportedRunError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    except QueueFullError as exc:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, str(exc)) from exc
    return RunCreated(run_id=run_id)


@router.get("")
async def list_runs(
    manager: Annotated[RunManager, Depends(get_run_manager)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> list[RunSummary]:
    return await manager.store.list_runs(limit)


@router.get("/{run_id}/events")
async def get_run_events(
    run_id: str, manager: Annotated[RunManager, Depends(get_run_manager)]
) -> list[Event]:
    if await manager.store.get(run_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Run {run_id} not found")
    return await manager.store.events(run_id)


@router.get("/{run_id}")
async def get_run(
    run_id: str, manager: Annotated[RunManager, Depends(get_run_manager)]
) -> RunDetail:
    run = await manager.store.get(run_id)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Run {run_id} not found")
    return run
