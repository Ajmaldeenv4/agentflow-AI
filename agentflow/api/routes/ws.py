"""`WS /ws/runs/{id}`: replay a run's stored events, then stream new ones live (spec §4.5).

The socket subscribes before it replays, and skips live events whose sequence number was already
replayed, so a watcher never misses or duplicates an event, even one that arrives mid-replay.
"""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from agentflow.events import Event, EventType
from agentflow.orchestration.runner import RunManager

router = APIRouter(tags=["events"])

NOT_FOUND = 4404
FINISHED_STATUSES = ("succeeded", "failed")


def _json(event: Event) -> dict[str, Any]:
    return event.model_dump(mode="json")


@router.websocket("/ws/runs/{run_id}")
async def stream_run(websocket: WebSocket, run_id: str) -> None:
    manager: RunManager | None = getattr(websocket.app.state, "run_manager", None)
    await websocket.accept()
    if manager is None or await manager.store.get(run_id) is None:
        await websocket.close(code=NOT_FOUND, reason=f"Run {run_id} not found")
        return
    try:
        async with manager.events.subscribe(run_id) as live:
            last_seq = 0
            for event in await manager.store.events(run_id):
                await websocket.send_json(_json(event))
                last_seq = max(last_seq, event.seq or 0)
                if event.type == EventType.RUN_FINISHED:
                    await websocket.close()
                    return
            run = await manager.store.get(run_id)
            if run is not None and run.status in FINISHED_STATUSES:
                # Its final events were published before the status changed, so anything not
                # replayed is already queued.
                while not live.empty():
                    event = live.get_nowait()
                    if event.seq is None or event.seq > last_seq:
                        await websocket.send_json(_json(event))
                await websocket.close()
                return
            async with aclosing(_until_gone(websocket, live)) as events:
                async for event in events:
                    if event.seq is not None and event.seq <= last_seq:
                        continue
                    await websocket.send_json(_json(event))
                    if event.type == EventType.RUN_FINISHED:
                        await websocket.close()
                        return
    except WebSocketDisconnect:
        return


async def _until_gone(websocket: WebSocket, live: asyncio.Queue[Event]) -> AsyncGenerator[Event]:
    """Live events until the browser leaves. Waiting on the queue alone would never notice that,
    and the subscription would stay for as long as the run stays quiet."""
    gone = asyncio.create_task(_wait_for_disconnect(websocket))
    waiting: asyncio.Task[Event] | None = None
    try:
        while True:
            waiting = asyncio.create_task(live.get())
            await asyncio.wait({waiting, gone}, return_when=asyncio.FIRST_COMPLETED)
            if gone.done():
                return
            yield waiting.result()
    finally:
        gone.cancel()
        if waiting is not None:
            waiting.cancel()


async def _wait_for_disconnect(websocket: WebSocket) -> None:
    while (await websocket.receive())["type"] != "websocket.disconnect":
        pass  # clients have nothing to say on this socket
