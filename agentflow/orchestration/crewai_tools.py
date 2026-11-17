"""CrewAI tool wrappers. CrewAI runs tools in worker threads; work goes back to the main loop."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from crewai.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr

from agentflow.orchestration.crewai_llm import run_on_loop

QueryFn = Callable[[str], Awaitable[str]]


class QueryInput(BaseModel):
    query: str = Field(..., description="A short, focused search query")


class _LoopTool(BaseTool):
    args_schema: type[BaseModel] = QueryInput
    _fn: Any = PrivateAttr()
    _loop: Any = PrivateAttr()

    def __init__(self, fn: QueryFn, loop: asyncio.AbstractEventLoop, **data: Any) -> None:
        super().__init__(**data)
        self._fn = fn
        self._loop = loop

    def _run(self, query: str) -> str:
        return run_on_loop(self._fn(query), self._loop)


class SearchDocumentsTool(_LoopTool):
    name: str = "search_documents"
    description: str = (
        "Search the uploaded documents. Returns snippets, each with an evidence ID you can cite."
    )


class WebSearchTool(_LoopTool):
    name: str = "web_search"
    description: str = (
        "Search the web with DuckDuckGo. Returns snippets, each with an evidence ID you can cite."
    )
