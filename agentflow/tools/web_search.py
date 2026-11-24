"""Optional `web_search` tool (spec §4.2): DuckDuckGo via ddgs, off unless WEB_SEARCH_ENABLED."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from ddgs import DDGS

from agentflow.memory.models import SearchHit

# A document could tell the Researcher to put private text into a web query. These limits don't
# prevent that, but they keep how much a run can leak small.
MAX_QUERY_CHARS = 120
MAX_SEARCHES_PER_RUN = 3

SearchFn = Callable[[str], Awaitable[list[SearchHit]]]


def short_query(query: str) -> str:
    return " ".join(query.split())[:MAX_QUERY_CHARS]


def limited(search: SearchFn) -> SearchFn:
    """`search` for one run: after MAX_SEARCHES_PER_RUN calls it finds nothing more."""
    calls = 0

    async def run(query: str) -> list[SearchHit]:
        nonlocal calls
        calls += 1
        return await search(query) if calls <= MAX_SEARCHES_PER_RUN else []

    return run


def _text_search(query: str, max_results: int) -> list[dict[str, Any]]:
    return DDGS().text(query, max_results=max_results) or []


async def web_search(query: str, max_results: int = 5) -> list[SearchHit]:
    results = await asyncio.to_thread(_text_search, query, max_results)
    return [
        SearchHit(
            chunk_id=result["href"],
            text=f"{result.get('title', '')}: {result.get('body', '')}".strip(": "),
            source=result["href"],
            score=0.0,
        )
        for result in results
        if result.get("href")
    ]
