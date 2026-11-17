"""Optional `web_search` tool (spec §4.2): DuckDuckGo via ddgs, off unless WEB_SEARCH_ENABLED."""

import asyncio
from typing import Any

from ddgs import DDGS

from agentflow.memory.models import SearchHit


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
