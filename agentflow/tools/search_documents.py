"""`search_documents` tool (spec §4.2): ChromaDB retrieval over uploaded files.

A plain async function. Phase 2 binds the bus and wraps it as a CrewAI or AutoGen tool.
"""

from typing import Any

from agentflow.memory.bus import MemoryBus


async def search_documents(bus: MemoryBus, query: str, k: int = 5) -> list[dict[str, Any]]:
    """Return the `k` uploaded-document chunks most relevant to `query`, best match first."""
    hits = await bus.search_documents(query, k)
    return [hit.model_dump() for hit in hits]
