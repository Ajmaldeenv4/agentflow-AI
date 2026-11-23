from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agentflow.llm.base import Embedder
from agentflow.llm.fake import FakeEmbedder
from agentflow.memory.bus import MemoryBus, ephemeral_client, persistent_client
from agentflow.memory.ingest import Chunk, chunk_document
from agentflow.memory.models import Evidence


async def ingest(bus: MemoryBus, filename: str, text: str) -> list[Chunk]:
    _, chunks = chunk_document(filename, text.encode())
    await bus.add_document_chunks(chunks)
    return chunks


async def test_search_ranks_the_relevant_chunk_first(memory_bus: MemoryBus) -> None:
    await ingest(memory_bus, "lfp.txt", "Lithium iron phosphate cells are cheap and safe.")
    await ingest(memory_bus, "nmc.txt", "Nickel manganese cobalt cells have high energy density.")
    await ingest(memory_bus, "alps.txt", "The weather in the Alps is cold in winter.")

    hits = await memory_bus.search_documents("cheap safe lithium iron phosphate", k=3)

    assert hits[0].source == "lfp.txt"
    assert len(hits) == 3
    assert hits[0].score > hits[1].score >= hits[2].score
    assert 0 < hits[0].score <= 1
    assert hits[0].page is None


async def test_k_limits_the_number_of_hits(memory_bus: MemoryBus) -> None:
    for i in range(4):
        await ingest(memory_bus, f"doc{i}.txt", f"battery note number {i}")

    assert len(await memory_bus.search_documents("battery", k=2)) == 2


async def test_reuploading_a_document_does_not_duplicate_chunks(memory_bus: MemoryBus) -> None:
    text = "Sodium-ion batteries work well in the cold."
    await ingest(memory_bus, "na.txt", text)
    await ingest(memory_bus, "na-copy.txt", text)

    assert await memory_bus.document_chunk_count() == 1


async def test_search_on_an_empty_store_returns_nothing(memory_bus: MemoryBus) -> None:
    assert await memory_bus.search_documents("anything") == []


async def test_search_rejects_non_positive_k(memory_bus: MemoryBus) -> None:
    with pytest.raises(ValueError, match="k must be at least 1"):
        await memory_bus.search_documents("anything", k=0)


async def test_adding_no_chunks_skips_embedding(
    memory_bus: MemoryBus, embedder: FakeEmbedder
) -> None:
    assert await memory_bus.add_document_chunks([]) == 0
    assert embedder.calls == 0


async def test_evidence_round_trip_is_filtered_by_run(memory_bus: MemoryBus) -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    later = Evidence(
        id="ev-2", run_id="run-a", claim="LFP is safe", source="lfp.txt", snippet="safe",
        agent="researcher", created_at=start + timedelta(minutes=1),
    )  # fmt: skip
    earlier = Evidence(
        id="ev-1", run_id="run-a", claim="LFP is cheap", source="lfp.txt", snippet="cheap",
        agent="researcher", created_at=start,
    )  # fmt: skip
    other_run = Evidence(
        id="ev-3", run_id="run-b", claim="NMC is dense", source="nmc.txt", snippet="dense",
        agent="researcher", created_at=start,
    )  # fmt: skip
    for evidence in (later, earlier, other_run):
        await memory_bus.add_evidence(evidence)

    assert await memory_bus.get_evidence("run-a") == [earlier, later]
    assert await memory_bus.get_evidence("run-missing") == []


async def test_buses_with_different_prefixes_are_isolated(
    make_bus: Callable[[Embedder], MemoryBus], embedder: FakeEmbedder
) -> None:
    first = make_bus(embedder)
    second = make_bus(embedder)

    await ingest(first, "only-in-first.txt", "isolated content")

    assert await first.document_chunk_count() == 1
    assert await second.document_chunk_count() == 0


@pytest.mark.parametrize("kind", ["in-memory", "on-disk"])
async def test_collections_stay_searchable_while_others_are_in_use(
    kind: str, embedder: FakeEmbedder, tmp_path: Path
) -> None:
    """Chroma's default index cache is tiny on Windows: an evicted index finds nothing again."""
    client = ephemeral_client() if kind == "in-memory" else persistent_client(str(tmp_path))
    try:
        buses = [MemoryBus(client, embedder, prefix=f"bus{i:02}-") for i in range(40)]
        for bus in buses:
            await ingest(bus, "lfp.txt", "Lithium iron phosphate cells are cheap.")

        # The first search loads each index; the second finds out which ones were evicted since.
        for _ in range(2):
            found = [len(await bus.search_documents("cheap cells", k=1)) for bus in buses]
            assert found == [1] * len(buses)
    finally:
        client.close()


async def test_heartbeat_reports_a_timestamp(memory_bus: MemoryBus) -> None:
    assert isinstance(await memory_bus.heartbeat(), int)
