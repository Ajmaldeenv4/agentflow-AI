"""Shared-memory bus on ChromaDB (spec §4.3).

Embeddings are computed by our own async Embedder and passed to Chroma explicitly, so Chroma
never calls a model itself and tests can swap in a fake embedder.
"""

import asyncio
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from chromadb.api import ClientAPI, ServerAPI
from chromadb.api.client import Client
from chromadb.api.rust import RustBindingsAPI
from chromadb.config import Settings as ChromaSettings
from chromadb.config import System

from agentflow.llm.base import Embedder
from agentflow.memory.ingest import Chunk
from agentflow.memory.models import Evidence, SearchHit

DOCUMENTS = "documents"
EVIDENCE = "evidence"
ARTIFACTS = "artifacts"
COLLECTIONS = (DOCUMENTS, EVIDENCE, ARTIFACTS)

EMBED_BATCH = 64  # texts per embedding request, so agents get a turn during a large upload
MIN_INDEX_CACHE = 4096  # HNSW indexes Chroma keeps open; see _open


def persistent_client(path: str) -> ClientAPI:
    """Data on disk. Open each path once per process."""
    return _open(is_persistent=True, persist_directory=path)


def ephemeral_client() -> ClientAPI:
    """A new, empty in-memory store (for tests)."""
    return _open(is_persistent=False)


def _open(**settings: Any) -> ClientAPI:
    """Like chromadb.PersistentClient/EphemeralClient, but with a larger index cache.

    Chroma sizes its in-process cache of HNSW indexes from the process's open-file limit: 102 on
    Windows. The cache evicts well before it is full (3 collections were enough in 3% of trials),
    and an evicted index that was never written to disk is lost: searches return nothing or raise
    "Nothing found on disk", while the collection's count() stays right.
    """
    system = System(ChromaSettings(anonymized_telemetry=False, **settings))
    api = system.instance(ServerAPI)
    if isinstance(api, RustBindingsAPI):
        api.hnsw_cache_size = max(api.hnsw_cache_size, MIN_INDEX_CACHE)  # read by start()
    system.start()
    return Client.from_system(system)


class MemoryBus:
    def __init__(self, client: ClientAPI, embedder: Embedder, *, prefix: str = "") -> None:
        self.client = client
        self.embedder = embedder
        self._collections = {
            name: client.get_or_create_collection(
                f"{prefix}{name}",
                embedding_function=None,
                configuration={"hnsw": {"space": "cosine"}},
            )
            for name in COLLECTIONS
        }

    # Documents

    async def add_document_chunks(self, chunks: Sequence[Chunk]) -> int:
        if not chunks:
            return 0
        embeddings: list[list[float]] = []
        for start in range(0, len(chunks), EMBED_BATCH):
            batch = chunks[start : start + EMBED_BATCH]
            embeddings += await self.embedder.embed([chunk.text for chunk in batch])
        await asyncio.to_thread(
            self._collections[DOCUMENTS].upsert,
            ids=[chunk.id for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.metadata for chunk in chunks],
        )
        return len(chunks)

    async def search_documents(self, query: str, k: int = 5) -> list[SearchHit]:
        if k < 1:
            raise ValueError("k must be at least 1")
        [vector] = await self.embedder.embed([query])
        result = await asyncio.to_thread(
            self._collections[DOCUMENTS].query,
            query_embeddings=[vector],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        return [
            SearchHit(
                chunk_id=chunk_id,
                text=text,
                source=str(metadata.get("filename", "")),
                page=_optional_int(metadata.get("page")),
                score=round(1.0 - distance, 4),
            )
            for chunk_id, text, metadata, distance in zip(
                result["ids"][0],
                _first(result["documents"]),
                _first(result["metadatas"]),
                _first(result["distances"]),
                strict=True,
            )
        ]

    async def document_chunk_count(self) -> int:
        return await asyncio.to_thread(self._collections[DOCUMENTS].count)

    # Evidence

    async def add_evidence(self, evidence: Evidence) -> None:
        [vector] = await self.embedder.embed([f"{evidence.claim}\n{evidence.snippet}"])
        await asyncio.to_thread(
            self._collections[EVIDENCE].upsert,
            # Every run numbers its evidence from E1, so the run is part of the stored ID.
            ids=[f"{evidence.run_id}:{evidence.id}"],
            embeddings=[vector],
            documents=[evidence.snippet],
            metadatas=[
                {
                    "evidence_id": evidence.id,
                    "run_id": evidence.run_id,
                    "claim": evidence.claim,
                    "source": evidence.source,
                    "agent": evidence.agent,
                    "created_at": evidence.created_at.isoformat(),
                }
            ],
        )

    async def get_evidence(self, run_id: str) -> list[Evidence]:
        result = await asyncio.to_thread(
            self._collections[EVIDENCE].get,
            where={"run_id": run_id},
            include=["documents", "metadatas"],
        )
        records = [
            Evidence(
                # Records stored before the run was part of the ID used the evidence ID alone.
                id=str(metadata.get("evidence_id", stored_id)),
                run_id=str(metadata["run_id"]),
                claim=str(metadata["claim"]),
                source=str(metadata["source"]),
                snippet=snippet,
                agent=str(metadata["agent"]),
                created_at=datetime.fromisoformat(str(metadata["created_at"])),
            )
            for stored_id, snippet, metadata in zip(
                result["ids"], result["documents"] or [], result["metadatas"] or [], strict=True
            )
        ]
        return sorted(records, key=lambda record: record.created_at)

    # Artifacts (the cache of earlier LLM work, spec §4.3)

    async def put_artifact(
        self, artifact_id: str, question: str, metadata: dict[str, str | int | float]
    ) -> None:
        [vector] = await self.embedder.embed([question])
        await asyncio.to_thread(
            self._collections[ARTIFACTS].upsert,
            ids=[artifact_id],
            embeddings=[vector],
            documents=[question],
            metadatas=[metadata],
        )

    async def get_artifact(self, artifact_id: str) -> dict[str, Any] | None:
        result = await asyncio.to_thread(
            self._collections[ARTIFACTS].get, ids=[artifact_id], include=["metadatas"]
        )
        metadatas = result["metadatas"] or []
        return dict(metadatas[0]) if metadatas else None

    async def find_artifact(
        self, question_vector: list[float], template_hash: str, created_after: float
    ) -> tuple[dict[str, Any], float] | None:
        """The closest fresh artifact for the same sub-task, with its cosine similarity."""
        result = await asyncio.to_thread(
            self._collections[ARTIFACTS].query,
            query_embeddings=[question_vector],
            n_results=1,
            where={
                "$and": [
                    {"template_hash": template_hash},
                    {"created_at": {"$gte": created_after}},
                ]
            },
            include=["metadatas", "distances"],
        )
        metadatas, distances = _first(result["metadatas"]), _first(result["distances"])
        if not metadatas:
            return None
        return dict(metadatas[0]), round(1.0 - distances[0], 4)

    async def clear_artifacts(self) -> int:
        collection = self._collections[ARTIFACTS]
        ids = (await asyncio.to_thread(collection.get, include=[]))["ids"]
        if ids:
            await asyncio.to_thread(collection.delete, ids=ids)
        return len(ids)

    async def artifact_count(self) -> int:
        return await asyncio.to_thread(self._collections[ARTIFACTS].count)

    # Health

    async def heartbeat(self) -> int:
        return await asyncio.to_thread(self.client.heartbeat)


def _first(rows: list[list[Any]] | None) -> list[Any]:
    return rows[0] if rows else []


def _optional_int(value: object) -> int | None:
    return value if isinstance(value, int) else None
