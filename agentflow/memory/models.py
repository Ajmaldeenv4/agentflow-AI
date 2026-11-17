"""Records stored on the memory bus."""

from datetime import UTC, datetime

from pydantic import BaseModel, Field


class SearchHit(BaseModel):
    chunk_id: str
    text: str
    source: str
    page: int | None = None
    score: float = Field(description="Cosine similarity, 1.0 = identical")


class Evidence(BaseModel):
    id: str
    run_id: str
    claim: str
    source: str
    snippet: str
    agent: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
