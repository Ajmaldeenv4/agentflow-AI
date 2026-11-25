"""`POST /documents`: upload, chunk and embed files. `GET /documents/search`: query them."""

import asyncio
from pathlib import PurePath
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, UploadFile, status
from pydantic import BaseModel

from agentflow.api.deps import get_memory_bus
from agentflow.llm.base import LLMError
from agentflow.memory.bus import MemoryBus
from agentflow.memory.ingest import SUPPORTED_SUFFIXES, UnsupportedDocumentError, chunk_document
from agentflow.memory.models import SearchHit

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_CONCURRENT_UPLOADS = 2

router = APIRouter(prefix="/documents", tags=["documents"])


class DocumentUploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunks: int


@router.post("", status_code=status.HTTP_201_CREATED)
async def upload_document(
    request: Request,
    file: UploadFile,
    bus: Annotated[MemoryBus, Depends(get_memory_bus)],
) -> DocumentUploadResponse:
    # The rest wait here, with their file still on disk.
    async with request.app.state.upload_slots:
        return await _ingest(file, bus)


async def _ingest(file: UploadFile, bus: MemoryBus) -> DocumentUploadResponse:
    filename = PurePath(file.filename or "").name
    if PurePath(filename).suffix.lower() not in SUPPORTED_SUFFIXES:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Unsupported file type. Use one of: {', '.join(sorted(SUPPORTED_SUFFIXES))}",
        )

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
        )

    try:
        doc_id, chunks = await asyncio.to_thread(chunk_document, filename, data)
    except UnsupportedDocumentError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    if not chunks:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "No extractable text found (scanned PDFs need OCR first)",
        )

    try:
        await bus.add_document_chunks(chunks)
    except LLMError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

    return DocumentUploadResponse(doc_id=doc_id, filename=filename, chunks=len(chunks))


@router.get("/search")
async def search(
    q: Annotated[str, Query(min_length=1, description="Search query")],
    bus: Annotated[MemoryBus, Depends(get_memory_bus)],
    k: Annotated[int, Query(ge=1, le=20)] = 5,
) -> list[SearchHit]:
    try:
        return await bus.search_documents(q, k)
    except LLMError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
