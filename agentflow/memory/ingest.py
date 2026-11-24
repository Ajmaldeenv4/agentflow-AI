"""Turn uploaded PDF, Markdown and text files into chunks ready for embedding."""

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path, PurePath

from langchain_text_splitters import RecursiveCharacterTextSplitter

TEXT_SUFFIXES = frozenset({".md", ".markdown", ".txt"})
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".pdf"}

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150

# Limits per document. They bound how long one upload can keep the API and Ollama busy.
MAX_PDF_PAGES = 1000
MAX_TEXT_CHARS = 4_000_000
MAX_CHUNKS = 5000  # also what Chroma accepts in one write
PDF_TIMEOUT_S = 30.0
PDF_MEMORY_BYTES = 1024 * 1024 * 1024

_PDF_SCRIPT = Path(__file__).with_name("pdf_text.py")
_CHILD_ENV = ("PATH", "SYSTEMROOT", "TEMP", "TMP")  # in particular, not GEMINI_API_KEY


class UnsupportedDocumentError(ValueError):
    """The file type is not supported, or its content can't be read."""


@dataclass(frozen=True)
class Page:
    number: int | None  # 1-based for PDFs, None for text files
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    metadata: dict[str, str | int]


def document_id(data: bytes) -> str:
    """Content hash, so uploading the same file twice maps to the same chunks."""
    return hashlib.sha256(data).hexdigest()[:16]


def extract_pages(filename: str, data: bytes) -> list[Page]:
    suffix = PurePath(filename).suffix.lower()
    if suffix == ".pdf":
        return _pdf_pages(data)
    if suffix in TEXT_SUFFIXES:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise UnsupportedDocumentError("Text files must be UTF-8 encoded") from exc
        if len(text) > MAX_TEXT_CHARS:
            raise UnsupportedDocumentError(
                f"File has more than {MAX_TEXT_CHARS:,} characters of text"
            )
        return [Page(None, text)]
    raise UnsupportedDocumentError(
        f"Unsupported file type '{suffix or filename}'. Use one of: "
        + ", ".join(sorted(SUPPORTED_SUFFIXES))
    )


def _pdf_pages(data: bytes) -> list[Page]:
    """Parse the PDF in a child process with limits; pdf_text.py explains why."""
    limits = (MAX_PDF_PAGES, MAX_TEXT_CHARS, PDF_MEMORY_BYTES)
    command = [sys.executable, "-I", str(_PDF_SCRIPT), *map(str, limits)]
    env = {name: os.environ[name] for name in _CHILD_ENV if name in os.environ}
    try:
        child = subprocess.run(  # fixed arguments; the file only goes to stdin
            command, input=data, capture_output=True, timeout=PDF_TIMEOUT_S, env=env, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise UnsupportedDocumentError(
            f"Could not read PDF: it took longer than {PDF_TIMEOUT_S:g} seconds"
        ) from exc
    try:
        result = json.loads(child.stdout)
    except ValueError as exc:  # it crashed, e.g. out of memory
        raise UnsupportedDocumentError("Could not read PDF") from exc
    if "error" in result:
        raise UnsupportedDocumentError(result["error"])
    return [Page(number, text) for number, text in enumerate(result["pages"], start=1)]


def chunk_document(
    filename: str,
    data: bytes,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[str, list[Chunk]]:
    doc_id = document_id(data)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[Chunk] = []
    for page in extract_pages(filename, data):
        for piece in splitter.split_text(page.text):
            text = piece.strip()
            if not text:
                continue
            index = len(chunks)
            metadata: dict[str, str | int] = {
                "doc_id": doc_id,
                "filename": filename,
                "chunk_index": index,
            }
            if page.number is not None:
                metadata["page"] = page.number
            if index >= MAX_CHUNKS:
                raise UnsupportedDocumentError(f"Document has more than {MAX_CHUNKS:,} chunks")
            chunks.append(Chunk(id=f"{doc_id}:{index}", text=text, metadata=metadata))
    return doc_id, chunks
