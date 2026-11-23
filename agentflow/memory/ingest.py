"""Turn uploaded PDF, Markdown and text files into chunks ready for embedding."""

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePath

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

TEXT_SUFFIXES = frozenset({".md", ".markdown", ".txt"})
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | {".pdf"}

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150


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
        try:
            reader = PdfReader(BytesIO(data))
            return [Page(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
        except PdfReadError as exc:
            raise UnsupportedDocumentError(f"Could not read PDF: {exc}") from exc
    if suffix in TEXT_SUFFIXES:
        try:
            return [Page(None, data.decode("utf-8-sig"))]
        except UnicodeDecodeError as exc:
            raise UnsupportedDocumentError("Text files must be UTF-8 encoded") from exc
    raise UnsupportedDocumentError(
        f"Unsupported file type '{suffix or filename}'. Use one of: "
        + ", ".join(sorted(SUPPORTED_SUFFIXES))
    )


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
            chunks.append(Chunk(id=f"{doc_id}:{index}", text=text, metadata=metadata))
    return doc_id, chunks
