from collections.abc import Callable

import pytest

from agentflow.memory.ingest import UnsupportedDocumentError, chunk_document, extract_pages


def test_text_file_becomes_one_chunk_with_metadata() -> None:
    doc_id, chunks = chunk_document("notes.txt", b"Lithium iron phosphate is safe.")

    assert len(chunks) == 1
    assert chunks[0].id == f"{doc_id}:0"
    assert chunks[0].text == "Lithium iron phosphate is safe."
    assert chunks[0].metadata == {"doc_id": doc_id, "filename": "notes.txt", "chunk_index": 0}


def test_long_text_is_split_into_bounded_overlapping_chunks() -> None:
    text = " ".join(f"word{i}" for i in range(2000)).encode()

    _, chunks = chunk_document("long.txt", text, chunk_size=200, chunk_overlap=50)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 200 for chunk in chunks)
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    last_word_of_first = chunks[0].text.split()[-1]
    assert last_word_of_first in chunks[1].text.split()


def test_same_content_gets_same_ids_and_different_content_does_not() -> None:
    first_id, first = chunk_document("a.txt", b"same text")
    again_id, again = chunk_document("b.txt", b"same text")
    other_id, _ = chunk_document("a.txt", b"different text")

    assert first_id == again_id
    assert [c.id for c in first] == [c.id for c in again]
    assert other_id != first_id


def test_markdown_with_byte_order_mark_is_decoded() -> None:
    _, chunks = chunk_document("notes.md", b"\xef\xbb\xbf# Title\n\nBody text")

    assert chunks[0].text.startswith("# Title")


def test_pdf_pages_are_numbered(make_pdf: Callable[[list[str]], bytes]) -> None:
    pdf = make_pdf(["Page one is about LFP cells", "Page two is about NMC cells"])

    pages = extract_pages("cells.pdf", pdf)
    _, chunks = chunk_document("cells.pdf", pdf)

    assert [page.number for page in pages] == [1, 2]
    assert "LFP" in pages[0].text
    assert [chunk.metadata["page"] for chunk in chunks] == [1, 2]


@pytest.mark.parametrize(
    ("filename", "data", "message"),
    [
        ("report.docx", b"irrelevant", "Unsupported file type"),
        ("no_extension", b"irrelevant", "Unsupported file type"),
        ("notes.txt", b"\xff\xfe\x00b\x00a\x00d", "UTF-8"),
        ("broken.pdf", b"this is not a pdf", "Could not read PDF"),
    ],
)
def test_unreadable_files_are_rejected(filename: str, data: bytes, message: str) -> None:
    with pytest.raises(UnsupportedDocumentError, match=message):
        chunk_document(filename, data)


def test_blank_text_yields_no_chunks() -> None:
    _, chunks = chunk_document("blank.txt", b"   \n\n  ")

    assert chunks == []
