import uuid
from collections.abc import Callable
from io import BytesIO

import chromadb
import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from agentflow.llm.base import Embedder
from agentflow.llm.fake import FakeEmbedder
from agentflow.memory.bus import MemoryBus, chroma_settings

MakeBus = Callable[[Embedder], MemoryBus]


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def make_bus() -> MakeBus:
    """Build in-memory buses that never see each other's data.

    EphemeralClient instances share one in-process store, so every bus gets a unique prefix.
    """
    client = chromadb.EphemeralClient(settings=chroma_settings())

    def factory(embedder: Embedder) -> MemoryBus:
        return MemoryBus(client, embedder, prefix=f"t{uuid.uuid4().hex[:12]}-")

    return factory


@pytest.fixture
def memory_bus(make_bus: MakeBus, embedder: FakeEmbedder) -> MemoryBus:
    return make_bus(embedder)


def build_pdf(pages: list[str]) -> bytes:
    """A real multi-page PDF; each newline in a page's text becomes a separate line."""
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    for text in pages:
        y = 800
        for line in text.splitlines():
            pdf.drawString(72, y, line)
            y -= 16
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


@pytest.fixture
def make_pdf() -> Callable[[list[str]], bytes]:
    return build_pdf
