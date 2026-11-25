import uuid
from collections.abc import Callable, Iterator
from io import BytesIO

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from agentflow.llm.base import Embedder
from agentflow.llm.fake import FakeEmbedder
from agentflow.memory.bus import MemoryBus, ephemeral_client

MakeBus = Callable[[Embedder], MemoryBus]


@pytest.fixture(autouse=True)
def _allow_test_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """TestClient calls itself "testserver"."""
    monkeypatch.setenv("ALLOWED_HOSTS", '["localhost", "127.0.0.1", "::1", "testserver"]')


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def make_bus() -> Iterator[MakeBus]:
    """Build in-memory buses that never see each other's data.

    Each test gets its own store, and each bus in it a unique prefix.
    """
    client = ephemeral_client()

    def factory(embedder: Embedder) -> MemoryBus:
        return MemoryBus(client, embedder, prefix=f"t{uuid.uuid4().hex[:12]}-")

    yield factory
    client.close()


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
