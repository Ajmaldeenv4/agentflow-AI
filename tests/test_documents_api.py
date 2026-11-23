from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agentflow.api import app as app_module
from agentflow.api.app import create_app
from agentflow.api.routes import documents as documents_route
from agentflow.config import Settings
from agentflow.llm.base import Embedder, LLMError
from agentflow.memory.bus import MemoryBus
from agentflow.tools.search_documents import search_documents

BATTERY_PAGES = [
    "Lithium iron phosphate (LFP) cells are cheap,\nsafe and long lasting.\n"
    "They suit budget electric scooters well.",
    "Nickel manganese cobalt (NMC) cells have\nhigher energy density but cost more\n"
    "and need careful thermal management.",
    "Sodium-ion batteries avoid lithium entirely\nand perform well in cold weather.",
]

MakePdf = Callable[[list[str]], bytes]


def settings() -> Settings:
    return Settings(_env_file=None)  # type: ignore[call-arg]


@pytest.fixture
def client(memory_bus: MemoryBus) -> TestClient:
    return TestClient(create_app(settings(), memory_bus=memory_bus))


def upload(client: TestClient, filename: str, data: bytes, content_type: str = "text/plain"):
    return client.post("/documents", files={"file": (filename, data, content_type)})


async def test_upload_pdf_then_search_documents_returns_relevant_chunks(
    client: TestClient, memory_bus: MemoryBus, make_pdf: MakePdf
) -> None:
    response = upload(client, "batteries.pdf", make_pdf(BATTERY_PAGES), "application/pdf")

    assert response.status_code == 201
    body = response.json()
    assert body["filename"] == "batteries.pdf"
    assert body["chunks"] == 3

    hits = await search_documents(memory_bus, "cheap safe battery for a budget scooter", k=2)

    assert hits[0]["source"] == "batteries.pdf"
    assert hits[0]["page"] == 1
    assert "Lithium iron phosphate" in hits[0]["text"]
    assert hits[0]["score"] > hits[1]["score"]


def test_search_endpoint_returns_ranked_hits(client: TestClient, make_pdf: MakePdf) -> None:
    upload(client, "batteries.pdf", make_pdf(BATTERY_PAGES), "application/pdf")

    response = client.get("/documents/search", params={"q": "sodium cold weather", "k": 1})

    assert response.status_code == 200
    [hit] = response.json()
    assert hit["page"] == 3
    assert "Sodium-ion" in hit["text"]


def test_markdown_upload(client: TestClient) -> None:
    response = upload(client, "notes.md", b"# LFP\n\nCheap and safe.", "text/markdown")

    assert response.status_code == 201
    assert response.json()["chunks"] == 1


def test_uploading_the_same_file_twice_is_idempotent(
    client: TestClient, memory_bus: MemoryBus, make_pdf: MakePdf
) -> None:
    pdf = make_pdf(BATTERY_PAGES)

    first = upload(client, "batteries.pdf", pdf, "application/pdf").json()
    second = upload(client, "batteries.pdf", pdf, "application/pdf").json()

    assert first["doc_id"] == second["doc_id"]
    health = client.get("/health").json()["components"]["chroma"]
    assert health == {"status": "ok", "detail": "3 document chunks stored"}


def test_directory_parts_of_the_filename_are_dropped(client: TestClient) -> None:
    response = upload(client, "../../secret/notes.txt", b"hello world")

    assert response.status_code == 201
    assert response.json()["filename"] == "notes.txt"


@pytest.mark.parametrize(
    ("filename", "data", "status"),
    [
        ("report.docx", b"irrelevant", 415),
        ("empty.txt", b"   \n ", 422),
        ("broken.pdf", b"this is not a pdf", 422),
    ],
)
def test_bad_uploads_are_rejected(client: TestClient, filename: str, data: bytes, status: int):
    assert upload(client, filename, data).status_code == status


def test_too_large_upload_is_rejected(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(documents_route, "MAX_UPLOAD_BYTES", 10)

    response = upload(client, "big.txt", b"x" * 11)

    assert response.status_code == 413


def test_embedding_failure_returns_503(make_bus: Callable[[Embedder], MemoryBus]) -> None:
    class FailingEmbedder:
        async def embed(self, texts: Sequence[str]) -> list[list[float]]:
            raise LLMError("Cannot reach Ollama at http://ollama.test")

    client = TestClient(create_app(settings(), memory_bus=make_bus(FailingEmbedder())))

    response = upload(client, "notes.txt", b"hello world")

    assert response.status_code == 503
    assert "Cannot reach Ollama" in response.json()["detail"]


def test_upload_without_a_memory_bus_returns_503() -> None:
    client = TestClient(create_app(settings()))  # no lifespan run, so no bus is created

    assert upload(client, "notes.txt", b"hello world").status_code == 503


def test_search_requires_a_query(client: TestClient) -> None:
    assert client.get("/documents/search", params={"q": ""}).status_code == 422


def test_startup_creates_a_persistent_memory_bus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_module, "OllamaClient", _OfflineOllama)
    app = create_app(
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            chroma_path=str(tmp_path / "chroma"),
            database_url=f"sqlite:///{(tmp_path / 'db' / 'runs.db').as_posix()}",
        )
    )

    with TestClient(app):
        assert isinstance(app.state.memory_bus, MemoryBus)
        assert app.state.run_manager is not None
    assert (tmp_path / "chroma").exists()
    assert (tmp_path / "db" / "runs.db").exists()
    assert _OfflineOllama.closed


class _OfflineOllama:
    closed = False
    model = "offline-model"

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0] for _ in texts]

    async def aclose(self) -> None:
        type(self).closed = True


async def test_clearing_the_artifact_cache_over_the_api(
    client: TestClient, memory_bus: MemoryBus
) -> None:
    await memory_bus.put_artifact("a1", "Which cell?", {"template_hash": "t", "created_at": 1.0})

    first = client.delete("/memory/artifacts")
    second = client.delete("/memory/artifacts")

    assert (first.status_code, first.json()) == (200, {"deleted": 1})
    assert second.json() == {"deleted": 0}
