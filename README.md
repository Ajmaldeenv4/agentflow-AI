# AgentFlow AI

A multi-agent research and reasoning framework: four agents (Researcher, Analyzer, Validator and Reporter) answer a question from your documents, check every claim against stored evidence, and stream progress to a live React dashboard.

> Work in progress. See [agentflow-ai.md](agentflow-ai.md) for the full build spec.

## Quick start

With Docker (API on :8000, dashboard on :5173, Ollama on :11434):

```bash
cp .env.example .env
docker compose up --build
```

Local development:

```bash
uv sync
uv run uvicorn agentflow.api.app:app --reload
cd frontend && npm install && npm run dev
```

Check the services at http://localhost:8000/health. The first time, download the embedding model:

```bash
docker compose exec ollama ollama pull nomic-embed-text
```

## API so far

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Ollama (and which models are pulled), Gemini key, Chroma status |
| `POST` | `/documents` | Upload a PDF, Markdown or TXT file (max 20 MB); it is chunked and embedded into ChromaDB |
| `GET` | `/documents/search?q=...&k=5` | Search the uploaded chunks (handy for checking ingestion) |

```bash
curl -F "file=@paper.pdf" http://localhost:8000/documents
curl "http://localhost:8000/documents/search?q=cheap+safe+battery&k=3"
```

## Checks

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
cd frontend && npm run lint && npm run build && npm test -- --run
```
