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
| `POST` | `/runs` | Start a run: `{"question": "...", "engine": "crewai", "mode": "sequential"}`; returns `run_id` |
| `GET` | `/runs/{id}` | Status, metrics, evidence and the final report (JSON + Markdown) |
| `GET` | `/runs` | Recent runs, newest first |

```bash
curl -F "file=@paper.pdf" http://localhost:8000/documents
curl "http://localhost:8000/documents/search?q=cheap+safe+battery&k=3"
curl -X POST http://localhost:8000/runs -H "Content-Type: application/json" \
  -d '{"question": "Which battery chemistry suits a budget e-scooter?"}'
```

The first time, download the chat model too (about 4 GB):

```bash
docker compose exec ollama ollama pull mistral:7b-instruct
```

## How a run works

1. The question is used to retrieve the most relevant chunks. Each one gets an evidence ID (`E1`, `E2`, ...).
2. **Researcher** (CrewAI agent, Mistral-7B) writes one finding per useful source. It can call `search_documents` (and `web_search`, if enabled) for more.
3. **Analyzer** drafts claims, each citing evidence IDs.
4. **Validator** checks each claim against the evidence it cites.
5. **Reporter** writes the final report. Any claim left without a valid citation is moved to "Removed claims".

Runs execute in the background, one at a time by default (`MAX_CONCURRENT_RUNS`). Every step is stored in SQLite as an event.

## Checks

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
cd frontend && npm run lint && npm run build && npm test -- --run
```
