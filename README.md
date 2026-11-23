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
3. **Analyzer** drafts claims, each citing evidence IDs. The draft is parsed with LangChain's `PydanticOutputParser`. If it doesn't parse, `OutputFixingParser` gets one attempt to repair it.
4. **Validator** runs as the Analyzer task's CrewAI guardrail. It sends every claim, with the snippets it cites, to **Gemini** (or to Mistral if `GEMINI_API_KEY` isn't set; the run records which). Gemini answers `supported`, `unsupported` or `contradicted` for each. If any claim isn't supported, the draft goes back to the Analyzer with specific feedback, up to `MAX_CORRECTIONS` times (default 2).
5. **Reporter** writes the title, summary and recommendation around the validated claims. Claims still unsupported after the retries are listed under "Removed claims".

Send `"validation": false` with `POST /runs` to skip steps 3–4, for example to measure a baseline.

### Engines and modes

Every engine uses the same agent definitions (`agentflow/agents/*.yaml`), tools, judge and limits, so their results can be compared fairly.

| `engine` / `mode` | How the agents are coordinated |
|---|---|
| `crewai` / `sequential` (default) | One CrewAI crew with `Process.sequential`: Researcher → Analyzer (Validator guardrail) → Reporter |
| `crewai` / `hierarchical` | `Process.hierarchical`: a **Manager** agent (`manager.yaml`) delegates each task to its worker and passes the answer back |
| `autogen` / `sequential` | An AutoGen AgentChat `SelectorGroupChat` with the four agents. A candidate function only lets the workflow's next agent speak (after `REVISE`, the Analyzer; after `APPROVED`, the Reporter), and the run stops when the Reporter speaks |

Runs execute in the background, one at a time by default (`MAX_CONCURRENT_RUNS`). Every step is stored in SQLite as an event.

## Checks

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
cd frontend && npm run lint && npm run build && npm test -- --run
```
