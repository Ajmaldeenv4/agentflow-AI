# AgentFlow AI

A multi-agent research and reasoning framework. Four agents (**Researcher**, **Analyzer**, **Validator** and **Reporter**) answer a question from your documents. Every claim is checked against the evidence it cites, unsupported claims are sent back for correction or removed, and you can watch the run live in a React dashboard.

![Live run](docs/screenshots/live-run.jpg)

- **Two orchestration engines behind one interface:** CrewAI (`sequential` and `hierarchical` with a Manager agent) and AutoGen AgentChat (a `SelectorGroupChat`). All of them use the same agent definitions, tools, judge and metrics.
- **Local inference:** Ollama running **Mistral-7B**, with `nomic-embed-text` embeddings.
- **Shared-memory bus on ChromaDB:** stores documents, evidence and an **artifact cache**. Earlier LLM work is reused when the same sub-task comes up for the same or a similar question, so it isn't recomputed.
- **Self-correcting validation loop:**
  - LangChain `PydanticOutputParser`, with one `OutputFixingParser` attempt.
  - A **Gemini** judge (Mistral as a fallback) checks every claim against its cited snippets.
  - Claims that aren't supported go back to the Analyzer with feedback. Any still unsupported after the retries are removed.
- **FastAPI + WebSocket backend and a React dashboard:** a live agent graph, an event timeline, token and memory counters, and reports with clickable citations.

## Quick start

Needs Docker. The first start downloads Mistral-7B and the embedding model (about 4.4 GB).

```bash
git clone https://github.com/Ajmaldeenv4/agentflow-AI.git && cd agentflow-AI
cp .env.example .env          # optional: add GEMINI_API_KEY to judge claims with Gemini
docker compose up --build
```

With an NVIDIA GPU, run Ollama on it instead (much faster; on Windows this goes through Docker Desktop's WSL2 backend):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Open **http://localhost:5173**, upload a few PDF, Markdown or text files, and ask a question. The API (with interactive docs at `/docs`) runs on http://localhost:8000.

For a full explanation of how everything works, why each tool was chosen, and troubleshooting, see the [walkthrough](docs/WALKTHROUGH.md).

## Architecture

```mermaid
flowchart TB
    UI["React dashboard<br/>new run · live graph · timeline · report · runs"]
    subgraph API["FastAPI"]
        R["/runs · /documents · /memory · /health"]
        WS["WS /ws/runs/{id}"]
        BUS["EventBus<br/>(persist, then fan out)"]
    end
    subgraph ORCH["Orchestrator interface"]
        C1["CrewAI · sequential"]
        C2["CrewAI · hierarchical<br/>(Manager delegates)"]
        A1["AutoGen · SelectorGroupChat"]
    end
    subgraph AGENTS["Same four agents (agents/*.yaml)"]
        RE[Researcher] --> AN[Analyzer]
        AN -->|draft| VA[Validator]
        VA -->|feedback| AN
        VA -->|validated claims| RP[Reporter]
    end
    MEM[("ChromaDB memory bus<br/>documents · evidence · artifacts")]
    OL["Ollama<br/>Mistral-7B + nomic-embed-text"]
    GE["Gemini API<br/>(claim judge)"]
    DB[("SQLite<br/>runs · events · evidence")]

    UI -- REST --> R
    UI <-- live events --> WS
    R --> ORCH
    ORCH --> AGENTS
    ORCH -- events --> BUS
    BUS --> WS
    BUS --> DB
    AGENTS --> MEM
    AGENTS --> OL
    VA --> GE
```

## How a run works

1. The question is used to retrieve the most relevant chunks. Each one gets an evidence ID (`E1`, `E2`, ...).
2. **Researcher** writes one finding per useful source. It can call `search_documents` (and `web_search`, if enabled) for more, using a text ReAct format that Mistral-7B follows reliably.
3. **Analyzer** drafts claims, each citing evidence IDs. The draft is parsed with LangChain's `PydanticOutputParser`; if it doesn't parse, `OutputFixingParser` gets one attempt.
4. **Validator** runs as the Analyzer task's CrewAI guardrail. In AutoGen it's an agent in the group chat. It sends every claim, with the snippets it cites, to the judge, which answers `supported`, `unsupported` or `contradicted`. If any claim isn't supported, the draft goes back with specific feedback, up to `MAX_CORRECTIONS` times.
5. **Reporter** writes the title, summary and recommendation. The claims come from the validated draft, so a removed claim can't reappear. Removed claims are listed separately.

Before every LLM call, the **artifact cache** looks for earlier work on the same sub-task. A sub-task is the full prompt with the question masked out, so a cached answer is only reused for the exact same evidence and turn. It's reused when the question is the same or at least `ARTIFACT_SIM_THRESHOLD` (0.92) similar, and newer than `ARTIFACT_TTL_HOURS`. A hit emits a `memory_hit` event instead of an `llm_call`.

### Engines and modes

| `engine` / `mode` | How the agents are coordinated |
|---|---|
| `crewai` / `sequential` (default) | One CrewAI crew with `Process.sequential`: Researcher → Analyzer (Validator guardrail) → Reporter |
| `crewai` / `hierarchical` | `Process.hierarchical`: a **Manager** agent delegates each task to its worker. If it answers a task itself, the task is sent back once, and anything it still answers itself is counted (`manager_answered_directly`) |
| `autogen` / `sequential` | An AutoGen AgentChat `SelectorGroupChat` with the four agents. A candidate function lets only the workflow's next agent speak (after `REVISE`, the Analyzer; after `APPROVED`, the Reporter), and the run stops when the Reporter speaks |

## Results

Measured on 2026-11-23 with `python -m eval.run --limit 3`: 3 of the 30 questions, 21 runs, Mistral-7B on an RTX 4070 laptop GPU (8 GB) with 16 GB of RAM. 19 of the 21 runs succeeded. Raw output: [eval/results](eval/results/results.md). The prompts have since gained a note that documents are data, not instructions, so a new run may differ.

**Read these as a smoke test, not a benchmark.** There are 3 questions, one run each, and 1–7 claims per cell. **Mistral-7B judged the claims**, both inside the validation loop and for the scores, so the scores aren't independent of the loop.

**Validation loop**

| Metric | Without validation | With validation loop |
|---|---|---|
| Unsupported-claim rate | 17% (1/6) | 0% (0/7) |
| Avg corrections per run | – | 0.0 |
| Avg LLM calls per run | 3.0 | 4.0 |
| Avg run time (s) | 21 | 21 |

This doesn't show that the loop helps: it flagged, corrected and removed nothing in these three runs, so the one-claim difference comes from the drafts themselves. An earlier run the same day, judged by `gemini-3.6-flash`, scored 14% (1/7) without validation and 17% (1/6) with it. That run ran out of free Gemini quota before finishing, so only this part of it is reported.

**Memory reuse** (average per run)

| Metric | First run | Repeat question | Similar question |
|---|---|---|---|
| LLM calls | 5.3 | 0.0 | 1.3 |
| Tokens | 11275 | 0 | 2652 |
| Memory hits | 0.0 | 5.3 | 4.0 |
| Run time (s) | 53 | 1 | 14 |

All 3 repeated questions were answered without an LLM call, and so were 2 of the 3 reworded ones. The third missed the cache completely and ran all 4 calls again.

**Engines**

| Engine / mode | Succeeded | Unsupported-claim rate | Avg LLM calls | Avg run time (s) |
|---|---|---|---|---|
| crewai / sequential | 3/3 | 0% (0/7) | 4.0 | 21 |
| crewai / hierarchical | 1/3 | 0% (0/1) | 7.0 | 126 |
| autogen / sequential | 3/3 | 0% (0/5) | 4.0 | 16 |

In hierarchical mode, one run failed because Ollama was killed when the machine ran out of RAM, and one because Mistral returned the JSON schema instead of a draft. In the run that succeeded, the Manager answered all three tasks itself instead of delegating.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents` | Upload a PDF, Markdown or TXT file (max 20 MB); it's chunked and embedded into ChromaDB |
| `GET` | `/documents/search?q=...&k=5` | Search the uploaded chunks |
| `POST` | `/runs` | Start a run: `{"question", "engine", "mode", "validation", "use_cache"}`; returns `run_id` |
| `GET` | `/runs` | Recent runs, with metrics |
| `GET` | `/runs/{id}` | Status, metrics, evidence and the final report (JSON + Markdown) |
| `GET` | `/runs/{id}/events` | All events of a run |
| `WS` | `/ws/runs/{id}` | Live event stream: replays stored events, then streams new ones |
| `DELETE` | `/memory/artifacts` | Clear the artifact cache |
| `GET` | `/health` | Ollama (and which models are pulled), Gemini key, Chroma |

Events: `run_started`, `agent_started`, `tool_called`, `memory_hit`, `llm_call`, `claim_flagged`, `correction`, `agent_finished`, `run_finished`, `error`. Each event carries `ts`, `agent`, `payload`, `tokens`, `latency_ms` and a per-run `seq`.

## Configuration

Set these in `.env` (see `.env.example`):

| Variable | Default | What it does |
|---|---|---|
| `GEMINI_API_KEY` | – | Judge claims with Gemini. Without it, Mistral judges, and each run records which |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Gemini model for the judge. Rate limits and overload (429/5xx) are retried with backoff; if a model stays overloaded, pick another one here |
| `OLLAMA_MODEL` / `EMBED_MODEL` | `mistral:7b-instruct` / `nomic-embed-text` | Local models |
| `OLLAMA_NUM_CTX` | `8192` | Context window passed to Ollama (its default is too small for agent prompts) |
| `MAX_CORRECTIONS` | `2` | Validation retries before unsupported claims are removed |
| `ARTIFACT_CACHE_ENABLED`, `ARTIFACT_SIM_THRESHOLD`, `ARTIFACT_TTL_HOURS` | `true`, `0.92`, `168` | Artifact cache |
| `RETRIEVAL_K` | `6` | Chunks retrieved before the Researcher starts |
| `WEB_SEARCH_ENABLED` | `false` | Give the Researcher a DuckDuckGo `web_search` tool (sends its queries to DuckDuckGo) |
| `MAX_CONCURRENT_RUNS`, `MAX_QUEUED_RUNS` | `1`, `20` | Runs executed at once, and how many more may wait (after that, `POST /runs` answers 429) |
| `ALLOWED_HOSTS`, `CORS_ORIGINS` | `["localhost", "127.0.0.1", "::1"]`, `["http://localhost:5173"]` | Host names the API answers to, and other web origins that may use it |

## Security and privacy

- **There is no login.** Docker Compose publishes everything on `127.0.0.1` only. To reach it from other devices, put a reverse proxy with authentication and HTTPS in front, and set `ALLOWED_HOSTS` and `CORS_ORIGINS`. Don't just publish the ports.
- **Other websites are refused.** The API checks `Host` and `Origin`, so a page open in your browser can't upload documents, start runs or read them. Ollama's own port has only Ollama's checks; remove its `ports` entry if you don't need it.
- **With `GEMINI_API_KEY` set, text goes to Google.** The judge gets your question, the claims and the document snippets they cite. Check Google's terms for your plan before you upload anything private, since free-tier data may be used by Google. Without a key, judging stays on this machine.
- **With `WEB_SEARCH_ENABLED`, search queries go to DuckDuckGo.** They're limited to 120 characters and 3 per run, because a malicious document could try to put private text into one.
- **Documents can try to steer the agents.** Their text is marked as data, and invisible characters and fake evidence IDs are removed. That makes prompt injection harder but can't rule it out, so read the cited sources before relying on a report.
- **The containers are locked down.** The dashboard sends a strict Content-Security-Policy and other security headers. The API runs without root or Linux capabilities, and the API and dashboard have memory and process limits. Failed runs show a one-line error; the details are in the server log.
- **Uploads are limited:** 20 MB, 1,000 PDF pages, 4 million characters, 5,000 chunks. PDFs are parsed in a separate process that is stopped after 30 seconds.

## Development

```bash
uv sync                                                  # Python 3.12 env with pinned deps
uv run ruff check . && uv run ruff format --check . && uv run pytest
uv run uvicorn agentflow.api.app:app --reload            # API on :8000 (needs Ollama on :11434)
cd frontend && npm install && npm run dev                # dashboard on :5173, proxies /api to :8000
```

The tests never touch the network: they use a scripted `FakeLLM`, a hashing embedder and an in-memory Chroma. They run the real CrewAI and AutoGen pipelines on all three engine combinations. CI runs ruff, pytest, the frontend lint, build and tests, and the Docker image builds.

Run the evaluation against a running stack:

```bash
uv run python -m eval.run --limit 3
```

## Project layout

```
agentflow/
  agents/          YAML agent definitions (researcher, analyzer, validator, reporter, manager) + loader
  orchestration/   Orchestrator interface, CrewAI and AutoGen engines, evidence registry, run manager
  memory/          ChromaDB memory bus, ingestion, artifact cache
  validation/      draft parsing (LangChain), claim judge, correction loop
  llm/             Ollama, Gemini and fake clients, token accounting, LangChain adapter
  tools/           search_documents, web_search
  api/             FastAPI app, routes, WebSocket
  storage/         SQLite run store (SQLAlchemy)
  events.py        event schema and EventBus
frontend/          React + Vite + TypeScript + Tailwind + React Flow
eval/              evaluation documents, 30 questions and the runner
tests/             unit and integration tests
```

## Known limitations

- **Mistral-7B is a weak manager.** In hierarchical mode it often answers tasks itself instead of delegating, even when sent back. The run still finishes, and the `manager_answered_directly` metric reports it.
- **Mistral-7B is a lenient judge.** Without a Gemini key it marks some placeholder or loosely supported claims as supported. Obvious cases (no valid citation, copied format examples) are caught deterministically, but Gemini is the intended judge.
- **CPU inference is slow.** A run takes about 2–13 minutes on CPU. With an NVIDIA GPU, add `docker-compose.gpu.yml` (see Quick start).
- **Memory is tight at 16 GB of RAM.** Ollama was killed once during the evaluation when the machine ran out.
- **Gemini's free tier is too small for the evaluation.** Its limit was 20 requests per day for `gemini-3.6-flash`, which ran out partway through 3 questions.
- **The summary and recommendation aren't judged.** They're written only from validated claims, but only the claims themselves are checked against the evidence.
- **The eval corpus is small.** It's a handful of short reference notes written for this project, not published papers. Swap in your own documents in `eval/documents/`.
- **Changing models needs a fresh store.** Switching the embedding model requires clearing the Chroma volume, because vector sizes differ between models.
