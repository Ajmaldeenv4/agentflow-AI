# AgentFlow AI: Build Spec

> **How to use this file:** Start a new Claude Code session in an empty repo named `agentflow-ai`, attach this file, and say:
> *"Read agentflow-ai.md. Enter plan mode, propose a plan for Phase 0 and Phase 1, then build phase by phase. After each phase, run the tests, commit, and stop so I can review."*
>
> Build one phase at a time and don't skip the acceptance criteria. Each phase should end working, tested and committed.

---

## 1. What we are building

**AgentFlow AI** is a multi-agent research and reasoning framework. A user asks a question, for example *"Compare the battery chemistries used in EVs in 2025 and recommend one for a budget scooter"*. Four specialised agents then work together to answer it:

| Agent | Job |
|---|---|
| **Researcher** | Gathers evidence from uploaded documents and, optionally, the web. Stores each finding with its source. |
| **Analyzer** | Reasons over the evidence: compares options, finds patterns, drafts conclusions. |
| **Validator** | Checks each claim in the draft against the stored evidence. Flags unsupported claims (hallucinations) and sends the draft back with specific feedback. |
| **Reporter** | Writes the final structured report (Markdown + JSON), with a citation for every claim. |

The user watches the run live in a React dashboard: which agent is active, what it is doing, and how many tokens and seconds each step took.

### Resume claims this project must make true
The resume already says these things, so the build **must** deliver every one:
- A 4-agent pipeline (Researcher, Analyzer, Validator, Reporter) built with **AutoGen and CrewAI**, supporting **sequential and hierarchical** task delegation.
- Local LLM inference with **Ollama running Mistral-7B**.
- A **shared-memory bus on ChromaDB** that persists context across agent runs and **reduces redundant computation**.
- A **self-correcting feedback loop** that validates output with the **Gemini API** and **LangChain output parsers** to detect hallucinations.
- A **FastAPI + WebSocket** backend and a **React dashboard** for real-time visualization.

---

## 2. Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.11+ (backend), TypeScript (frontend) |
| Orchestration | **CrewAI** (`Process.sequential` and `Process.hierarchical`) **and** **AutoGen** (AgentChat `SelectorGroupChat` / `RoundRobinGroupChat`). Both sit behind one interface (see §4.1). |
| Local LLM | **Ollama** + `mistral:7b-instruct` |
| Validator LLM | **Google Gemini API** (`gemini-2.x-flash` or newer; check the current model names) |
| Parsing | **LangChain** `PydanticOutputParser` + `OutputFixingParser` |
| Vector memory | **ChromaDB** (persistent client, on disk), embeddings from `nomic-embed-text` via Ollama |
| API | **FastAPI**, Pydantic v2, WebSockets, Uvicorn |
| Storage of runs | SQLite via SQLAlchemy (run metadata, events, reports) |
| Frontend | **React** + Vite + TypeScript + Tailwind; React Flow for the agent graph |
| Testing | Pytest, pytest-asyncio, Vitest for the frontend |
| Packaging | `uv` for Python, Docker Compose for the whole stack |
| CI | GitHub Actions: ruff + pytest + frontend build |

> **Important for Claude:** AutoGen's API changed a lot between 0.2 and 0.4+ (`autogen-agentchat`, `autogen-ext`). CrewAI also changes often. **Before writing orchestration code, check the current docs for both libraries and pin exact versions in `pyproject.toml`.** Don't write from memory.

---

## 3. Architecture

```
            ┌───────────────────────── React dashboard ──────────────────────────┐
            │  question form · live agent graph · event timeline · final report   │
            └──────────────▲──────────────────────────────┬──────────────────────┘
                           │ WebSocket (events)            │ REST (start run, upload docs)
            ┌──────────────┴──────────────────────────────▼──────────────────────┐
            │                         FastAPI backend                             │
            │  /runs  /runs/{id}  /documents  /ws/runs/{id}  /health  /metrics    │
            └──────────────┬──────────────────────────────────────────────────────┘
                           │
                  ┌────────▼─────────┐        EventBus (asyncio pub/sub)
                  │  Orchestrator    │──────────────► WebSocket fan-out + SQLite log
                  │  interface       │
                  └──┬───────────┬───┘
          engine=crewai     engine=autogen
                  │               │
     ┌────────────▼───────────────▼─────────────┐
     │ Researcher → Analyzer → Validator ⇄ (retry) → Reporter │
     └────┬───────────────┬────────────┬──────────────────────┘
          │               │            │
   ┌──────▼─────┐   ┌─────▼──────┐  ┌──▼──────────┐
   │ Memory bus │   │ Ollama     │  │ Gemini API  │
   │ (ChromaDB) │   │ Mistral-7B │  │ (validator) │
   └────────────┘   └────────────┘  └─────────────┘
```

---

## 4. Core components (detailed requirements)

### 4.1 Orchestrator interface (`agentflow/orchestration/`)
- Define an abstract `Orchestrator` with `async run(task: RunRequest, events: EventBus) -> RunResult`.
- Write two implementations:
  - `CrewAIOrchestrator`: supports `mode="sequential"` (fixed order) and `mode="hierarchical"` (a manager agent delegates to the four workers).
  - `AutoGenOrchestrator`: a group chat with the same four agents, where a selector picks who speaks next and the run stops when the Reporter emits a final report.
- The engine and mode are chosen per run: `POST /runs {"question": ..., "engine": "crewai"|"autogen", "mode": "sequential"|"hierarchical"}`.
- Both implementations use **the same agent definitions** (role, goal and prompts in `agentflow/agents/*.yaml`) and the same tools, so they can be compared fairly.

### 4.2 Agents and tools (`agentflow/agents/`, `agentflow/tools/`)
- Load prompts from YAML, not hard-coded strings.
- Researcher tools: `search_documents(query)` (ChromaDB retrieval over uploaded files), and an optional `web_search(query)` (DuckDuckGo) that can be switched off for offline runs.
- Every finding is stored as an **Evidence** record: `{id, run_id, claim, source, snippet, agent, created_at}`.
- The Analyzer and Reporter may only cite Evidence IDs.

### 4.3 Shared memory bus (`agentflow/memory/`)
- Use ChromaDB with three collections:
  - `documents` (chunks of uploaded files)
  - `evidence` (findings per run)
  - `artifacts` (intermediate outputs, keyed by a hash of agent + normalized sub-task)
- **Reuse across runs:** before an agent runs a sub-task, look up `artifacts`. If a semantically matching artifact exists (cosine similarity ≥ a configurable threshold, default 0.92) and is newer than a TTL, reuse it instead of calling the LLM again. Emit a `memory_hit` event when this happens.
- Track `llm_calls`, `tokens_in`, `tokens_out`, `memory_hits` and `seconds` per run.

### 4.4 Self-correcting validation loop (`agentflow/validation/`)
- The Analyzer's draft must parse into a Pydantic `Draft` model: a list of `Claim{text, evidence_ids[]}`. Use LangChain `PydanticOutputParser`. On a parse failure, use `OutputFixingParser` once, then fail clearly.
- The Validator sends each claim plus its cited evidence snippets to **Gemini** and asks for a JSON verdict per claim: `supported | unsupported | contradicted`, with a reason.
- If any claim is not `supported`, send structured feedback to the Analyzer and retry, up to `max_corrections` (default 2). Emit a `correction` event each time.
- Claims that are still unsupported after the retries are **removed** from the final report and listed under "Removed claims".
- If no Gemini key is set, fall back to using Mistral as the judge and record that in the run metadata.

### 4.5 Backend API (`agentflow/api/`)
| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents` | Upload PDF, Markdown or TXT; chunk and embed into ChromaDB |
| `POST` | `/runs` | Start a run; returns `run_id` |
| `GET` | `/runs/{id}` | Status, metrics and the final report |
| `GET` | `/runs` | Recent runs |
| `WS` | `/ws/runs/{id}` | Live event stream |
| `GET` | `/health` | Ollama, Gemini and Chroma status |

Event types: `run_started`, `agent_started`, `tool_called`, `memory_hit`, `llm_call`, `claim_flagged`, `correction`, `agent_finished`, `run_finished`, `error`. Each event carries `ts`, `agent`, `payload`, `tokens`, `latency_ms`.

### 4.6 React dashboard (`frontend/`)
- **New run page:** question box, engine and mode pickers, document upload.
- **Live run page:**
  - an agent graph (React Flow) with the active agent highlighted
  - a scrolling event timeline
  - live counters for tokens, LLM calls, memory hits and corrections
- **Report page:** the final report with clickable citations that show the source snippet, plus a "Removed claims" section.
- **Runs list:** a table of past runs with metrics.

---

## 5. Repository layout

```
agentflow-ai/
├── agentflow/
│   ├── agents/          # YAML agent definitions + loader
│   ├── orchestration/   # base.py, crewai_engine.py, autogen_engine.py
│   ├── memory/          # chroma bus, artifact cache
│   ├── validation/      # parsers, gemini judge, correction loop
│   ├── tools/           # search_documents, web_search
│   ├── llm/             # ollama + gemini clients, token accounting
│   ├── api/             # FastAPI app, routes, websocket, schemas
│   ├── events.py        # EventBus
│   └── config.py        # pydantic-settings
├── frontend/            # React + Vite + TS
├── eval/                # evaluation set + runner (see §7)
├── tests/
├── docker-compose.yml   # api, frontend, ollama, chroma volume
├── .env.example         # GEMINI_API_KEY=, OLLAMA_BASE_URL=, ...
├── pyproject.toml / uv.lock
└── README.md
```

---

## 6. Build phases

**Phase 0: Skeleton.** Set up uv, ruff, pytest, the FastAPI `/health` endpoint, the Vite app and CI workflow, and `.env.example`.
*Done when:* CI is green and `docker compose up` serves `/health`.

**Phase 1: LLM clients and memory.** Add the Ollama and Gemini clients with token accounting, the ChromaDB bus, and document upload with chunking.
*Done when:* you can upload a PDF and `search_documents` returns relevant chunks. Tests use a **fake LLM and an in-memory Chroma**.

**Phase 2: CrewAI engine (sequential).** Wire up the four agents and tools, store Evidence, and have the Reporter output Markdown + JSON.
*Done when:* one end-to-end run works locally with Mistral.

**Phase 3: Validation loop.** Add the Pydantic draft parsing, Gemini judge, correction retries and removed-claims list.
*Done when:* a test with a planted false claim shows it being flagged and removed.

**Phase 4: Hierarchical mode + AutoGen engine.** Add the manager agent for hierarchical mode and an AutoGen group-chat engine behind the same interface.
*Done when:* the same question runs on all three combinations (crewai/sequential, crewai/hierarchical, autogen).

**Phase 5: Artifact cache.** Add similarity lookup, TTL and `memory_hit` events.
*Done when:* re-running a similar question shows memory hits and fewer LLM calls.

**Phase 6: Events + dashboard.** Add the EventBus, WebSocket streaming, and all four React pages.
*Done when:* you can watch a run live in the browser.

**Phase 7: Evaluation, Docker, README.** Run the eval suite (§7), finish Docker Compose, and write the README with architecture diagram, screenshots, a demo GIF and the measured results table.

---

## 7. Measure it (this gives the resume its numbers)

Create `eval/questions.jsonl` with about 30 questions over a fixed document set, for example 10 public PDFs on one topic. `python -m eval.run` must output a table like this:

| Metric | Without validation | With validation loop |
|---|---|---|
| Unsupported-claim rate (judged by Gemini) | ? | ? |
| Avg corrections per run | – | ? |
| Avg LLM calls per run | ? | ? |
| Avg run time (s) | ? | ? |

| Metric | First run | Repeat / similar question |
|---|---|---|
| LLM calls | ? | ? |
| Tokens | ? | ? |
| Memory hits | 0 | ? |

Also compare the three engine/mode combinations on the same questions.

Once these numbers exist, the resume bullets become, for example: *"cut unsupported claims from X% to Y%"* and *"memory reuse cut LLM calls by Z% on repeat queries"*.

---

## 8. Quality bar
- Every module has unit tests, and LLM calls are faked in tests (no network in CI).
- Add at least one integration test that runs the full pipeline with the fake LLM.
- Use type hints throughout and run `ruff check` + `ruff format` in CI.
- Never commit secrets: read keys from `.env` only, and keep `.env` in `.gitignore`.
- Include a README with setup in under 5 commands, an architecture diagram, screenshots or a GIF, the results tables and known limitations.
