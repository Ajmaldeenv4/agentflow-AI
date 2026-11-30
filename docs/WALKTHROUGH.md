# AgentFlow AI walkthrough

What each part of the project does, how a question becomes a cited report, why each tool was picked over the alternatives, and how to run, test and change it. For the short version, see the [README](../README.md).

## Contents

1. [What it is](#1-what-it-is)
2. [Run it](#2-run-it)
3. [Architecture](#3-architecture)
4. [The agents](#4-the-agents)
5. [One run, step by step](#5-one-run-step-by-step)
6. [Three engines](#6-three-engines)
7. [Models](#7-models)
8. [Memory and the cache](#8-memory-and-the-cache)
9. [Storage and live events](#9-storage-and-live-events)
10. [The API](#10-the-api)
11. [The dashboard](#11-the-dashboard)
12. [Security and privacy](#12-security-and-privacy)
13. [Configuration](#13-configuration)
14. [Tests and CI](#14-tests-and-ci)
15. [The evaluation](#15-the-evaluation)
16. [Why these choices](#16-why-these-choices)
17. [Where the code lives](#17-where-the-code-lives)
18. [Known limitations](#18-known-limitations)
19. [Troubleshooting](#19-troubleshooting)
20. [How it was built](#20-how-it-was-built)

## 1. What it is

AgentFlow answers a question from documents you upload, using four AI agents that each do one job. A **Researcher** collects evidence, an **Analyzer** drafts claims that cite that evidence, a **Validator** checks every claim against the passage it cites, and a **Reporter** writes the final report. A claim that the evidence doesn't support is sent back for correction, and removed if it still fails.

Everything runs on your machine: the agents use **Mistral-7B** through **Ollama**, documents live in **ChromaDB**, and runs are recorded in **SQLite**. Only the optional claim judge, **Gemini**, is a cloud service. A **React dashboard** shows each run live: which agent is working, every model call, the token count, and the finished report with clickable citations.

The same four agents can be coordinated three ways, so you can compare orchestration styles on equal terms: CrewAI in sequence, CrewAI with a Manager agent that delegates, and AutoGen's group chat.

> **The core idea.** Small local models make things up. Instead of trusting the model, AgentFlow makes every claim point at a numbered source (`E1`, `E2`, …), then has a second model check each claim against exactly that source. A claim with no valid source, or one its source doesn't support, can't reach the report.

## 2. Run it

### What you need

- **Docker Desktop** (on Windows, with the WSL2 backend). The first start downloads Mistral-7B and the embedding model, about 4.4 GB.
- About **16 GB of RAM**. Ollama was killed once during the evaluation on a 16 GB machine, so close heavy apps during long runs.
- Optional: an **NVIDIA GPU**. On an RTX 4070 laptop GPU a run takes 15–30 seconds instead of 2–13 minutes on the CPU.
- Optional: a **Gemini API key** from [aistudio.google.com/apikey](https://aistudio.google.com/apikey), so Gemini judges claims instead of Mistral.

### Start it

```bash
git clone https://github.com/Ajmaldeenv4/agentflow-AI.git
cd agentflow-AI
cp .env.example .env            # optional: add GEMINI_API_KEY=...
docker compose up --build
```

With an NVIDIA GPU, start it with the GPU file added instead:

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Then open <http://localhost:5173>, upload a few PDF, Markdown or text files, type a question and pick an engine. The API, with interactive documentation, is at <http://localhost:8000/docs>.

Docker Compose starts four services in order: `ollama`, then the one-shot `ollama-pull` that downloads the two models once, then `api` once Ollama is healthy, then `frontend` once the API is healthy. Data survives restarts in two volumes: `ollama_models` for the models and `agentflow_data` for ChromaDB and the SQLite database.

### Develop without Docker

```bash
uv sync                                         # Python 3.12 with the pinned packages
uv run ruff check . && uv run ruff format --check . && uv run pytest
uv run uvicorn agentflow.api.app:app --reload   # API on :8000, needs Ollama on :11434
cd frontend && npm install && npm run dev       # dashboard on :5173, forwards /api to :8000
```

Ollama still has to be running. The simplest way is to start only that container with `docker compose up ollama ollama-pull`.

## 3. Architecture

The browser talks to nginx, which serves the dashboard and forwards everything under `/api` to FastAPI. FastAPI hands a run to one of three orchestration engines. All three use the same agent definitions, the same tools, the same judge and the same metrics. Every event a run produces is stored first and then streamed to the browser over a WebSocket.

```mermaid
flowchart TB
  B["Browser<br/>React dashboard"] -->|"/ and /api"| N["nginx<br/>static files + proxy"]
  N -->|"/api/* (prefix removed)"| A["FastAPI<br/>RequestGuard → routes"]
  A --> RM["RunManager<br/>queue, 1 run at a time"]
  RM --> E1["CrewAI sequential"]
  RM --> E2["CrewAI hierarchical"]
  RM --> E3["AutoGen group chat"]
  E1 & E2 & E3 --> AG["Researcher · Analyzer · Validator · Reporter<br/>agents/*.yaml"]
  AG --> O["Ollama<br/>Mistral-7B + nomic-embed-text"]
  AG --> M[("ChromaDB<br/>documents · evidence · artifacts")]
  AG -->|"claims + cited snippets"| G["Gemini judge<br/>(or Mistral)"]
  RM --> EB["EventBus<br/>store, then fan out"]
  EB --> DB[("SQLite<br/>runs · events · evidence")]
  EB -->|WebSocket| B
```

Inside the Python code, every model sits behind one small interface, `LLMClient.complete(messages)`, which returns the text plus token counts and latency. Thin adapters translate that one interface into what CrewAI, AutoGen and LangChain each expect. That's why the same token accounting, artifact cache and fake test model work across all three engines.

## 4. The agents

Each agent is a YAML file in `agentflow/agents/` with a role, a goal, a backstory, an iteration limit and its task text. The loader fills placeholders like `{question}` and `{evidence}`, and refuses a definition whose placeholders are missing, so a typo fails at startup instead of mid-run.

| Agent | Job | Returns |
|---|---|---|
| Researcher | Writes one short factual finding per useful source. Can call `search_documents`, and `web_search` if enabled, up to 4 steps. | `{"findings": [{"evidence_id", "claim"}]}` |
| Analyzer | Compares the options and drafts one-sentence claims, each citing evidence IDs, plus a recommendation. | `{"claims": [{"text", "evidence_ids"}], "recommendation"}` |
| Validator | Asks the judge whether each claim is supported, unsupported or contradicted by the snippets it cites. | `{"verdicts": [{"claim_index", "verdict", "reason"}]}` |
| Reporter | Writes only the title, summary and recommendation. The claims are copied from the validated draft, so a removed claim can't come back. | `{"title", "summary", "recommendation"}` |
| Manager | Only in hierarchical mode: hands each task to the right worker and passes their answer on unchanged. | The worker's JSON, copied |

> **Why YAML files.** The spec required that both frameworks use the same agent definitions, so the comparison is fair. Keeping prompts as data outside the code means CrewAI and AutoGen read the exact same text, and you can tune a prompt without touching Python.

## 5. One run, step by step

1. **You start a run.** `POST /runs` with the question, the engine and mode, and whether to use validation and the cache. The run is stored as *queued* and you get its ID back at once. Runs execute one at a time; up to 20 more can wait, after which the API answers `429`.
2. **Retrieval.** The question is embedded with `nomic-embed-text`, and the 6 closest document chunks come back from ChromaDB. Each gets an evidence ID, `E1` to `E6`, which stays fixed for the whole run.
3. **Researcher.** Sees the numbered sources, marked as quoted data rather than instructions, and the line "Valid evidence IDs: E1, …, E6. Do not cite any other ID." That line was added after Mistral cited an `E4` that didn't exist. The Researcher may search for more, and new results get the next IDs.
4. **Analyzer and parsing.** The draft is parsed with LangChain's `PydanticOutputParser`. If the JSON is broken, `OutputFixingParser` asks the model once to repair it; if that fails too, the run reports a clear parse error.
5. **Validation.** Two kinds of claims are marked unsupported without asking any model: claims that cite no known evidence ID, and placeholder text copied from the format example. Every other claim goes to the judge with the exact snippets it cites. If any claim isn't supported, the Analyzer gets specific feedback and tries again, up to `MAX_CORRECTIONS` (2) times. Claims still unsupported after that are removed and listed separately.
6. **Reporter.** Writes the prose around the validated claims. The final report exists as JSON and as Markdown, with a Sources list quoting each cited passage.
7. **Events throughout.** Every step emits an event: `run_started`, `agent_started`, `tool_called`, `llm_call`, `memory_hit`, `claim_flagged`, `correction`, `agent_finished`, `run_finished` or `error`. The dashboard draws the live graph and timeline from these.

```mermaid
sequenceDiagram
  participant R as Researcher
  participant A as Analyzer
  participant V as Validator
  participant J as Judge (Gemini or Mistral)
  participant P as Reporter
  R->>A: findings citing E1..En
  A->>V: draft claims + evidence IDs
  V->>J: each claim with its cited snippets
  J-->>V: supported / unsupported / contradicted
  alt a claim is not supported (max 2 rounds)
    V-->>A: feedback naming the claim and why
    A->>V: corrected draft
  end
  V->>P: validated claims (failures listed as removed)
  P-->>P: title, summary, recommendation
```

## 6. Three engines

| Engine / mode | How the agents are coordinated | Measured on GPU |
|---|---|---|
| `crewai` / `sequential` (default) | One CrewAI crew with `Process.sequential`: Researcher, then Analyzer, then Reporter. The Validator runs as the Analyzer task's *guardrail*, so a rejected draft goes straight back to the Analyzer. | 3/3 ok · 21 s |
| `crewai` / `hierarchical` | `Process.hierarchical` with a Manager agent that delegates each task. If the Manager answers a task itself, it's sent back once; anything it still answers itself is counted as `manager_answered_directly`. | 1/3 ok · 126 s |
| `autogen` / `sequential` | An AutoGen AgentChat `SelectorGroupChat`. A candidate function lets only the next agent in the workflow speak: after `REVISE` the Analyzer, after `APPROVED` the Reporter. The chat ends when the Reporter speaks, or at a message limit. | 3/3 ok · 16 s |

### How the frameworks reach the models

- **CrewAI:** a custom `BaseLLM` adapter. CrewAI calls models synchronously in a worker thread, so the adapter hands each call back to the main event loop and waits for the answer.
- **AutoGen:** a custom `ChatCompletionClient`, with the Researcher and Validator as custom agents.
- **LangChain:** a small chat-model adapter, used only by `OutputFixingParser`.
- **Tool use:** agents use a plain-text ReAct format (Thought, Action, Action Input, Final Answer) instead of native function calling, because Mistral-7B followed that format reliably in testing. Small fixes handle its habits, such as echoing CrewAI's tool reminder, whose sample "Final Answer" line used to win the parse.

> **Why two frameworks.** The spec asked for both, so the project could measure how orchestration style affects results. The finding so far: with a 7B model, a Manager agent mostly gets in the way. It often answers tasks itself instead of delegating, which is slower and fails more often.

## 7. Models

| Job | Model | Why |
|---|---|---|
| All four agents | `mistral:7b-instruct` via Ollama | Required by the spec. Runs locally, so documents stay on your machine and runs cost nothing. |
| Embeddings | `nomic-embed-text` via Ollama | Small and good at retrieval, served by the same Ollama as Mistral. |
| Claim judge | Gemini (`GEMINI_MODEL`), falling back to Mistral | A different, stronger model checks the claims, so the system isn't grading its own work. Each run records which judge it used. |

- **Context window:** `OLLAMA_NUM_CTX=8192` is sent with every call. Ollama's default is smaller and cuts long prompts silently, which once dropped evidence from agent prompts without any error.
- **Gemini retries:** rate limits and overload (429, 500, 503, 504) are retried with growing waits, and a short wait Gemini asks for is respected. If Gemini says to come back much later, as with a used-up daily quota, the call fails at once instead of wasting a minute. Bad keys and bad requests are never retried.
- **The free tier is small:** 20 requests per day per model was measured on `gemini-3.6-flash`, too few for even a 3-question evaluation. The newest models also returned "high demand" errors, so `GEMINI_MODEL` can point at an older model that's less busy.

## 8. Memory and the cache

### The memory bus

ChromaDB holds three collections, all using cosine similarity:

- **documents**: uploaded files, split into about 1,000-character chunks with 150 characters of overlap. Chunk IDs come from a hash of the file's content, so uploading the same file twice stores nothing new.
- **evidence**: every finding with its source passage. Each is stored under its run, as in `run-id:E1`, so runs don't overwrite each other.
- **artifacts**: the cache of earlier model answers, described next.

### The artifact cache

Before any model call, AgentFlow checks whether the same piece of work was done before. A *sub-task* is the full prompt with the question masked out. An earlier answer is reused when the sub-task matches exactly, and the question is the same or at least 0.92 similar, and the answer is newer than 168 hours. A reuse emits `memory_hit` instead of `llm_call`.

> **Why the cache is safe.** Evidence IDs only mean something for the exact list of sources a prompt showed. Because the rest of the prompt must match exactly, an old answer is never reused with a different evidence list. When a reworded question reuses an answer that quotes the old question, as a Manager's delegation message does, the new question is swapped in.

In the evaluation, a repeated question needed 0 model calls instead of 5.3, and finished in about 1 second instead of 53. Two of three reworded questions were also served entirely from the cache. Clear the cache with `DELETE /memory/artifacts`, for example before measuring a cold run.

## 9. Storage and live events

- **SQLite** via SQLAlchemy stores runs (with metrics, report, judge and error), every event, and evidence. Small migrations add new columns to an older database automatically.
- The database calls run in worker threads behind one lock, because in-memory SQLite shares one connection across threads, and without the lock a reader could see a half-written run.
- The **EventBus** stores each event first, which gives it a sequence number, and only then hands it to anyone watching.
- The **WebSocket** `/ws/runs/{id}` subscribes before it replays the stored events, then streams new ones and skips any it already sent by sequence number. So a viewer who joins mid-run never misses or duplicates an event.
- The socket also notices when the browser leaves and drops its subscription, even while the run is quiet.
- A crashed run sends its `error` and `run_finished` events before its status changes, so the dashboard always learns that a run is over.

> **Why a WebSocket.** The spec called for live streaming. Server-sent events would also have worked one way, and polling would have been simpler, but polling either lags or floods the API. Storing every event also means a finished run can be replayed exactly, which the dashboard's timeline uses.

## 10. The API

| Method | Path | What it does |
|---|---|---|
| POST | `/documents` | Upload a PDF, Markdown or text file (max 20 MB). It's chunked and embedded into ChromaDB. |
| GET | `/documents/search?q=…&k=5` | Search the uploaded chunks. |
| POST | `/runs` | Start a run: `{"question", "engine", "mode", "validation", "use_cache"}`. Returns `run_id`. |
| GET | `/runs` | Recent runs with their metrics. |
| GET | `/runs/{id}` | Status, metrics, evidence, and the report as JSON and Markdown. |
| GET | `/runs/{id}/events` | Every event of a run. |
| WS | `/ws/runs/{id}` | Live events: stored ones first, then new ones. |
| DELETE | `/memory/artifacts` | Clear the artifact cache. |
| GET | `/health` | Ollama (and whether both models are pulled), Gemini key, ChromaDB. |

Behind nginx the same paths sit under `/api`, for example `/api/runs`. That prefix exists because the dashboard has its own page at `/runs`, which collided with the API path when both were served from one address.

## 11. The dashboard

| Page | Address | What you see |
|---|---|---|
| New run | `/` | Question box, engine picker, validation and cache switches, document upload. |
| Live run | `/runs/{id}` | Agent graph with the active agent highlighted, counters for tokens, calls, memory hits and corrections, and a timeline of every event. |
| Report | `/runs/{id}/report` | Title, summary, claims with clickable citations that open the exact source passage, the recommendation, and the removed claims. |
| Runs | `/runs` | Every run with engine, status, calls, tokens, memory hits, corrections and duration. |

It's built with React 19, TypeScript and Vite, styled with Tailwind, with React Flow (`@xyflow/react`) drawing the agent graph. A small reducer folds incoming events into counters and agent state, and ignores replayed duplicates by sequence number.

## 12. Security and privacy

A security audit on 25 November 2026 found the app open to the network without a login, open to other websites, and easy to overload. Two PRs fixed what it found.

| Risk | Protection |
|---|---|
| Anyone on the network | All ports are published on `127.0.0.1` only. There's no login, so put an authenticating reverse proxy in front before sharing it. |
| Other websites in your browser | `RequestGuard` refuses unknown `Host` names (DNS rebinding), and writes and WebSockets from other origins. CORS alone doesn't block those. |
| Oversized or endless work | Bodies are refused by their declared size before being read. The run queue, simultaneous uploads and connections are capped, and embeddings are sent in batches of 64. |
| Malicious PDFs | Parsed in a separate process with a 30-second limit, a 1 GB memory cap on Linux, and no API key in its environment. Limits of 1,000 pages, 4 million characters and 5,000 chunks. |
| Instructions hidden in documents | Document text is labelled as data, invisible characters and fake evidence IDs are removed, and snippets are escaped for the judge. Web searches are capped at 120 characters and 3 per run. |
| Leaky errors and weak containers | Failed runs show one line, never a traceback. The dashboard sends a strict Content-Security-Policy. The API container runs without root or Linux capabilities, with memory and process limits. |

> **Still true.** Prompt injection is harder but not impossible, so read the cited sources before relying on a report. With a Gemini key set, your question, the claims and the cited snippets go to Google, and free-tier data may be used by Google. ChromaDB 1.5.9 has published advisories without a fix yet; they concern Chroma's server mode, which this app doesn't use.

## 13. Configuration

Set these in `.env`, starting from `.env.example`. Never commit `.env`; it's ignored by git and left out of the Docker images.

| Variable | Default | What it controls |
|---|---|---|
| `GEMINI_API_KEY` | empty | Judge with Gemini. Without it, Mistral judges. |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Which Gemini model judges. Switch to a less busy one if it keeps answering 503. |
| `OLLAMA_MODEL`, `EMBED_MODEL` | `mistral:7b-instruct`, `nomic-embed-text` | Local models. Changing the embedding model needs a fresh ChromaDB volume, because vector sizes differ. |
| `OLLAMA_NUM_CTX` | 8192 | Context window sent to Ollama. |
| `MAX_CORRECTIONS` | 2 | Correction rounds before unsupported claims are removed. |
| `ARTIFACT_CACHE_ENABLED`, `ARTIFACT_SIM_THRESHOLD`, `ARTIFACT_TTL_HOURS` | true, 0.92, 168 | The artifact cache. |
| `RETRIEVAL_K` | 6 | Chunks retrieved before the Researcher starts. |
| `MAX_CONCURRENT_RUNS`, `MAX_QUEUED_RUNS` | 1, 20 | Runs at once, and how many may wait. |
| `WEB_SEARCH_ENABLED` | false | Give the Researcher a DuckDuckGo search tool. Its queries go to DuckDuckGo. |
| `ALLOWED_HOSTS`, `CORS_ORIGINS` | localhost names, `http://localhost:5173` | Host names the API answers to, and other web origins that may use it. |

## 14. Tests and CI

- **277 backend tests** (plus 1 that only runs on Linux) and **5 dashboard tests**. None touch the network: a scripted `FakeLLM` plays every agent and the judge, a hashing embedder stands in for Ollama, and ChromaDB runs in memory.
- They run the *real* CrewAI and AutoGen pipelines on all three engine combinations, including a planted false claim that must be flagged, corrected and kept out of the report.
- For the security tests, each protection was switched off in turn to confirm a test fails without it.
- **CI** on every pull request runs ruff and pytest, the dashboard's lint, build and tests, and the Docker image builds. The actions are pinned to exact commits.
- **Dependabot** proposes updates weekly for Python, npm, GitHub Actions and Docker images.

```bash
uv run pytest -q                      # backend
cd frontend && npm test -- --run      # dashboard
```

> **Why fakes instead of real models in tests.** Real models are slow and give different answers each time, so tests would be flaky and CI would need a GPU. The fake model follows a script, which makes failures reproducible and lets a test plant exactly the bad claim the validation loop must catch. Real-model behaviour is checked separately, with live runs and the evaluation.

## 15. The evaluation

`eval/` holds eight short reference notes on battery chemistries for e-scooters and cars, written for this project, and 30 questions, each with a reworded version. The runner measures three things: validation on vs off, first vs repeated vs reworded question, and the three engines. An independent judge pass then scores every final claim.

```bash
uv run python -m eval.run --limit 3    # with the stack running; writes eval/results/
```

| Measured 23 Nov 2026 · 3 questions · RTX 4070 | Result |
|---|---|
| Runs succeeded | 19 of 21 |
| Unsupported claims, validation off vs on | 17% (1/6) vs 0% (0/7) |
| Repeated question | 0 model calls, ~1 s (first run: 5.3 calls, 53 s) |
| Reworded question | 2 of 3 fully cached |

> **Read these as a smoke test.** Mistral judged both inside the loop and for the scores, and the loop corrected nothing in the compared runs, so the 17% vs 0% difference doesn't show the loop helps. A partial run judged by Gemini went slightly the other way. The prompts have changed since. A meaningful result needs more questions and Gemini as an independent judge, which needs billing on the API key.

## 16. Why these choices

Some choices came from the spec: Mistral-7B, CrewAI and AutoGen, ChromaDB, Gemini as judge, FastAPI with WebSockets, and React. Each row says what else was possible and why this won.

| Choice | Instead of | Why |
|---|---|---|
| Ollama in Docker | Native Ollama, llama.cpp, vLLM | One command starts everything, with the models kept in a volume. vLLM needs a large GPU; llama.cpp alone has no model management. Native Ollama would also work, and would use the GPU without the extra Compose file. |
| Mistral-7B | Larger or newer models | Spec requirement. It fits in 8 GB of GPU memory and runs on a laptop CPU. |
| A separate judge model | Mistral checking itself | A model tends to approve its own mistakes. Mistral is the fallback, and every run records which judge it had. |
| Text ReAct tool use | Native function calling | Mistral-7B's function calls through these frameworks were unreliable; the text format worked in real runs. |
| Retrieve first, then let agents search | Agents decide everything | Small models skip tool calls. Retrieving before the Researcher starts guarantees evidence even if it never searches. |
| One `LLMClient` interface | Each framework's own model clients | Same token counts, cache and test fake everywhere, so engines compare fairly. |
| ChromaDB embedded | FAISS, Qdrant, pgvector | Spec requirement. It runs inside the API process with metadata filters and no extra server. FAISS has no metadata store; Qdrant and pgvector need another service. |
| SQLite | PostgreSQL | One user, one machine, a few writes per second. A file needs no server. The store is written through SQLAlchemy, so moving to Postgres later is mostly a URL change. |
| FastAPI | Flask, Django | Spec requirement, and a good fit: async for long runs and WebSockets, Pydantic validation, and free interactive docs. |
| WebSocket with stored events | Polling, server-sent events | Live with no lag, and stored events make replay exact. |
| React, Vite, Tailwind | Next.js, plain CSS | A single-page dashboard needs no server rendering. Vite builds in under a second; Tailwind keeps styles next to the markup. |
| React Flow | Drawing the graph by hand | Handles layout, edges and highlighting of the agent graph with little code. |
| nginx in front | Serving files from FastAPI | Fast static files, one address for the dashboard and API, and one place for security headers. |
| uv with exact pins | pip, Poetry | Much faster installs, a lockfile, and it manages the Python version. Exact pins mean the same versions everywhere. |
| One PR per phase | One big PR | Each phase was reviewed and tested on its own, as the spec asked. |

## 17. Where the code lives

| Folder | What's in it |
|---|---|
| `agentflow/agents/` | The five YAML agent definitions, their loader, and the JSON shapes each agent returns. |
| `agentflow/orchestration/` | The shared engine interface, the CrewAI and AutoGen engines and their adapters, the evidence registry, report assembly, and the run manager. |
| `agentflow/validation/` | Draft parsing with LangChain, the claim judge, and the correction loop. |
| `agentflow/memory/` | The ChromaDB memory bus, document ingestion and the PDF worker, and the artifact cache. |
| `agentflow/llm/` | Ollama, Gemini and fake clients, token accounting, and the LangChain adapter. |
| `agentflow/api/` | The FastAPI app, the request guard, health checks and the routes. |
| `agentflow/storage/`, `agentflow/events.py` | The SQLite run store, and the event types and EventBus. |
| `agentflow/tools/` | `search_documents` and the optional `web_search`. |
| `frontend/` | The React dashboard, its nginx config and Dockerfile. |
| `eval/` | Reference documents, 30 questions, the runner and the latest results. |
| `tests/` | All backend tests. |

The two engine files are the largest, at about 440 and 410 lines; most other modules are under 300.

## 18. Known limitations

- **Mistral-7B is a weak Manager.** In hierarchical mode it often answers tasks itself instead of delegating, even when sent back.
- **Mistral-7B is a lenient judge.** It approves some loosely supported claims. The obvious cases are caught without it, but Gemini is the intended judge.
- **The summary and recommendation aren't judged.** They're written only from validated claims, but only the claims themselves are checked.
- **The evaluation is small** and uses notes written for this project, not published papers.
- **CPU runs are slow**, 2–13 minutes each.
- **No login.** It's built for one person on one machine.

## 19. Troubleshooting

| Symptom | Fix |
|---|---|
| "Cannot connect to the Docker daemon" or `dockerDesktopLinuxEngine` | Docker Desktop isn't running. Start it and wait until it says it's running. It doesn't always start after a reboot. |
| `/health` says a model is "not pulled" | The first pull is still running or failed. Run `docker compose up ollama-pull` and watch its output. |
| Gemini errors 503 "high demand" | Retried automatically. If it persists, set `GEMINI_MODEL` to another model and restart the API. |
| Gemini error 429 with "retry in 16h" | The daily free quota is used up. Wait, enable billing, or remove the key so Mistral judges. |
| "model runner has unexpectedly stopped" | Usually out of RAM. Close other apps, or give Docker more memory in its settings. |
| Runs are very slow | Ollama is on the CPU. Start with `docker-compose.gpu.yml` if you have an NVIDIA GPU. |
| "Host not allowed" or "Origin not allowed" | You opened it under another name or from another device. Add the name to `ALLOWED_HOSTS` or the origin to `CORS_ORIGINS`, and put a login in front first. |
| `POST /runs` answers 429 | 21 runs are already running or waiting. Wait, or raise `MAX_QUEUED_RUNS`. |

## 20. How it was built

The project was built in eight phases from a written spec, each one tested and merged as its own pull request, followed by results and security work.

| PR | What it added |
|---|---|
| #1 | Skeleton: uv, ruff, pytest, FastAPI `/health`, the Vite app, CI, Docker Compose. |
| #2 | Ollama, Gemini and fake clients, token accounting, the ChromaDB memory bus, document upload. |
| #3 | The CrewAI sequential engine, evidence IDs, cited reports, the run store and run API. |
| #4 | The self-correcting validation loop with LangChain parsing and the claim judge. |
| #5 | CrewAI hierarchical mode and the AutoGen engine. |
| #6 | The artifact cache. |
| #7 | The EventBus, WebSocket streaming and the React dashboard. |
| #8 | The evaluation runner, finished Docker setup and the README. |
| #9 | Measured results, GPU support and Gemini retries. |
| #10 | A fix for ChromaDB losing search indexes on Windows. |
| #11 | High and medium security fixes. |
| #12 | Low security fixes, per-run evidence, Dependabot. |

This walkthrough describes `main` as of 29 November 2026, including the dependency versions pinned there, such as CrewAI 1.15.41 and FastAPI 0.163.1.
