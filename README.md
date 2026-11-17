# AgentFlow AI

A multi-agent research and reasoning framework: four agents (Researcher, Analyzer, Validator and Reporter) answer a question from your documents, check every claim against stored evidence, and stream progress to a live React dashboard.

> Work in progress. See [agentflow-ai.md](agentflow-ai.md) for the full build spec.

## Quick start (development)

```bash
uv sync
uv run uvicorn agentflow.api.app:app --reload
```

Then open http://localhost:8000/health.
