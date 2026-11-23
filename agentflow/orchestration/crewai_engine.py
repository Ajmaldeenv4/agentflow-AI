"""CrewAI engine: Researcher → Analyzer → Validator → Reporter as one crew (spec §4.1).

Retrieval runs before the crew starts, so the Researcher always sees evidence even if Mistral
skips the tool. The Researcher can still call `search_documents` (and `web_search`) for more.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, TypeVar

from crewai import Agent, Crew, Process, Task
from crewai.tasks.task_output import TaskOutput
from pydantic import BaseModel

from agentflow.agents.loader import AgentSpec
from agentflow.agents.schemas import (
    Draft,
    OutputParseError,
    Report,
    ResearchOutput,
    parse_json_output,
)
from agentflow.events import Event, EventSink, EventType
from agentflow.llm.accounting import MeteredClient, RunMeter
from agentflow.llm.base import LLMClient, LLMResponse
from agentflow.memory.bus import MemoryBus
from agentflow.memory.models import Evidence, SearchHit
from agentflow.orchestration.base import Mode, Orchestrator, RunRequest, RunResult
from agentflow.orchestration.crewai_llm import CrewLLMAdapter, run_on_loop
from agentflow.orchestration.crewai_tools import SearchDocumentsTool, WebSearchTool
from agentflow.orchestration.evidence import EvidenceRegistry, format_sources
from agentflow.orchestration.report import finalize_report, render_markdown, report_from_draft

logger = logging.getLogger(__name__)

WebSearchFn = Callable[[str], Awaitable[list[SearchHit]]]
M = TypeVar("M", bound=BaseModel)

PIPELINE = ("researcher", "analyzer", "validator", "reporter")


class _Emitter:
    def __init__(self, run_id: str, sink: EventSink) -> None:
        self.run_id = run_id
        self.sink = sink

    async def __call__(
        self,
        event_type: EventType,
        *,
        agent: str | None = None,
        payload: dict[str, Any] | None = None,
        tokens: int = 0,
        latency_ms: float = 0.0,
    ) -> None:
        await self.sink.emit(
            Event(
                run_id=self.run_id,
                type=event_type,
                agent=agent,
                payload=payload or {},
                tokens=tokens,
                latency_ms=latency_ms,
            )
        )


class CrewAIOrchestrator(Orchestrator):
    def __init__(
        self,
        llm: LLMClient,
        bus: MemoryBus,
        specs: dict[str, AgentSpec],
        *,
        mode: Mode = "sequential",
        retrieval_k: int = 6,
        tool_k: int = 4,
        web_search: WebSearchFn | None = None,
        context_window: int = 8192,
    ) -> None:
        if mode != "sequential":
            raise ValueError("Hierarchical mode arrives in Phase 4")
        missing = [name for name in PIPELINE if name not in specs]
        if missing:
            raise ValueError(f"Missing agent definitions: {', '.join(missing)}")
        self.llm = llm
        self.bus = bus
        self.specs = specs
        self.mode = mode
        self.retrieval_k = retrieval_k
        self.tool_k = tool_k
        self.web_search = web_search
        self.context_window = context_window

    async def run(self, run_id: str, request: RunRequest, events: EventSink) -> RunResult:
        meter = RunMeter()
        registry = EvidenceRegistry(run_id)
        emit = _Emitter(run_id, events)
        await emit(
            EventType.RUN_STARTED,
            payload={"question": request.question, "engine": "crewai", "mode": self.mode},
        )
        try:
            registry.add_hits(await self.bus.search_documents(request.question, self.retrieval_k))
            tasks = self._build_tasks(
                request.question, registry, MeteredClient(self.llm, meter), emit
            )
            crew = Crew(
                agents=[task.agent for task in tasks.values() if task.agent is not None],
                tasks=list(tasks.values()),
                process=Process.sequential,
                verbose=False,
            )
            await asyncio.to_thread(crew.kickoff)
            result = self._result(run_id, request, registry, tasks, meter)
        except Exception as exc:
            logger.exception("Run %s failed", run_id)
            meter.stop()
            await emit(EventType.ERROR, payload={"message": f"{type(exc).__name__}: {exc}"})
            result = RunResult(
                run_id=run_id,
                status="failed",
                evidence=registry.evidence,
                metrics=meter.snapshot(),
                error=f"{type(exc).__name__}: {exc}",
            )
        await emit(
            EventType.RUN_FINISHED, payload={"status": result.status, "metrics": result.metrics}
        )
        return result

    def _build_tasks(
        self,
        question: str,
        registry: EvidenceRegistry,
        client: LLMClient,
        emit: _Emitter,
    ) -> dict[str, Task]:
        loop = asyncio.get_running_loop()
        role_to_name = {spec.role: name for name, spec in self.specs.items()}
        active: dict[str, str | None] = {"agent": None}

        async def on_llm_call(role: str | None, response: LLMResponse) -> None:
            agent = role_to_name.get(role or "", role)
            if agent != active["agent"]:
                active["agent"] = agent
                await emit(EventType.AGENT_STARTED, agent=agent)
            await emit(
                EventType.LLM_CALL,
                agent=agent,
                payload={
                    "model": response.model,
                    "tokens_in": response.tokens_in,
                    "tokens_out": response.tokens_out,
                },
                tokens=response.tokens_in + response.tokens_out,
                latency_ms=response.latency_ms,
            )

        async def search_documents(query: str) -> str:
            sources = registry.add_hits(await self.bus.search_documents(query, self.tool_k))
            await emit(
                EventType.TOOL_CALLED,
                agent="researcher",
                payload={
                    "tool": "search_documents",
                    "query": query,
                    "evidence_ids": [s.id for s in sources],
                },
            )
            return format_sources(sources) or "No matching documents found."

        async def web_search(query: str) -> str:
            assert self.web_search is not None
            sources = registry.add_hits(await self.web_search(query))
            await emit(
                EventType.TOOL_CALLED,
                agent="researcher",
                payload={
                    "tool": "web_search",
                    "query": query,
                    "evidence_ids": [s.id for s in sources],
                },
            )
            return format_sources(sources) or "No web results found."

        adapter = CrewLLMAdapter(
            client, loop, on_call=on_llm_call, context_window=self.context_window
        )
        tools: list[Any] = [SearchDocumentsTool(search_documents, loop)]
        if self.web_search is not None:
            tools.append(WebSearchTool(web_search, loop))

        def make_agent(name: str) -> Agent:
            spec = self.specs[name]
            return Agent(
                role=spec.role,
                goal=spec.goal,
                backstory=spec.backstory,
                llm=adapter,
                tools=tools if name == "researcher" else [],
                allow_delegation=False,
                max_iter=spec.max_iter,
                verbose=False,
            )

        def describe(name: str) -> str:
            evidence = registry.sources_text() if name == "researcher" else registry.evidence_text()
            return self.specs[name].task_description(question=question, evidence=evidence)

        def finished(name: str) -> Callable[[TaskOutput], None]:
            def callback(output: TaskOutput) -> None:
                run_on_loop(
                    emit(
                        EventType.AGENT_FINISHED,
                        agent=name,
                        payload={"output_preview": output.raw[:300]},
                    ),
                    loop,
                )

            return callback

        tasks: dict[str, Task] = {}

        def on_research_done(output: TaskOutput) -> None:
            evidence = self._record_findings(output.raw, registry)
            run_on_loop(self._store_evidence(evidence), loop)
            # Downstream agents see the findings and every source found by tool calls.
            for name in PIPELINE[1:]:
                tasks[name].description = describe(name)
            finished("researcher")(output)

        callbacks: dict[str, Callable[[TaskOutput], None]] = {
            "researcher": on_research_done,
            "analyzer": finished("analyzer"),
            "validator": finished("validator"),
            "reporter": finished("reporter"),
        }
        context = {
            "researcher": [],
            "analyzer": ["researcher"],
            "validator": ["analyzer"],
            "reporter": ["analyzer", "validator"],
        }
        for name in PIPELINE:
            tasks[name] = Task(
                description=describe(name),
                expected_output=self.specs[name].task.expected_output,
                agent=make_agent(name),
                context=[tasks[dep] for dep in context[name]],
                callback=callbacks[name],
            )
        return tasks

    @staticmethod
    def _record_findings(raw: str, registry: EvidenceRegistry) -> list[Evidence]:
        research = _try_parse(raw, ResearchOutput)
        evidence = registry.record_findings(research.findings, "researcher") if research else []
        if not evidence:
            # Mistral sometimes ignores the format; fall back to the retrieved sources.
            evidence = registry.record_sources_as_evidence("researcher")
        return evidence

    async def _store_evidence(self, evidence: Sequence[Evidence]) -> None:
        for item in evidence:
            await self.bus.add_evidence(item)

    @staticmethod
    def _result(
        run_id: str,
        request: RunRequest,
        registry: EvidenceRegistry,
        tasks: dict[str, Task],
        meter: RunMeter,
    ) -> RunResult:
        outputs = {name: task.output.raw if task.output else "" for name, task in tasks.items()}
        draft = _try_parse(outputs["analyzer"], Draft)
        report = _try_parse(outputs["reporter"], Report) or report_from_draft(
            request.question, draft
        )
        report = finalize_report(report, registry)
        meter.stop()
        return RunResult(
            run_id=run_id,
            status="succeeded",
            report=report,
            report_markdown=render_markdown(report, registry.evidence),
            evidence=registry.evidence,
            agent_outputs=outputs,
            metrics=meter.snapshot(),
        )


def _try_parse(raw: str, model: type[M]) -> M | None:
    try:
        return parse_json_output(raw, model)
    except OutputParseError as exc:
        logger.warning("Could not parse %s: %s", model.__name__, exc)
        return None
