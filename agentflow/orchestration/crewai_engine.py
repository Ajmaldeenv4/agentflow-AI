"""CrewAI engine: Researcher → Analyzer ⇄ Validator → Reporter (spec §4.1, §4.4).

- Retrieval runs before the crew starts, so the Researcher always sees evidence even if Mistral
  skips the tool. The Researcher can still call `search_documents` (and `web_search`) for more.
- The Validator runs as the Analyzer task's CrewAI guardrail: each draft is parsed, judged claim
  by claim (Gemini, or Mistral as a fallback) and sent back with feedback until it passes or
  `max_corrections` is used up. Claims still unsupported are removed from the report.
- The report's claims come from the validated draft. The Reporter only writes the prose around them.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from crewai import Agent, Crew, Process, Task
from crewai.tasks.task_output import TaskOutput
from pydantic import BaseModel

from agentflow.agents.loader import AgentSpec
from agentflow.agents.schemas import (
    Claim,
    Draft,
    OutputParseError,
    ReportProse,
    ResearchOutput,
    parse_json_output,
)
from agentflow.events import Event, EventSink, EventType
from agentflow.llm.accounting import CallbackClient, MeteredClient, RunMeter
from agentflow.llm.base import LLMClient, LLMResponse
from agentflow.memory.bus import MemoryBus
from agentflow.memory.models import Evidence, SearchHit
from agentflow.orchestration.base import Mode, Orchestrator, RunRequest, RunResult
from agentflow.orchestration.crewai_llm import CrewLLMAdapter, run_on_loop
from agentflow.orchestration.crewai_tools import SearchDocumentsTool, WebSearchTool
from agentflow.orchestration.evidence import EvidenceRegistry, format_sources
from agentflow.orchestration.report import assemble_report, render_markdown
from agentflow.validation.judge import ClaimJudge
from agentflow.validation.loop import ValidationLoop
from agentflow.validation.parsers import DraftParser

logger = logging.getLogger(__name__)

WebSearchFn = Callable[[str], Awaitable[list[SearchHit]]]
M = TypeVar("M", bound=BaseModel)

AGENTS = ("researcher", "analyzer", "validator", "reporter")
CREW_TASKS = ("researcher", "analyzer", "reporter")  # the Validator is the Analyzer's guardrail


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


class _CallTracker:
    """Emits agent_started when a different agent starts calling the LLM, then llm_call."""

    def __init__(self, emit: _Emitter) -> None:
        self.emit = emit
        self.active: str | None = None

    async def record(self, agent: str, response: LLMResponse, purpose: str | None = None) -> None:
        if agent != self.active:
            self.active = agent
            await self.emit(EventType.AGENT_STARTED, agent=agent)
        payload: dict[str, Any] = {
            "model": response.model,
            "tokens_in": response.tokens_in,
            "tokens_out": response.tokens_out,
        }
        if purpose:
            payload["purpose"] = purpose
        await self.emit(
            EventType.LLM_CALL,
            agent=agent,
            payload=payload,
            tokens=response.tokens_in + response.tokens_out,
            latency_ms=response.latency_ms,
        )


@dataclass
class _RunState:
    tasks: dict[str, Task] = field(default_factory=dict)
    parser: DraftParser | None = None
    validation: ValidationLoop | None = None
    draft: Draft | None = None
    claims: list[Claim] = field(default_factory=list)
    removed: list[Claim] = field(default_factory=list)


class CrewAIOrchestrator(Orchestrator):
    def __init__(
        self,
        llm: LLMClient,
        bus: MemoryBus,
        specs: dict[str, AgentSpec],
        *,
        mode: Mode = "sequential",
        judge_llm: LLMClient | None = None,
        judge_name: str | None = None,
        max_corrections: int = 2,
        retrieval_k: int = 6,
        tool_k: int = 4,
        web_search: WebSearchFn | None = None,
        context_window: int = 8192,
    ) -> None:
        if mode != "sequential":
            raise ValueError("Hierarchical mode arrives in Phase 4")
        missing = [name for name in AGENTS if name not in specs]
        if missing:
            raise ValueError(f"Missing agent definitions: {', '.join(missing)}")
        self.llm = llm
        self.bus = bus
        self.specs = specs
        self.mode = mode
        self.judge_llm = judge_llm or llm
        self.judge_name = judge_name or f"same as agents ({llm.model})"
        self.max_corrections = max_corrections
        self.retrieval_k = retrieval_k
        self.tool_k = tool_k
        self.web_search = web_search
        self.context_window = context_window

    async def run(self, run_id: str, request: RunRequest, events: EventSink) -> RunResult:
        meter = RunMeter()
        registry = EvidenceRegistry(run_id)
        emit = _Emitter(run_id, events)
        judge = self.judge_name if request.validation else None
        await emit(
            EventType.RUN_STARTED,
            payload={
                "question": request.question,
                "engine": "crewai",
                "mode": self.mode,
                "validation": request.validation,
                "judge": judge,
            },
        )
        try:
            registry.add_hits(await self.bus.search_documents(request.question, self.retrieval_k))
            state = self._build(request, registry, meter, emit)
            crew = Crew(
                agents=[task.agent for task in state.tasks.values() if task.agent is not None],
                tasks=list(state.tasks.values()),
                process=Process.sequential,
                verbose=False,
            )
            await asyncio.to_thread(crew.kickoff)
            result = self._result(run_id, request, registry, state, meter, judge)
        except Exception as exc:
            logger.exception("Run %s failed", run_id)
            meter.stop()
            await emit(EventType.ERROR, payload={"message": f"{type(exc).__name__}: {exc}"})
            result = RunResult(
                run_id=run_id,
                status="failed",
                evidence=registry.evidence,
                metrics=meter.snapshot(),
                judge=judge,
                error=f"{type(exc).__name__}: {exc}",
            )
        await emit(
            EventType.RUN_FINISHED, payload={"status": result.status, "metrics": result.metrics}
        )
        return result

    def _build(
        self,
        request: RunRequest,
        registry: EvidenceRegistry,
        meter: RunMeter,
        emit: _Emitter,
    ) -> _RunState:
        loop = asyncio.get_running_loop()
        question = request.question
        state = _RunState()
        tracker = _CallTracker(emit)
        role_to_name = {spec.role: name for name, spec in self.specs.items()}

        def observed(client: LLMClient, agent: str, purpose: str | None = None) -> LLMClient:
            async def on_response(response: LLMResponse) -> None:
                await tracker.record(agent, response, purpose)

            return CallbackClient(MeteredClient(client, meter), on_response)

        async def on_agent_call(role: str | None, response: LLMResponse) -> None:
            await tracker.record(role_to_name.get(role or "", role or "unknown"), response)

        adapter = CrewLLMAdapter(
            MeteredClient(self.llm, meter),
            loop,
            on_call=on_agent_call,
            context_window=self.context_window,
        )
        state.parser = DraftParser(observed(self.llm, "analyzer", "output_fixing"))
        if request.validation:
            state.validation = ValidationLoop(
                question=question,
                registry=registry,
                parser=state.parser,
                judge=ClaimJudge(
                    observed(self.judge_llm, "validator"),
                    self.specs["validator"],
                    name=self.judge_name,
                ),
                emit=emit,
                max_corrections=self.max_corrections,
            )

        async def search(
            query: str, find: Callable[[str], Awaitable[list[SearchHit]]], tool: str
        ) -> str:
            sources = registry.add_hits(await find(query))
            await emit(
                EventType.TOOL_CALLED,
                agent="researcher",
                payload={"tool": tool, "query": query, "evidence_ids": [s.id for s in sources]},
            )
            return format_sources(sources) or "No results found."

        async def search_documents(query: str) -> str:
            return await search(
                query, lambda q: self.bus.search_documents(q, self.tool_k), "search_documents"
            )

        tools: list[Any] = [SearchDocumentsTool(search_documents, loop)]
        if self.web_search is not None:
            web = self.web_search

            async def web_search(query: str) -> str:
                return await search(query, web, "web_search")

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
            if name == "researcher":
                return self.specs[name].task_description(
                    question=question, evidence=registry.sources_text()
                )
            return self.specs[name].task_description(
                question=question,
                evidence=registry.evidence_text(),
                claims=_claims_text(state.claims),
            )

        def emit_now(event_type: EventType, agent: str, payload: dict[str, Any]) -> None:
            run_on_loop(emit(event_type, agent=agent, payload=payload), loop)

        def finished(name: str) -> Callable[[TaskOutput], None]:
            def callback(output: TaskOutput) -> None:
                emit_now(EventType.AGENT_FINISHED, name, {"output_preview": output.raw[:300]})

            return callback

        def on_research_done(output: TaskOutput) -> None:
            evidence = self._record_findings(output.raw, registry)
            run_on_loop(self._store_evidence(evidence), loop)
            # The Analyzer sees the findings and every source found by tool calls.
            state.tasks["analyzer"].description = describe("analyzer")
            finished("researcher")(output)

        def on_analysis_done(output: TaskOutput) -> None:
            outcome = state.validation.outcome if state.validation else None
            if outcome is None:  # validation off: keep the draft as written
                assert state.parser is not None
                state.draft = run_on_loop(state.parser.parse(output.raw), loop)
                state.claims = list(state.draft.claims)
            else:
                state.draft = outcome.draft
                state.claims = outcome.supported_claims
                state.removed = outcome.removed_claims
            state.tasks["reporter"].description = describe("reporter")
            finished("analyzer")(output)
            if outcome is not None:
                emit_now(
                    EventType.AGENT_FINISHED,
                    "validator",
                    {
                        "supported": len(state.claims),
                        "removed": len(state.removed),
                        "corrections": outcome.corrections,
                    },
                )

        def guardrail(output: TaskOutput) -> tuple[bool, Any]:
            assert state.validation is not None
            return run_on_loop(state.validation.check(output.raw), loop)

        state.tasks["researcher"] = Task(
            description=describe("researcher"),
            expected_output=self.specs["researcher"].task.expected_output,
            agent=make_agent("researcher"),
            callback=on_research_done,
        )
        analyzer_kwargs: dict[str, Any] = {}
        if state.validation is not None:
            analyzer_kwargs = {
                "guardrail": guardrail,
                "guardrail_max_retries": self.max_corrections,
            }
        state.tasks["analyzer"] = Task(
            description=describe("analyzer"),
            expected_output=self.specs["analyzer"].task.expected_output,
            agent=make_agent("analyzer"),
            context=[state.tasks["researcher"]],
            callback=on_analysis_done,
            **analyzer_kwargs,
        )
        state.tasks["reporter"] = Task(
            description=describe("reporter"),
            expected_output=self.specs["reporter"].task.expected_output,
            agent=make_agent("reporter"),
            context=[state.tasks["analyzer"]],
            callback=finished("reporter"),
        )
        return state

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
        state: _RunState,
        meter: RunMeter,
        judge: str | None,
    ) -> RunResult:
        outputs = {
            name: task.output.raw if task.output else "" for name, task in state.tasks.items()
        }
        report = assemble_report(
            request.question,
            _try_parse(outputs["reporter"], ReportProse),
            claims=state.claims,
            removed=state.removed,
            draft=state.draft,
        )
        meter.stop()
        metrics: dict[str, float | int] = meter.snapshot()
        outcome = state.validation.outcome if state.validation else None
        metrics |= {
            "corrections": outcome.corrections if outcome else 0,
            "claims_flagged": outcome.flagged_total if outcome else 0,
            "claims_removed": len(state.removed),
            "draft_fix_attempts": state.parser.fix_attempts if state.parser else 0,
        }
        return RunResult(
            run_id=run_id,
            status="succeeded",
            report=report,
            report_markdown=render_markdown(report, registry.evidence),
            evidence=registry.evidence,
            agent_outputs=outputs,
            metrics=metrics,
            judge=judge,
        )


def _claims_text(claims: Sequence[Claim]) -> str:
    if not claims:
        return "(none yet)"
    return "\n".join(f"- {c.text} [{', '.join(c.evidence_ids)}]" for c in claims)


def _try_parse(raw: str, model: type[M]) -> M | None:
    try:
        return parse_json_output(raw, model)
    except OutputParseError as exc:
        logger.warning("Could not parse %s: %s", model.__name__, exc)
        return None
