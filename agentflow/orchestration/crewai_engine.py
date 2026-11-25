"""CrewAI engine (spec §4.1, §4.4): sequential and hierarchical.

- Retrieval runs before the crew starts, so the Researcher always sees evidence even if Mistral
  skips the tool. The Researcher can still call `search_documents` (and `web_search`) for more.
- The Validator runs as the Analyzer task's CrewAI guardrail: each draft is parsed, judged claim
  by claim (Gemini, or Mistral as a fallback) and sent back with feedback until it passes or
  `max_corrections` is used up. Claims still unsupported are removed from the report.
- `sequential`: the tasks run in a fixed order, each by its own agent.
- `hierarchical`: a Manager agent delegates each task to the worker assigned to it and passes the
  answer back. Each worker also carries its full brief in its backstory, in case the Manager
  shortens the task when delegating.
- The report's claims come from the validated draft. The Reporter only writes the prose around them.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from crewai import Agent, Crew, Process, Task
from crewai.tasks.task_output import TaskOutput

from agentflow.agents.loader import MANAGER, AgentSpec
from agentflow.agents.schemas import Claim, Draft
from agentflow.events import EventSink, EventType
from agentflow.llm.accounting import CallbackClient, RunMeter
from agentflow.llm.base import LLMClient, LLMResponse
from agentflow.memory.artifacts import CacheSettings
from agentflow.memory.bus import MemoryBus
from agentflow.memory.models import SearchHit
from agentflow.orchestration.base import Mode, Orchestrator, RunRequest, RunResult
from agentflow.orchestration.common import (
    CallTracker,
    Emitter,
    build_result,
    claims_text,
    failed_result,
    make_artifact_cache,
    metered_client,
    record_findings,
    store_evidence,
)
from agentflow.orchestration.crewai_llm import CrewLLMAdapter, run_on_loop
from agentflow.orchestration.crewai_tools import SearchDocumentsTool, WebSearchTool
from agentflow.orchestration.evidence import EvidenceRegistry, format_sources
from agentflow.tools.web_search import limited, short_query
from agentflow.validation.judge import ClaimJudge
from agentflow.validation.loop import ValidationLoop
from agentflow.validation.parsers import DraftParser

logger = logging.getLogger(__name__)

WebSearchFn = Callable[[str], Awaitable[list[SearchHit]]]

AGENTS = ("researcher", "analyzer", "validator", "reporter")
CREW_TASKS = ("researcher", "analyzer", "reporter")  # the Validator is the Analyzer's guardrail


@dataclass
class _RunState:
    tasks: dict[str, Task] = field(default_factory=dict)
    agents: dict[str, Agent] = field(default_factory=dict)
    parser: DraftParser | None = None
    validation: ValidationLoop | None = None
    draft: Draft | None = None
    claims: list[Claim] = field(default_factory=list)
    removed: list[Claim] = field(default_factory=list)
    direct_answers: int = 0  # hierarchical: tasks the Manager answered without delegating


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
        cache: CacheSettings | None = None,
    ) -> None:
        required = (*AGENTS, MANAGER) if mode == "hierarchical" else AGENTS
        missing = [name for name in required if name not in specs]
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
        self.cache = cache

    async def run(self, run_id: str, request: RunRequest, events: EventSink) -> RunResult:
        meter = RunMeter()
        registry = EvidenceRegistry(run_id)
        emit = Emitter(run_id, events)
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
            state, crew = self._build(request, registry, meter, emit)
            await asyncio.to_thread(crew.kickoff)
            outputs = {
                name: task.output.raw if task.output else "" for name, task in state.tasks.items()
            }
            result = build_result(
                run_id=run_id,
                question=request.question,
                registry=registry,
                reporter_output=outputs["reporter"],
                claims=state.claims,
                removed=state.removed,
                draft=state.draft,
                validation=state.validation,
                parser=state.parser,
                meter=meter,
                judge=judge,
                agent_outputs=outputs,
            )
            if self.mode == "hierarchical":
                result.metrics["manager_answered_directly"] = state.direct_answers
        except Exception as exc:
            logger.exception("Run %s failed", run_id)
            await emit(EventType.ERROR, payload={"message": f"{type(exc).__name__}: {exc}"})
            result = failed_result(run_id, exc, registry, meter, judge)
        await emit(
            EventType.RUN_FINISHED, payload={"status": result.status, "metrics": result.metrics}
        )
        return result

    def _build(
        self,
        request: RunRequest,
        registry: EvidenceRegistry,
        meter: RunMeter,
        emit: Emitter,
    ) -> tuple[_RunState, Crew]:
        loop = asyncio.get_running_loop()
        question = request.question
        hierarchical = self.mode == "hierarchical"
        state = _RunState()
        tracker = CallTracker(emit)
        cache = make_artifact_cache(self.bus, request, self.cache)
        role_to_name = {spec.role: name for name, spec in self.specs.items()}

        def observed(client: LLMClient, agent: str, purpose: str | None = None) -> LLMClient:
            async def on_response(response: LLMResponse) -> None:
                await tracker.record(agent, response, purpose)

            return CallbackClient(metered_client(client, meter, cache), on_response)

        async def on_agent_call(role: str | None, response: LLMResponse) -> None:
            await tracker.record(role_to_name.get(role or "", role or "unknown"), response)

        adapter = CrewLLMAdapter(
            metered_client(self.llm, meter, cache),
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
            web = limited(self.web_search)

            async def web_search(query: str) -> str:
                return await search(short_query(query), web, "web_search")

            tools.append(WebSearchTool(web_search, loop))

        def brief(name: str) -> str:
            """The worker's own task text, with the current evidence and validated claims."""
            if name == "researcher":
                return self.specs[name].task_description(
                    question=question, evidence=registry.sources_text()
                )
            return self.specs[name].task_description(
                question=question,
                evidence=registry.evidence_text(),
                claims=claims_text(state.claims),
            )

        def task_text(name: str) -> str:
            if not hierarchical:
                return brief(name)
            return self.specs[MANAGER].task_description(
                coworker=self.specs[name].role, task=brief(name)
            )

        def backstory(name: str) -> str:
            spec = self.specs[name]
            if not hierarchical:
                return spec.backstory
            return (
                f"{spec.backstory.strip()}\n\nYour brief for this run. Follow it even if the "
                f"request you receive is shorter:\n{brief(name)}"
            )

        def refresh(name: str) -> None:
            state.tasks[name].description = task_text(name)
            if hierarchical:
                state.agents[name].backstory = backstory(name)

        def make_agent(name: str) -> Agent:
            spec = self.specs[name]
            return Agent(
                role=spec.role,
                goal=spec.goal,
                backstory=backstory(name),
                llm=adapter,
                tools=tools if name == "researcher" else [],
                allow_delegation=False,
                max_iter=spec.max_iter,
                verbose=False,
            )

        def emit_now(event_type: EventType, agent: str, payload: dict[str, Any]) -> None:
            run_on_loop(emit(event_type, agent=agent, payload=payload), loop)

        def finished(name: str) -> Callable[[TaskOutput], None]:
            def callback(output: TaskOutput) -> None:
                emit_now(EventType.AGENT_FINISHED, name, {"output_preview": output.raw[:300]})

            return callback

        def on_research_done(output: TaskOutput) -> None:
            evidence = record_findings(output.raw, registry)
            run_on_loop(store_evidence(self.bus, evidence), loop)
            # The Analyzer sees the findings and every source found by tool calls.
            refresh("analyzer")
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
            refresh("reporter")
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

        # Hierarchical mode: a Manager that answers a task itself, instead of delegating it to the
        # worker, gets the task back once. If it still won't delegate, the answer is kept and
        # counted in the `manager_answered_directly` metric.
        worker_calls_seen: dict[str, int] = {}
        sent_back: set[str] = set()

        def check_delegation(name: str) -> tuple[bool, str] | None:
            if not hierarchical:
                return None
            calls = tracker.calls[name]
            worker_ran = calls > worker_calls_seen.get(name, 0)
            worker_calls_seen[name] = calls
            if worker_ran:
                return None
            if name in sent_back:
                state.direct_answers += 1
                return None
            sent_back.add(name)
            role = self.specs[name].role
            return False, (
                f"You answered this task yourself. Delegate it to the {role} with the "
                f'delegate_work_to_coworker tool: put the complete task text in "task", then give '
                f"the {role}'s answer, copied exactly, as your Final Answer."
            )

        def worker_guardrail(name: str) -> Callable[[TaskOutput], tuple[bool, Any]]:
            def guard(output: TaskOutput) -> tuple[bool, Any]:
                return check_delegation(name) or (True, output.raw)

            return guard

        def analyzer_guardrail(output: TaskOutput) -> tuple[bool, Any]:
            if (sent := check_delegation("analyzer")) is not None:
                return sent
            if state.validation is None:
                return True, output.raw
            return run_on_loop(state.validation.check(output.raw), loop)

        def guardrail_kwargs(name: str) -> dict[str, Any]:
            retries = (1 if hierarchical else 0) + (
                self.max_corrections if name == "analyzer" and state.validation else 0
            )
            if retries == 0 and not (name == "analyzer" and state.validation):
                return {}
            guard = analyzer_guardrail if name == "analyzer" else worker_guardrail(name)
            return {"guardrail": guard, "guardrail_max_retries": retries}

        for name in CREW_TASKS:
            state.agents[name] = make_agent(name)

        def expected_output(name: str) -> str:
            if hierarchical:
                return self.specs[MANAGER].task.expected_output.format(
                    coworker=self.specs[name].role
                )
            return self.specs[name].task.expected_output

        state.tasks["researcher"] = Task(
            description=task_text("researcher"),
            expected_output=expected_output("researcher"),
            agent=state.agents["researcher"],
            callback=on_research_done,
            **guardrail_kwargs("researcher"),
        )
        state.tasks["analyzer"] = Task(
            description=task_text("analyzer"),
            expected_output=expected_output("analyzer"),
            agent=state.agents["analyzer"],
            context=[state.tasks["researcher"]],
            callback=on_analysis_done,
            **guardrail_kwargs("analyzer"),
        )
        state.tasks["reporter"] = Task(
            description=task_text("reporter"),
            expected_output=expected_output("reporter"),
            agent=state.agents["reporter"],
            context=[state.tasks["analyzer"]],
            callback=finished("reporter"),
            **guardrail_kwargs("reporter"),
        )

        crew_kwargs: dict[str, Any] = {"process": Process.sequential}
        if hierarchical:
            manager = self.specs[MANAGER]
            crew_kwargs = {
                "process": Process.hierarchical,
                "manager_agent": Agent(
                    role=manager.role,
                    goal=manager.goal,
                    backstory=manager.backstory,
                    llm=adapter,
                    allow_delegation=True,
                    max_iter=manager.max_iter,
                    verbose=False,
                ),
            }
        crew = Crew(
            agents=list(state.agents.values()),
            tasks=list(state.tasks.values()),
            verbose=False,
            **crew_kwargs,
        )
        return state, crew
