"""AutoGen engine (spec §4.1): the same four agents in an AgentChat SelectorGroupChat.

- Researcher: a custom AutoGen agent with the same ReAct text format and tools as in CrewAI.
- Analyzer and Reporter: AutoGen AssistantAgents, prompted from the same YAML definitions.
- Validator: a custom AutoGen agent running the same ValidationLoop (judge + feedback) as CrewAI.
  It answers APPROVED (with the validated claims) or REVISE (with feedback for the Analyzer).
- A candidate function limits each turn to the agents the workflow allows: after REVISE only the
  Analyzer may speak, after APPROVED only the Reporter. The run stops when the Reporter speaks.
"""

import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from autogen_agentchat.agents import AssistantAgent, BaseChatAgent
from autogen_agentchat.base import Response, TaskResult
from autogen_agentchat.conditions import MaxMessageTermination, SourceMatchTermination
from autogen_agentchat.messages import BaseAgentEvent, BaseChatMessage, TextMessage
from autogen_agentchat.teams import SelectorGroupChat
from autogen_core import CancellationToken

from agentflow.agents.loader import AgentSpec
from agentflow.agents.schemas import Claim, Draft
from agentflow.events import EventSink, EventType
from agentflow.llm.accounting import CallbackClient, RunMeter
from agentflow.llm.base import LLMClient, LLMResponse, Message
from agentflow.memory.artifacts import CacheSettings
from agentflow.memory.bus import MemoryBus
from agentflow.memory.models import SearchHit
from agentflow.orchestration.autogen_client import AutoGenClientAdapter
from agentflow.orchestration.base import Orchestrator, RunRequest, RunResult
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
from agentflow.orchestration.evidence import EvidenceRegistry, format_sources
from agentflow.tools.web_search import limited, short_query
from agentflow.validation.judge import ClaimJudge
from agentflow.validation.loop import ValidationLoop
from agentflow.validation.parsers import DraftParser

logger = logging.getLogger(__name__)

AGENTS = ("researcher", "analyzer", "validator", "reporter")
APPROVED = "APPROVED"
REVISE = "REVISE"

ToolFn = Callable[[str], Awaitable[str]]
WebSearchFn = Callable[[str], Awaitable[list[SearchHit]]]

_ACTION = re.compile(r"Action:\s*(\S+)\s*\n\s*Action Input:\s*(\{.*?\})", re.DOTALL)


def persona(spec: AgentSpec) -> str:
    return f"You are {spec.role}. {spec.backstory.strip()}\nYour personal goal is: {spec.goal}"


def react_instructions(tools: dict[str, str]) -> str:
    listed = "\n".join(f"- {name}: {description}" for name, description in tools.items())
    return (
        f"You have these tools:\n{listed}\n\n"
        "To use a tool, reply in exactly this format and stop:\n"
        "Thought: what you need and why\n"
        f"Action: one of [{', '.join(tools)}]\n"
        'Action Input: {"query": "a short, focused search query"}\n\n'
        "When you have what you need, reply:\n"
        "Thought: I now know the final answer\n"
        "Final Answer: the JSON object the task asks for"
    )


def parse_action(text: str) -> tuple[str, str] | None:
    """(tool, query) if the reply asks for a tool; None if it is a final answer."""
    if "Final Answer:" in text:
        return None
    match = _ACTION.search(text)
    if match is None:
        return None
    try:
        query = json.loads(match.group(2)).get("query", "")
    except json.JSONDecodeError:
        return None
    return match.group(1).strip(), str(query)


def final_answer(text: str) -> str:
    return text.split("Final Answer:", 1)[1].strip() if "Final Answer:" in text else text


def last_message_from(messages: Sequence[BaseChatMessage], source: str) -> str:
    for message in reversed(messages):
        if message.source == source:
            return message.to_text()
    return ""


class ResearcherAgent(BaseChatAgent):
    """The Researcher as an AutoGen agent, using the same ReAct format and tools as in CrewAI."""

    def __init__(
        self,
        spec: AgentSpec,
        client: LLMClient,
        *,
        question: str,
        registry: EvidenceRegistry,
        bus: MemoryBus,
        tools: dict[str, tuple[str, ToolFn]],
    ) -> None:
        super().__init__("researcher", description=spec.goal)
        self.spec = spec
        self.client = client
        self.question = question
        self.registry = registry
        self.bus = bus
        self.tools = tools
        self.raw_output = ""

    @property
    def produced_message_types(self) -> Sequence[type[BaseChatMessage]]:
        return (TextMessage,)

    async def on_messages(
        self, messages: Sequence[BaseChatMessage], cancellation_token: CancellationToken
    ) -> Response:
        conversation = [
            Message(
                role="system",
                content=f"{persona(self.spec)}\n\n"
                f"{react_instructions({n: d for n, (d, _) in self.tools.items()})}",
            ),
            Message(
                role="user",
                content=self.spec.task_description(
                    question=self.question, evidence=self.registry.sources_text()
                ),
            ),
        ]
        reply = ""
        for _ in range(self.spec.max_iter):
            reply = (await self.client.complete(conversation, stop=["\nObservation:"])).text
            action = parse_action(reply)
            if action is None:
                break
            tool, query = action
            observation = (
                await self.tools[tool][1](query)
                if tool in self.tools
                else f"Unknown tool '{tool}'. Use one of: {', '.join(self.tools)}."
            )
            conversation += [
                Message(role="assistant", content=reply),
                Message(role="user", content=f"Observation: {observation}"),
            ]
        self.raw_output = final_answer(reply)
        await store_evidence(self.bus, record_findings(self.raw_output, self.registry))
        return Response(
            chat_message=TextMessage(
                content="Evidence for the question (cite only these IDs):\n"
                f"{self.registry.evidence_text()}",
                source=self.name,
            )
        )

    async def on_reset(self, cancellation_token: CancellationToken) -> None:
        self.raw_output = ""


class ValidatorAgent(BaseChatAgent):
    """The Validator as an AutoGen agent: the same ValidationLoop the CrewAI guardrail runs."""

    def __init__(self, spec: AgentSpec, validation: ValidationLoop) -> None:
        super().__init__("validator", description=spec.goal)
        self.validation = validation

    @property
    def produced_message_types(self) -> Sequence[type[BaseChatMessage]]:
        return (TextMessage,)

    async def on_messages(
        self, messages: Sequence[BaseChatMessage], cancellation_token: CancellationToken
    ) -> Response:
        accepted, payload = await self.validation.check(last_message_from(messages, "analyzer"))
        if not accepted:
            content = f"{REVISE}\n{payload}"
        else:
            outcome = self.validation.outcome
            assert outcome is not None
            content = (
                f"{APPROVED}\nValidated claims (only these may be used):\n"
                f"{claims_text(outcome.supported_claims)}"
            )
            if outcome.removed_claims:
                content += f"\nRemoved claims:\n{claims_text(outcome.removed_claims)}"
        return Response(chat_message=TextMessage(content=content, source=self.name))

    async def on_reset(self, cancellation_token: CancellationToken) -> None:
        return None


class AutoGenOrchestrator(Orchestrator):
    def __init__(
        self,
        llm: LLMClient,
        bus: MemoryBus,
        specs: dict[str, AgentSpec],
        *,
        judge_llm: LLMClient | None = None,
        judge_name: str | None = None,
        max_corrections: int = 2,
        retrieval_k: int = 6,
        tool_k: int = 4,
        web_search: WebSearchFn | None = None,
        context_window: int = 8192,
        cache: CacheSettings | None = None,
    ) -> None:
        missing = [name for name in AGENTS if name not in specs]
        if missing:
            raise ValueError(f"Missing agent definitions: {', '.join(missing)}")
        self.llm = llm
        self.bus = bus
        self.specs = specs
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
                "engine": "autogen",
                "mode": request.mode,
                "validation": request.validation,
                "judge": judge,
            },
        )
        try:
            registry.add_hits(await self.bus.search_documents(request.question, self.retrieval_k))
            result = await self._run_team(run_id, request, registry, meter, emit, judge)
        except Exception as exc:
            logger.exception("Run %s failed", run_id)
            await emit(EventType.ERROR, payload={"message": f"{type(exc).__name__}: {exc}"})
            result = failed_result(run_id, exc, registry, meter, judge)
        await emit(
            EventType.RUN_FINISHED, payload={"status": result.status, "metrics": result.metrics}
        )
        return result

    async def _run_team(
        self,
        run_id: str,
        request: RunRequest,
        registry: EvidenceRegistry,
        meter: RunMeter,
        emit: Emitter,
        judge: str | None,
    ) -> RunResult:
        question = request.question
        tracker = CallTracker(emit)
        cache = make_artifact_cache(self.bus, request, self.cache)

        def observed(agent: str, client: LLMClient, purpose: str | None = None) -> LLMClient:
            async def on_response(response: LLMResponse) -> None:
                await tracker.record(agent, response, purpose)

            return CallbackClient(metered_client(client, meter, cache), on_response)

        def autogen_client(agent: str) -> AutoGenClientAdapter:
            return AutoGenClientAdapter(
                observed(agent, self.llm), context_window=self.context_window
            )

        parser = DraftParser(observed("analyzer", self.llm, "output_fixing"))
        validation = (
            ValidationLoop(
                question=question,
                registry=registry,
                parser=parser,
                judge=ClaimJudge(
                    observed("validator", self.judge_llm),
                    self.specs["validator"],
                    name=self.judge_name,
                ),
                emit=emit,
                max_corrections=self.max_corrections,
            )
            if request.validation
            else None
        )

        async def search(query: str, hits: list[SearchHit], tool: str) -> str:
            sources = registry.add_hits(hits)
            await emit(
                EventType.TOOL_CALLED,
                agent="researcher",
                payload={"tool": tool, "query": query, "evidence_ids": [s.id for s in sources]},
            )
            return format_sources(sources) or "No results found."

        async def search_documents(query: str) -> str:
            return await search(
                query, await self.bus.search_documents(query, self.tool_k), "search_documents"
            )

        tools: dict[str, tuple[str, ToolFn]] = {
            "search_documents": (
                "Search the uploaded documents. Returns snippets with evidence IDs you can cite.",
                search_documents,
            )
        }
        if self.web_search is not None:
            web = limited(self.web_search)

            async def web_search(query: str) -> str:
                query = short_query(query)
                return await search(query, await web(query), "web_search")

            tools["web_search"] = (
                "Search the web with DuckDuckGo. Returns snippets with evidence IDs you can cite.",
                web_search,
            )

        in_conversation = "(listed in the Researcher's message above)"
        validated = (
            "(listed in the Validator's APPROVED message above)"
            if validation
            else "(the claims in the Analyzer's draft above)"
        )
        researcher = ResearcherAgent(
            self.specs["researcher"],
            observed("researcher", self.llm),
            question=question,
            registry=registry,
            bus=self.bus,
            tools=tools,
        )
        analyzer = AssistantAgent(
            "analyzer",
            model_client=autogen_client("analyzer"),
            description=self.specs["analyzer"].goal,
            system_message=f"{persona(self.specs['analyzer'])}\n\n"
            + self.specs["analyzer"].task_description(
                question=question, evidence=in_conversation, claims=""
            )
            + f"\n\nIf the Validator replies {REVISE}, fix the claims it lists and reply with "
            "the complete corrected JSON object.",
        )
        reporter = AssistantAgent(
            "reporter",
            model_client=autogen_client("reporter"),
            description=self.specs["reporter"].goal,
            system_message=f"{persona(self.specs['reporter'])}\n\n"
            + self.specs["reporter"].task_description(
                question=question, evidence=in_conversation, claims=validated
            ),
        )
        participants: list[Any] = [researcher, analyzer, reporter]
        if validation is not None:
            participants.insert(2, ValidatorAgent(self.specs["validator"], validation))

        def candidates(messages: Sequence[BaseAgentEvent | BaseChatMessage]) -> list[str]:
            chat = [m for m in messages if isinstance(m, BaseChatMessage)]
            last = chat[-1] if chat else None
            source = last.source if last else "user"
            if source == "researcher":
                return ["analyzer"]
            if source == "analyzer":
                return ["validator"] if validation else ["reporter"]
            if source == "validator" and last is not None:
                return ["analyzer"] if last.to_text().startswith(REVISE) else ["reporter"]
            return ["researcher"]

        # task + researcher + (analyzer + validator) per attempt + reporter, plus slack.
        max_messages = 3 + 2 * (self.max_corrections + 1) + 2
        team = SelectorGroupChat(
            participants,
            model_client=autogen_client("selector"),
            candidate_func=candidates,
            termination_condition=SourceMatchTermination(["reporter"])
            | MaxMessageTermination(max_messages),
        )

        outputs: dict[str, str] = {}
        task_result: TaskResult | None = None
        async for item in team.run_stream(task=f"Question: {question}"):
            if isinstance(item, TaskResult):
                task_result = item
            elif isinstance(item, BaseChatMessage) and item.source != "user":
                outputs[item.source] = item.to_text()
                await emit(
                    EventType.AGENT_FINISHED,
                    agent=item.source,
                    payload={"output_preview": outputs[item.source][:300]},
                )
        if "reporter" not in outputs:
            reason = task_result.stop_reason if task_result else "unknown"
            raise RuntimeError(f"The AutoGen team stopped before the Reporter answered: {reason}")

        outputs["researcher"] = researcher.raw_output or outputs.get("researcher", "")
        claims: list[Claim]
        removed: list[Claim] = []
        draft: Draft | None
        if validation is not None:
            outcome = validation.outcome
            assert outcome is not None
            draft, claims, removed = outcome.draft, outcome.supported_claims, outcome.removed_claims
        else:
            draft = await parser.parse(outputs.get("analyzer", ""))
            claims = list(draft.claims)

        return build_result(
            run_id=run_id,
            question=question,
            registry=registry,
            reporter_output=outputs["reporter"],
            claims=claims,
            removed=removed,
            draft=draft,
            validation=validation,
            parser=parser,
            meter=meter,
            judge=judge,
            agent_outputs=outputs,
        )
