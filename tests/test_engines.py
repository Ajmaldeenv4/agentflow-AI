"""End-to-end runs of all engines (CrewAI sequential and hierarchical, AutoGen) with fake LLMs.

The agents' LLM and the judge's LLM are separate fakes, like Mistral and Gemini in production.
"""

import json
import re
from collections.abc import Callable, Sequence

import pytest

from agentflow.agents.loader import load_agent_specs
from agentflow.events import EventLog, EventType
from agentflow.llm.base import LLMError, Message
from agentflow.llm.fake import FakeLLM
from agentflow.memory.artifacts import CacheSettings
from agentflow.memory.bus import MemoryBus
from agentflow.memory.ingest import chunk_document
from agentflow.orchestration.autogen_engine import AutoGenOrchestrator
from agentflow.orchestration.base import RunRequest, RunResult
from agentflow.orchestration.crewai_engine import CrewAIOrchestrator
from agentflow.validation.loop import FEEDBACK_HEADER

QUESTION = "Which battery chemistry suits a cheap scooter?"

DOCUMENTS = {
    "lfp.txt": "Lithium iron phosphate cells are cheap and safe for budget scooters.",
    "nmc.txt": "Nickel manganese cobalt cells are dense but cost more for scooters.",
    "sodium.txt": "Sodium-ion batteries keep their capacity in freezing cold weather.",
}

LFP_CLAIM = "LFP is the cheap, safe choice."
SODIUM_CLAIM = "Sodium-ion copes with freezing weather."
# The planted hallucination: the sodium-ion evidence says nothing about price.
PLANTED_CLAIM = "Sodium-ion cells are the cheapest chemistry for scooters."

Script = Callable[[Sequence[Message]], str]


async def ingest_documents(bus: MemoryBus) -> None:
    for filename, text in DOCUMENTS.items():
        _, chunks = chunk_document(filename, text.encode())
        await bus.add_document_chunks(chunks)


def ids_by_file(messages: Sequence[Message]) -> dict[str, str]:
    """Read the evidence IDs the prompts assigned to each file, e.g. '[E2] sodium.txt'."""
    text = "\n".join(m.content for m in messages)
    return {name: eid for eid, name in re.findall(r"\[(E\d+)\] (\S+\.txt)", text)}


def final(payload: dict) -> str:
    return f"Thought: I now know the final answer\nFinal Answer: {json.dumps(payload)}"


def got_feedback(messages: Sequence[Message]) -> bool:
    return any(FEEDBACK_HEADER in m.content for m in messages)


def agents_script(
    *,
    fix_on_feedback: bool = False,
    analyzer_output: str | None = None,
    reporter_output: str | None = None,
    researcher_output: str | None = None,
) -> Script:
    def respond(messages: Sequence[Message]) -> str:
        system = messages[0].content
        ids = ids_by_file(messages)
        if system.startswith("Instructions:"):  # LangChain's OutputFixingParser prompt
            return json.dumps(
                {"claims": [{"text": LFP_CLAIM, "evidence_ids": ["E1"]}], "recommendation": "LFP"}
            )
        if system.startswith("You are Researcher"):
            if researcher_output is not None:
                return researcher_output
            if len(messages) <= 2:  # first turn: ask the tool for something not yet retrieved
                return (
                    "Thought: I need evidence about cold weather.\n"
                    "Action: search_documents\n"
                    'Action Input: {"query": "sodium-ion freezing cold weather"}'
                )
            return final(
                {
                    "findings": [
                        {"evidence_id": ids["lfp.txt"], "claim": "LFP cells are cheap and safe."},
                        {"evidence_id": ids["sodium.txt"], "claim": "Sodium-ion handles cold."},
                        {"evidence_id": "E99", "claim": "Not a real source."},
                    ]
                }
            )
        if system.startswith("You are Analyzer"):
            if analyzer_output is not None:
                return analyzer_output
            claims = [
                {"text": LFP_CLAIM, "evidence_ids": [ids["lfp.txt"]]},
                {"text": SODIUM_CLAIM, "evidence_ids": [ids["sodium.txt"]]},
            ]
            if not (fix_on_feedback and got_feedback(messages)):
                claims.append({"text": PLANTED_CLAIM, "evidence_ids": [ids["sodium.txt"]]})
            return final({"claims": claims, "recommendation": "Choose LFP."})
        if system.startswith("You are Reporter"):
            if reporter_output is not None:
                return reporter_output
            return final(
                {
                    "title": "Battery for a budget scooter",
                    "summary": "LFP is the best fit.",
                    "recommendation": "Choose LFP.",
                }
            )
        raise AssertionError(f"Unexpected prompt: {system[:80]}")

    return respond


def judge_script(messages: Sequence[Message]) -> str:
    verdicts = []
    for index, text in re.findall(r"^Claim (\d+): (.*)$", messages[-1].content, re.MULTILINE):
        bad = "cheapest" in text
        verdicts.append(
            {
                "claim_index": int(index),
                "verdict": "contradicted" if bad else "supported",
                "reason": "The cited evidence says nothing about price." if bad else "Stated.",
            }
        )
    return json.dumps({"verdicts": verdicts})


async def run(
    bus: MemoryBus,
    agents: FakeLLM,
    judge: FakeLLM | None = None,
    *,
    validation: bool = True,
    max_corrections: int = 2,
    retrieval_k: int = 2,
    events: EventLog | None = None,
) -> RunResult:
    # retrieval_k=2 leaves one document for the Researcher's tool call to discover.
    orchestrator = CrewAIOrchestrator(
        agents,
        bus,
        load_agent_specs(),
        judge_llm=judge or FakeLLM(judge_script, model="fake-judge"),
        judge_name="fake-judge",
        max_corrections=max_corrections,
        retrieval_k=retrieval_k,
        tool_k=3,
    )
    return await orchestrator.run(
        "run-1", RunRequest(question=QUESTION, validation=validation), events or EventLog()
    )


def calls_for(llm: FakeLLM, role: str) -> list[list[Message]]:
    return [call for call in llm.calls if call[0].content.startswith(f"You are {role}")]


def of_type(events: EventLog, event_type: EventType) -> list:
    return [e for e in events.events if e.type == event_type]


async def test_planted_false_claim_is_flagged_and_removed(memory_bus: MemoryBus) -> None:
    await ingest_documents(memory_bus)
    agents = FakeLLM(agents_script())  # never fixes the planted claim
    judge = FakeLLM(judge_script, model="fake-judge")
    events = EventLog()

    result = await run(memory_bus, agents, judge, events=events)

    assert result.status == "succeeded", result.error
    report = result.report
    assert report is not None
    assert [c.text for c in report.claims] == [LFP_CLAIM, SODIUM_CLAIM]
    assert [c.text for c in report.removed_claims] == [PLANTED_CLAIM]
    assert "## Removed claims" in (result.report_markdown or "")
    assert PLANTED_CLAIM in (result.report_markdown or "")

    # Flagged on the first draft and on both corrections, then removed.
    flagged = of_type(events, EventType.CLAIM_FLAGGED)
    assert [e.payload["claim"] for e in flagged] == [PLANTED_CLAIM] * 3
    assert {e.payload["verdict"] for e in flagged} == {"contradicted"}
    assert [e.payload["attempt"] for e in of_type(events, EventType.CORRECTION)] == [1, 2]
    assert result.metrics["corrections"] == 2
    assert result.metrics["claims_flagged"] == 3
    assert result.metrics["claims_removed"] == 1
    assert result.judge == "fake-judge"

    # The Analyzer got specific feedback naming the claim and the reason.
    analyzer_calls = calls_for(agents, "Analyzer")
    assert len(analyzer_calls) == 3
    retry_prompt = "\n".join(m.content for m in analyzer_calls[1])
    assert FEEDBACK_HEADER in retry_prompt
    assert PLANTED_CLAIM in retry_prompt and "says nothing about price" in retry_prompt

    # The judge sees each claim with the snippet it cites; claims without evidence skip the LLM.
    assert len(judge.calls) == 3
    assert "Sodium-ion batteries keep their capacity" in judge.calls[0][-1].content
    assert result.metrics["llm_calls"] == len(agents.calls) + len(judge.calls) == 9


async def test_claim_fixed_after_feedback_needs_one_correction(memory_bus: MemoryBus) -> None:
    await ingest_documents(memory_bus)
    events = EventLog()

    result = await run(memory_bus, FakeLLM(agents_script(fix_on_feedback=True)), events=events)

    assert result.status == "succeeded", result.error
    assert result.report is not None
    assert [c.text for c in result.report.claims] == [LFP_CLAIM, SODIUM_CLAIM]
    assert result.report.removed_claims == []
    assert result.metrics["corrections"] == 1
    assert len(of_type(events, EventType.CLAIM_FLAGGED)) == 1


async def test_zero_corrections_removes_the_claim_straight_away(memory_bus: MemoryBus) -> None:
    await ingest_documents(memory_bus)
    agents = FakeLLM(agents_script())

    result = await run(memory_bus, agents, max_corrections=0)

    assert result.report is not None
    assert [c.text for c in result.report.removed_claims] == [PLANTED_CLAIM]
    assert result.metrics["corrections"] == 0
    assert len(calls_for(agents, "Analyzer")) == 1


async def test_without_validation_the_draft_is_kept_as_written(memory_bus: MemoryBus) -> None:
    await ingest_documents(memory_bus)
    judge = FakeLLM(judge_script, model="fake-judge")
    events = EventLog()

    result = await run(memory_bus, FakeLLM(agents_script()), judge, validation=False, events=events)

    assert result.status == "succeeded", result.error
    assert result.report is not None
    assert [c.text for c in result.report.claims] == [LFP_CLAIM, SODIUM_CLAIM, PLANTED_CLAIM]
    assert judge.calls == []
    assert result.judge is None
    assert of_type(events, EventType.CLAIM_FLAGGED) == []


async def test_run_records_evidence_events_and_tool_use(memory_bus: MemoryBus) -> None:
    await ingest_documents(memory_bus)
    agents = FakeLLM(agents_script(fix_on_feedback=True))
    events = EventLog()

    result = await run(memory_bus, agents, events=events)

    # Evidence: one record per real finding (the invented E99 is ignored), stored on the bus.
    assert sorted(e.source for e in result.evidence) == ["lfp.txt", "sodium.txt"]
    assert await memory_bus.get_evidence("run-1") == result.evidence
    sodium_id = next(e.id for e in result.evidence if e.source == "sodium.txt")

    # The Analyzer's prompt includes the source the Researcher found with the tool.
    assert "Sodium-ion handles cold." in calls_for(agents, "Analyzer")[0][1].content
    [tool_event] = of_type(events, EventType.TOOL_CALLED)
    assert tool_event.payload["query"] == "sodium-ion freezing cold weather"
    assert sodium_id in tool_event.payload["evidence_ids"]

    # The Reporter only sees validated claims.
    reporter_prompt = calls_for(agents, "Reporter")[0][1].content
    assert LFP_CLAIM in reporter_prompt and PLANTED_CLAIM not in reporter_prompt

    types = events.types()
    assert types[0] == EventType.RUN_STARTED and types[-1] == EventType.RUN_FINISHED
    assert events.events[0].payload["judge"] == "fake-judge"
    started = [e.agent for e in of_type(events, EventType.AGENT_STARTED)]
    assert started == ["researcher", "analyzer", "validator", "analyzer", "validator", "reporter"]
    finished = [e.agent for e in of_type(events, EventType.AGENT_FINISHED)]
    assert finished == ["researcher", "analyzer", "validator", "reporter"]
    assert len(of_type(events, EventType.LLM_CALL)) == result.metrics["llm_calls"]
    assert set(result.agent_outputs) == {"researcher", "analyzer", "reporter"}


async def test_unparseable_draft_gets_one_output_fixing_attempt(memory_bus: MemoryBus) -> None:
    await ingest_documents(memory_bus)
    agents = FakeLLM(agents_script(analyzer_output="Final Answer: LFP is best, trust me."))

    result = await run(memory_bus, agents, retrieval_k=3)

    assert result.status == "succeeded", result.error
    assert result.metrics["draft_fix_attempts"] == 1
    assert result.report is not None
    assert [c.text for c in result.report.claims] == [LFP_CLAIM]


async def test_unparseable_reporter_output_falls_back_to_the_question(
    memory_bus: MemoryBus,
) -> None:
    await ingest_documents(memory_bus)
    agents = FakeLLM(agents_script(fix_on_feedback=True, reporter_output=final({"x": 1})))

    result = await run(memory_bus, agents)

    assert result.report is not None
    assert result.report.title == QUESTION
    assert result.report.recommendation == "Choose LFP."
    assert len(result.report.claims) == 2


async def test_unusable_research_output_falls_back_to_retrieved_sources(
    memory_bus: MemoryBus,
) -> None:
    await ingest_documents(memory_bus)
    agents = FakeLLM(agents_script(fix_on_feedback=True, researcher_output=final({"x": 1})))

    result = await run(memory_bus, agents, retrieval_k=3)

    assert result.status == "succeeded", result.error
    assert sorted(e.source for e in result.evidence) == ["lfp.txt", "nmc.txt", "sodium.txt"]


async def test_llm_failure_returns_a_failed_result(memory_bus: MemoryBus) -> None:
    await ingest_documents(memory_bus)

    def broken(messages: Sequence[Message]) -> str:
        raise LLMError("Cannot reach Ollama at http://ollama.test")

    events = EventLog()
    result = await run(memory_bus, FakeLLM(broken), events=events)

    assert result.status == "failed"
    assert result.error is not None and "Cannot reach Ollama" in result.error
    assert EventType.ERROR in events.types()
    assert events.events[-1].payload["status"] == "failed"


def test_hierarchical_mode_needs_a_manager_definition(memory_bus: MemoryBus) -> None:
    specs = load_agent_specs()
    del specs["manager"]

    CrewAIOrchestrator(FakeLLM(), memory_bus, specs)  # sequential doesn't need one
    with pytest.raises(ValueError, match="manager"):
        CrewAIOrchestrator(FakeLLM(), memory_bus, specs, mode="hierarchical")


def test_all_four_agent_definitions_are_required(memory_bus: MemoryBus) -> None:
    specs = load_agent_specs()
    del specs["validator"]

    with pytest.raises(ValueError, match="validator"):
        CrewAIOrchestrator(FakeLLM(), memory_bus, specs)
    with pytest.raises(ValueError, match="validator"):
        AutoGenOrchestrator(FakeLLM(), memory_bus, specs)


# The same scripted agents through all three engine/mode combinations (Phase 4 done-when).

COMBINATIONS = [("crewai", "sequential"), ("crewai", "hierarchical"), ("autogen", "sequential")]
COMBO_IDS = [f"{engine}-{mode}" for engine, mode in COMBINATIONS]


def with_manager(script: Script) -> Script:
    """Adds a Manager that delegates the whole task to its coworker and returns their answer."""

    def respond(messages: Sequence[Message]) -> str:
        if not messages[0].content.startswith("You are Manager"):
            return script(messages)
        for message in reversed(messages):
            if message.role == "assistant" and "\nObservation:" in message.content:
                answer = message.content.split("\nObservation:", 1)[1].strip()
                return f"Thought: I now know the final answer\nFinal Answer: {answer}"
        request = messages[1].content
        match = re.search(r"Delegate this task to the (\w+)", request)
        assert match is not None, request[:200]
        action = {"task": request, "context": "", "coworker": match.group(1)}
        return (
            f"Thought: this belongs to the {match.group(1)}.\n"
            "Action: delegate_work_to_coworker\n"
            f"Action Input: {json.dumps(action)}"
        )

    return respond


async def run_combo(
    combo: tuple[str, str],
    bus: MemoryBus,
    agents: FakeLLM,
    judge: FakeLLM,
    *,
    validation: bool = True,
    events: EventLog | None = None,
    cache: CacheSettings | None = None,
    question: str = QUESTION,
    run_id: str = "run-1",
) -> RunResult:
    engine, mode = combo
    common = {
        "cache": cache,
        "judge_llm": judge,
        "judge_name": "fake-judge",
        "max_corrections": 2,
        "retrieval_k": 2,
        "tool_k": 3,
    }
    orchestrator: CrewAIOrchestrator | AutoGenOrchestrator
    if engine == "autogen":
        orchestrator = AutoGenOrchestrator(agents, bus, load_agent_specs(), **common)
    else:
        orchestrator = CrewAIOrchestrator(agents, bus, load_agent_specs(), mode=mode, **common)
    request = RunRequest(question=question, engine=engine, mode=mode, validation=validation)
    return await orchestrator.run(run_id, request, events or EventLog())


@pytest.mark.parametrize("combo", COMBINATIONS, ids=COMBO_IDS)
async def test_every_engine_flags_and_removes_the_planted_claim(
    memory_bus: MemoryBus, combo: tuple[str, str]
) -> None:
    await ingest_documents(memory_bus)
    agents = FakeLLM(with_manager(agents_script()))
    judge = FakeLLM(judge_script, model="fake-judge")
    events = EventLog()

    result = await run_combo(combo, memory_bus, agents, judge, events=events)

    assert result.status == "succeeded", result.error
    assert result.report is not None
    assert [c.text for c in result.report.claims] == [LFP_CLAIM, SODIUM_CLAIM]
    assert [c.text for c in result.report.removed_claims] == [PLANTED_CLAIM]
    assert result.report.title == "Battery for a budget scooter"
    assert result.metrics["corrections"] == 2
    assert len(of_type(events, EventType.CLAIM_FLAGGED)) == 3
    assert len(judge.calls) == 3
    assert result.judge == "fake-judge"
    # The Researcher's tool call found the third document in every engine.
    assert sorted(e.source for e in result.evidence) == ["lfp.txt", "sodium.txt"]
    assert len(of_type(events, EventType.TOOL_CALLED)) == 1
    # Every LLM call is metered and emitted, whichever engine made it.
    assert result.metrics["llm_calls"] == len(agents.calls) + len(judge.calls)
    assert len(of_type(events, EventType.LLM_CALL)) == result.metrics["llm_calls"]
    assert events.events[0].payload["engine"] == combo[0]


@pytest.mark.parametrize("combo", COMBINATIONS, ids=COMBO_IDS)
async def test_every_engine_accepts_a_corrected_draft(
    memory_bus: MemoryBus, combo: tuple[str, str]
) -> None:
    await ingest_documents(memory_bus)
    agents = FakeLLM(with_manager(agents_script(fix_on_feedback=True)))
    events = EventLog()

    result = await run_combo(
        combo, memory_bus, agents, FakeLLM(judge_script, model="fake-judge"), events=events
    )

    assert result.status == "succeeded", result.error
    assert result.report is not None
    assert [c.text for c in result.report.claims] == [LFP_CLAIM, SODIUM_CLAIM]
    assert result.report.removed_claims == []
    assert result.metrics["corrections"] == 1
    started = [e.agent for e in of_type(events, EventType.AGENT_STARTED)]
    workers = [agent for agent in started if agent != "manager"]
    assert workers == ["researcher", "analyzer", "validator", "analyzer", "validator", "reporter"]
    assert ("manager" in started) == (combo[1] == "hierarchical")


@pytest.mark.parametrize("combo", COMBINATIONS, ids=COMBO_IDS)
async def test_every_engine_can_skip_validation(
    memory_bus: MemoryBus, combo: tuple[str, str]
) -> None:
    await ingest_documents(memory_bus)
    judge = FakeLLM(judge_script, model="fake-judge")

    result = await run_combo(
        combo, memory_bus, FakeLLM(with_manager(agents_script())), judge, validation=False
    )

    assert result.status == "succeeded", result.error
    assert result.report is not None
    assert [c.text for c in result.report.claims] == [LFP_CLAIM, SODIUM_CLAIM, PLANTED_CLAIM]
    assert judge.calls == []
    assert result.judge is None


async def test_hierarchical_workers_carry_their_brief_in_the_backstory(
    memory_bus: MemoryBus,
) -> None:
    await ingest_documents(memory_bus)
    agents = FakeLLM(with_manager(agents_script(fix_on_feedback=True)))

    await run_combo(
        ("crewai", "hierarchical"), memory_bus, agents, FakeLLM(judge_script, model="fake-judge")
    )

    analyzer_system = calls_for(agents, "Analyzer")[0][0].content
    assert "Your brief for this run" in analyzer_system
    assert "Sodium-ion handles cold." in analyzer_system  # refreshed after the Researcher finished


async def test_autogen_team_stops_when_the_reporter_speaks(memory_bus: MemoryBus) -> None:
    await ingest_documents(memory_bus)
    agents = FakeLLM(agents_script(fix_on_feedback=True))
    events = EventLog()

    result = await run_combo(
        ("autogen", "sequential"),
        memory_bus,
        agents,
        FakeLLM(judge_script, model="fake-judge"),
        events=events,
    )

    finished = [e.agent for e in of_type(events, EventType.AGENT_FINISHED)]
    assert finished == ["researcher", "analyzer", "validator", "analyzer", "validator", "reporter"]
    assert result.agent_outputs["validator"].startswith("APPROVED")
    assert len(calls_for(agents, "Reporter")) == 1


def lazy_manager(script: Script, *, delegates_when_told: bool) -> Script:
    """A Manager that answers tasks itself, like Mistral did in a real hierarchical run."""
    delegating = with_manager(script)

    def respond(messages: Sequence[Message]) -> str:
        if not messages[0].content.startswith("You are Manager"):
            return script(messages)
        request = messages[1].content
        retry = "You answered this task yourself" in request or "Previous attempt" in request
        if delegates_when_told and retry:
            return delegating(messages)
        if "Delegate this task to the Researcher" in request:
            return final({"findings": []})
        if "Delegate this task to the Analyzer" in request:
            return final(
                {"claims": [{"text": LFP_CLAIM, "evidence_ids": ["E1"]}], "recommendation": "LFP"}
            )
        return final({"title": "Direct answer", "summary": "", "recommendation": "LFP"})

    return respond


async def test_a_manager_that_answers_itself_is_sent_back_to_delegate(
    memory_bus: MemoryBus,
) -> None:
    await ingest_documents(memory_bus)
    agents = FakeLLM(lazy_manager(agents_script(fix_on_feedback=True), delegates_when_told=True))
    events = EventLog()

    result = await run_combo(
        ("crewai", "hierarchical"),
        memory_bus,
        agents,
        FakeLLM(judge_script, model="fake-judge"),
        events=events,
    )

    assert result.status == "succeeded", result.error
    assert result.metrics["manager_answered_directly"] == 0
    started = {e.agent for e in of_type(events, EventType.AGENT_STARTED)}
    assert {"researcher", "analyzer", "reporter"} <= started
    assert result.report is not None
    assert [c.text for c in result.report.claims] == [LFP_CLAIM, SODIUM_CLAIM]


async def test_a_manager_that_never_delegates_is_counted(memory_bus: MemoryBus) -> None:
    await ingest_documents(memory_bus)
    agents = FakeLLM(lazy_manager(agents_script(), delegates_when_told=False))
    events = EventLog()

    result = await run_combo(
        ("crewai", "hierarchical"),
        memory_bus,
        agents,
        FakeLLM(judge_script, model="fake-judge"),
        events=events,
    )

    assert result.status == "succeeded", result.error
    assert result.metrics["manager_answered_directly"] == 3
    started = {e.agent for e in of_type(events, EventType.AGENT_STARTED)}
    assert started.isdisjoint({"researcher", "analyzer", "reporter"})
    assert result.report is not None
    assert result.report.title == "Direct answer"


@pytest.mark.parametrize("combo", COMBINATIONS, ids=COMBO_IDS)
@pytest.mark.parametrize(
    "repeat_question",
    [QUESTION, "Which battery chemistry suits a cheap e-scooter?"],
    ids=["same-question", "similar-question"],
)
async def test_a_repeat_or_similar_question_is_answered_from_memory(
    memory_bus: MemoryBus, combo: tuple[str, str], repeat_question: str
) -> None:
    await ingest_documents(memory_bus)
    cache = CacheSettings(threshold=0.92)

    def agents() -> FakeLLM:
        return FakeLLM(with_manager(agents_script(fix_on_feedback=True)))

    first = await run_combo(
        combo, memory_bus, agents(), FakeLLM(judge_script, model="fake-judge"), cache=cache
    )
    events = EventLog()
    second_agents, second_judge = agents(), FakeLLM(judge_script, model="fake-judge")
    second = await run_combo(
        combo,
        memory_bus,
        second_agents,
        second_judge,
        cache=cache,
        events=events,
        question=repeat_question,
        run_id="run-2",
    )

    assert first.metrics["memory_hits"] == 0
    assert first.metrics["llm_calls"] > 0
    # Every sub-task repeats, so nothing reaches a model the second time.
    assert second.metrics["llm_calls"] == 0
    assert second_agents.calls == [] and second_judge.calls == []
    assert second.metrics["memory_hits"] == first.metrics["llm_calls"]
    assert len(of_type(events, EventType.MEMORY_HIT)) == second.metrics["memory_hits"]
    assert of_type(events, EventType.LLM_CALL) == []
    assert second.report is not None and first.report is not None
    assert second.report.claims == first.report.claims


async def test_without_the_cache_a_repeat_calls_the_models_again(memory_bus: MemoryBus) -> None:
    await ingest_documents(memory_bus)
    agents = FakeLLM(agents_script(fix_on_feedback=True))
    combo = ("crewai", "sequential")

    first = await run_combo(combo, memory_bus, agents, FakeLLM(judge_script, model="j"))
    second = await run_combo(
        combo, memory_bus, agents, FakeLLM(judge_script, model="j"), run_id="run-2"
    )

    assert second.metrics["llm_calls"] == first.metrics["llm_calls"] > 0
    assert second.metrics["memory_hits"] == 0
