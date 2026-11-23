"""End-to-end run of the real CrewAI pipeline with a scripted FakeLLM (no network)."""

import json
import re
from collections.abc import Callable, Sequence

import pytest

from agentflow.agents.loader import load_agent_specs
from agentflow.events import EventLog, EventType
from agentflow.llm.base import LLMError, Message
from agentflow.llm.fake import FakeLLM
from agentflow.memory.bus import MemoryBus
from agentflow.memory.ingest import chunk_document
from agentflow.orchestration.base import RunRequest
from agentflow.orchestration.crewai_engine import CrewAIOrchestrator

QUESTION = "Which battery chemistry suits a cheap scooter?"

DOCUMENTS = {
    "lfp.txt": "Lithium iron phosphate cells are cheap and safe for budget scooters.",
    "nmc.txt": "Nickel manganese cobalt cells are dense but cost more for scooters.",
    "sodium.txt": "Sodium-ion batteries keep their capacity in freezing cold weather.",
}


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


def pipeline_script(*, reporter_output: str | None = None) -> Callable[[Sequence[Message]], str]:
    def respond(messages: Sequence[Message]) -> str:
        system = messages[0].content
        ids = ids_by_file(messages)
        if system.startswith("You are Researcher"):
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
        claims = [
            {"text": "LFP is the cheap, safe choice.", "evidence_ids": [ids["lfp.txt"]]},
            {
                "text": "Sodium-ion copes with freezing weather.",
                "evidence_ids": [ids["sodium.txt"]],
            },
            {"text": "Scooters run on moonlight.", "evidence_ids": ["E99"]},
        ]
        if system.startswith("You are Analyzer"):
            return final({"claims": claims, "recommendation": "Choose LFP."})
        if system.startswith("You are Validator"):
            return final(
                {
                    "verdicts": [
                        {"claim_index": 0, "verdict": "supported", "reason": "LFP evidence"},
                        {"claim_index": 1, "verdict": "supported", "reason": "Sodium evidence"},
                        {"claim_index": 2, "verdict": "unsupported", "reason": "No evidence"},
                    ]
                }
            )
        if system.startswith("You are Reporter"):
            if reporter_output is not None:
                return reporter_output
            return final(
                {
                    "title": "Battery for a budget scooter",
                    "summary": "LFP is the best fit.",
                    "claims": claims,
                    "recommendation": "Choose LFP.",
                }
            )
        raise AssertionError(f"Unexpected prompt: {system[:80]}")

    return respond


def orchestrator(llm: FakeLLM, bus: MemoryBus) -> CrewAIOrchestrator:
    # retrieval_k=2 leaves one document for the Researcher's tool call to discover.
    return CrewAIOrchestrator(llm, bus, load_agent_specs(), retrieval_k=2, tool_k=3)


def calls_for(llm: FakeLLM, role: str) -> list[list[Message]]:
    return [call for call in llm.calls if call[0].content.startswith(f"You are {role}")]


async def test_full_sequential_run_produces_a_cited_report(memory_bus: MemoryBus) -> None:
    await ingest_documents(memory_bus)
    llm = FakeLLM(pipeline_script())
    events = EventLog()

    result = await orchestrator(llm, memory_bus).run("run-1", RunRequest(question=QUESTION), events)

    assert result.status == "succeeded", result.error
    report = result.report
    assert report is not None
    assert [claim.text for claim in report.claims] == [
        "LFP is the cheap, safe choice.",
        "Sodium-ion copes with freezing weather.",
    ]
    assert [claim.text for claim in report.removed_claims] == ["Scooters run on moonlight."]

    # Evidence: one record per real finding, stored on the memory bus too.
    assert sorted(e.source for e in result.evidence) == ["lfp.txt", "sodium.txt"]
    assert {e.claim for e in result.evidence} == {
        "LFP cells are cheap and safe.",
        "Sodium-ion handles cold.",
    }
    assert await memory_bus.get_evidence("run-1") == result.evidence

    # Markdown carries citations and lists the cited sources.
    markdown = result.report_markdown or ""
    assert markdown.startswith("# Battery for a budget scooter")
    assert "## Removed claims" in markdown
    sodium_id = next(e.id for e in result.evidence if e.source == "sodium.txt")
    assert f"[{sodium_id}]" in markdown and "## Sources" in markdown

    # The Analyzer's prompt includes the source the Researcher found with the tool.
    [analyzer_call] = calls_for(llm, "Analyzer")
    assert "Sodium-ion handles cold." in analyzer_call[1].content

    # Metrics and events line up with the LLM calls actually made.
    assert result.metrics["llm_calls"] == len(llm.calls) == 5
    assert result.metrics["tokens_in"] > 0
    assert events.types()[0] == EventType.RUN_STARTED
    assert events.types()[-1] == EventType.RUN_FINISHED
    assert events.types().count(EventType.LLM_CALL) == 5
    started = [e.agent for e in events.events if e.type == EventType.AGENT_STARTED]
    finished = [e.agent for e in events.events if e.type == EventType.AGENT_FINISHED]
    assert started == finished == ["researcher", "analyzer", "validator", "reporter"]
    [tool_event] = [e for e in events.events if e.type == EventType.TOOL_CALLED]
    assert tool_event.payload["query"] == "sodium-ion freezing cold weather"
    assert sodium_id in tool_event.payload["evidence_ids"]
    assert set(result.agent_outputs) == {"researcher", "analyzer", "validator", "reporter"}


async def test_unparseable_reporter_output_falls_back_to_the_draft(memory_bus: MemoryBus) -> None:
    await ingest_documents(memory_bus)
    llm = FakeLLM(pipeline_script(reporter_output=final({"not": "a report"})))

    result = await orchestrator(llm, memory_bus).run(
        "run-2", RunRequest(question=QUESTION), EventLog()
    )

    assert result.status == "succeeded"
    assert result.report is not None
    assert result.report.title == QUESTION
    assert result.report.recommendation == "Choose LFP."
    assert len(result.report.claims) == 2
    assert len(result.report.removed_claims) == 1


async def test_unusable_research_output_falls_back_to_retrieved_sources(
    memory_bus: MemoryBus,
) -> None:
    await ingest_documents(memory_bus)
    script = pipeline_script()

    def respond(messages: Sequence[Message]) -> str:
        if messages[0].content.startswith("You are Researcher"):
            return final({"unexpected": True})
        return script(messages)

    llm = FakeLLM(respond)
    result = await CrewAIOrchestrator(llm, memory_bus, load_agent_specs(), retrieval_k=3).run(
        "run-3", RunRequest(question=QUESTION), EventLog()
    )

    assert result.status == "succeeded"
    assert sorted(e.source for e in result.evidence) == ["lfp.txt", "nmc.txt", "sodium.txt"]


async def test_llm_failure_returns_a_failed_result(memory_bus: MemoryBus) -> None:
    await ingest_documents(memory_bus)

    def broken(messages: Sequence[Message]) -> str:
        raise LLMError("Cannot reach Ollama at http://ollama.test")

    events = EventLog()
    result = await orchestrator(FakeLLM(broken), memory_bus).run(
        "run-4", RunRequest(question=QUESTION), events
    )

    assert result.status == "failed"
    assert result.error is not None and "Cannot reach Ollama" in result.error
    assert EventType.ERROR in events.types()
    assert events.types()[-1] == EventType.RUN_FINISHED
    assert events.events[-1].payload["status"] == "failed"


def test_hierarchical_mode_is_not_available_yet(memory_bus: MemoryBus) -> None:
    with pytest.raises(ValueError, match="Phase 4"):
        CrewAIOrchestrator(FakeLLM(), memory_bus, load_agent_specs(), mode="hierarchical")


def test_all_four_agent_definitions_are_required(memory_bus: MemoryBus) -> None:
    specs = load_agent_specs()
    del specs["validator"]

    with pytest.raises(ValueError, match="validator"):
        CrewAIOrchestrator(FakeLLM(), memory_bus, specs)
