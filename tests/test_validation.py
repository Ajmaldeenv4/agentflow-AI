import json
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agentflow.agents.loader import load_agent_specs
from agentflow.agents.schemas import Claim, Draft, Finding
from agentflow.events import Event, EventLog, EventType
from agentflow.llm.base import LLMError, Message
from agentflow.llm.fake import FakeLLM
from agentflow.llm.langchain_adapter import LangChainChatAdapter, to_messages
from agentflow.memory.models import SearchHit
from agentflow.orchestration.evidence import EvidenceRegistry
from agentflow.validation.judge import ClaimJudge
from agentflow.validation.loop import FEEDBACK_HEADER, ValidationLoop, build_feedback
from agentflow.validation.parsers import DraftParseError, DraftParser

GOOD_DRAFT = {
    "claims": [{"text": "LFP is cheap.", "evidence_ids": ["E1"]}],
    "recommendation": "Use LFP.",
}


def registry() -> EvidenceRegistry:
    reg = EvidenceRegistry("run-1")
    reg.add_hits(
        [
            SearchHit(chunk_id="c1", text="LFP cells are cheap.", source="lfp.txt", score=0.9),
            SearchHit(chunk_id="c2", text="NMC cells are dense.", source="nmc.txt", score=0.8),
        ]
    )
    reg.record_findings(
        [
            Finding(evidence_id="E1", claim="LFP is cheap."),
            Finding(evidence_id="E2", claim="NMC is dense."),
        ],
        "researcher",
    )
    return reg


# DraftParser (LangChain PydanticOutputParser + OutputFixingParser)


async def test_parser_reads_json_wrapped_in_prose() -> None:
    draft = await DraftParser().parse(f"Here it is:\n```json\n{json.dumps(GOOD_DRAFT)}\n```")

    assert draft == Draft.model_validate(GOOD_DRAFT)


async def test_bad_draft_gets_exactly_one_fixing_attempt() -> None:
    fixer = FakeLLM([json.dumps(GOOD_DRAFT)])
    parser = DraftParser(fixer)

    draft = await parser.parse("LFP is best, trust me.")

    assert draft.claims[0].text == "LFP is cheap."
    assert parser.fix_attempts == 1
    [call] = fixer.calls
    assert "LFP is best, trust me." in call[0].content  # the fixer sees the broken completion
    assert "evidence_ids" in call[0].content  # and the format instructions


async def test_draft_still_broken_after_fixing_fails_clearly() -> None:
    parser = DraftParser(FakeLLM(["still not json"]))

    with pytest.raises(DraftParseError, match="even after one OutputFixingParser attempt"):
        await parser.parse("not json")
    assert parser.fix_attempts == 1


async def test_without_a_fixer_a_bad_draft_fails_immediately() -> None:
    with pytest.raises(DraftParseError, match="Draft schema"):
        await DraftParser().parse('{"claims": "nope"}')


def test_format_instructions_describe_the_draft_schema() -> None:
    assert "evidence_ids" in DraftParser().format_instructions()


# LangChain adapter


async def test_langchain_adapter_maps_roles_and_reports_usage() -> None:
    fake = FakeLLM(["fixed output"])
    adapter = LangChainChatAdapter(client=fake)

    message = await adapter.ainvoke(
        [SystemMessage("sys"), HumanMessage("hi"), AIMessage("earlier")], stop=["STOP"]
    )

    assert message.content == "fixed output"
    assert message.usage_metadata is not None
    assert message.usage_metadata["output_tokens"] == 2
    assert fake.calls[0] == [
        Message(role="system", content="sys"),
        Message(role="user", content="hi"),
        Message(role="assistant", content="earlier"),
    ]


def test_langchain_adapter_is_async_only() -> None:
    with pytest.raises(NotImplementedError):
        LangChainChatAdapter(client=FakeLLM(["x"])).invoke("hi")


def test_to_messages_handles_list_content() -> None:
    assert to_messages([HumanMessage(content=[{"type": "text", "text": "a"}])])[0].role == "user"


# ClaimJudge


def judge_with(responses: Sequence[str]) -> tuple[ClaimJudge, FakeLLM]:
    fake = FakeLLM(responses, model="fake-judge")
    return ClaimJudge(fake, load_agent_specs()["validator"], name="fake-judge"), fake


def verdicts(*items: tuple[int, str]) -> str:
    return json.dumps(
        {"verdicts": [{"claim_index": i, "verdict": v, "reason": f"r{i}"} for i, v in items]}
    )


async def test_judge_sends_each_claim_with_its_cited_snippets() -> None:
    judge, fake = judge_with([verdicts((0, "supported"), (1, "contradicted"))])
    draft = Draft(
        claims=[
            Claim(text="LFP is cheap.", evidence_ids=["E1"]),
            Claim(text="NMC is cheap.", evidence_ids=["E2", "E2"]),
        ]
    )

    result = await judge.judge("Which cell?", draft, registry())

    assert [(v.index, v.verdict, v.reason) for v in result] == [
        (0, "supported", "r0"),
        (1, "contradicted", "r1"),
    ]
    assert result[1].evidence_ids == ["E2"]
    prompt = fake.calls[0][-1].content
    assert "Claim 0: LFP is cheap." in prompt
    assert '[E1] lfp.txt: "LFP cells are cheap."' in prompt
    assert fake.calls[0][0].content.startswith("You are Validator")


async def test_claims_citing_no_known_evidence_are_unsupported_without_an_llm_call() -> None:
    judge, fake = judge_with([])
    draft = Draft(claims=[Claim(text="Made up.", evidence_ids=["E9"]), Claim(text="No cite.")])

    result = await judge.judge("Which cell?", draft, registry())

    assert [v.verdict for v in result] == ["unsupported", "unsupported"]
    assert fake.calls == []


async def test_a_claim_the_judge_skips_counts_as_unsupported() -> None:
    judge, _ = judge_with([verdicts((0, "supported"))])
    draft = Draft(
        claims=[Claim(text="A.", evidence_ids=["E1"]), Claim(text="B.", evidence_ids=["E2"])]
    )

    result = await judge.judge("Q?", draft, registry())

    assert [v.verdict for v in result] == ["supported", "unsupported"]
    assert result[1].reason == "The judge gave no verdict."


async def test_unreadable_judge_output_is_retried_once() -> None:
    judge, fake = judge_with(["not json", verdicts((0, "supported"))])
    draft = Draft(claims=[Claim(text="A.", evidence_ids=["E1"])])

    result = await judge.judge("Q?", draft, registry())

    assert result[0].supported
    assert len(fake.calls) == 2
    assert "not valid JSON" in fake.calls[1][-1].content


async def test_judge_gives_up_after_two_unreadable_replies() -> None:
    judge, _ = judge_with(["nope", "still nope"])

    with pytest.raises(LLMError, match="unreadable verdicts twice"):
        await judge.judge("Q?", Draft(claims=[Claim(text="A.", evidence_ids=["E1"])]), registry())


# ValidationLoop


def make_loop(
    judge_responses: Sequence[str], max_corrections: int = 2
) -> tuple[ValidationLoop, EventLog]:
    events = EventLog()
    judge, _ = judge_with(judge_responses)

    async def emit(event_type: EventType, **kwargs: Any) -> None:
        await events.emit(Event(run_id="run-1", type=event_type, **kwargs))

    loop = ValidationLoop(
        question="Which cell?",
        registry=registry(),
        parser=DraftParser(),
        judge=judge,
        emit=emit,
        max_corrections=max_corrections,
    )
    return loop, events


TWO_CLAIMS = json.dumps(
    {
        "claims": [
            {"text": "LFP is cheap.", "evidence_ids": ["E1"]},
            {"text": "NMC is cheap.", "evidence_ids": ["E2"]},
        ]
    }
)


async def test_a_fully_supported_draft_is_accepted_at_once() -> None:
    loop, events = make_loop([verdicts((0, "supported"), (1, "supported"))])

    accepted, result = await loop.check(TWO_CLAIMS)

    assert accepted is True
    assert Draft.model_validate_json(result).claims[1].text == "NMC is cheap."
    assert loop.outcome is not None and loop.outcome.corrections == 0
    assert events.events == []


async def test_a_flagged_claim_sends_the_draft_back_with_feedback() -> None:
    loop, events = make_loop([verdicts((0, "supported"), (1, "contradicted"))])

    accepted, feedback = await loop.check(TWO_CLAIMS)

    assert accepted is False
    assert feedback.startswith(FEEDBACK_HEADER)
    assert 'Claim 1 "NMC is cheap." is contradicted: r1' in feedback
    assert events.types() == [EventType.CLAIM_FLAGGED, EventType.CORRECTION]


async def test_after_the_last_correction_flagged_claims_are_removed() -> None:
    bad = verdicts((0, "supported"), (1, "unsupported"))
    loop, events = make_loop([bad, bad], max_corrections=1)

    first = await loop.check(TWO_CLAIMS)
    second = await loop.check(TWO_CLAIMS)

    assert first[0] is False and second[0] is True
    outcome = loop.outcome
    assert outcome is not None
    assert [c.text for c in outcome.supported_claims] == ["LFP is cheap."]
    assert [c.text for c in outcome.removed_claims] == ["NMC is cheap."]
    assert (outcome.corrections, outcome.flagged_total) == (1, 2)
    assert events.types().count(EventType.CLAIM_FLAGGED) == 2


async def test_an_unparseable_draft_is_sent_back_then_fails_clearly() -> None:
    loop, events = make_loop([], max_corrections=1)

    accepted, message = await loop.check("not json")
    assert accepted is False and "JSON" in message
    assert events.events[0].payload == {"attempt": 1, "reason": "unparseable_draft"}

    with pytest.raises(DraftParseError):
        await loop.check("still not json")


def test_feedback_lists_every_flagged_claim() -> None:
    flagged = [SimpleNamespace(index=2, text="X", verdict="unsupported", reason="Not stated.")]

    text = build_feedback(flagged)  # type: ignore[arg-type]

    assert 'Claim 2 "X" is unsupported: Not stated.' in text
    assert text.endswith("Reply with the complete corrected JSON object.")


async def test_placeholder_text_from_the_format_example_is_unsupported() -> None:
    judge, fake = judge_with([])
    draft = Draft(claims=[Claim(text="One-sentence claim.", evidence_ids=["E1"])])

    [verdict] = await judge.judge("Q?", draft, registry())

    assert verdict.verdict == "unsupported"
    assert "placeholder" in verdict.reason
    assert fake.calls == []
