from agentflow.llm.accounting import MeteredClient, RunMeter
from agentflow.llm.base import Message
from agentflow.llm.fake import FakeLLM
from agentflow.memory.artifacts import (
    ArtifactCache,
    CachedClient,
    CacheSettings,
    normalize,
    sub_task,
)
from agentflow.memory.bus import MemoryBus
from agentflow.orchestration.base import RunRequest
from agentflow.orchestration.common import make_artifact_cache

QUESTION = "Which battery chemistry suits a cheap scooter?"
SIMILAR = "Which battery chemistry suits a cheap e-scooter?"
DIFFERENT = "How do solar panels work at night?"


def prompt(question: str, evidence: str = "[E1] lfp.txt: LFP is cheap.") -> list[Message]:
    return [
        Message(role="system", content="You are Analyzer."),
        Message(role="user", content=f"Question: {question}\n\nEvidence:\n{evidence}"),
    ]


def client_for(
    bus: MemoryBus, question: str, *, threshold: float = 0.92, ttl: float = 3600
) -> tuple[CachedClient, FakeLLM, RunMeter]:
    fake = FakeLLM(lambda messages: f"answer {len(messages)}")
    meter = RunMeter()
    cache = ArtifactCache(bus, question, threshold=threshold, ttl_seconds=ttl)
    return CachedClient(MeteredClient(fake, meter), cache, meter), fake, meter


def test_the_question_is_masked_out_of_the_sub_task() -> None:
    a = sub_task("m", prompt(QUESTION), QUESTION, json_mode=False)
    b = sub_task("m", prompt(SIMILAR), SIMILAR, json_mode=False)
    c = sub_task("m", prompt(QUESTION, evidence="[E1] nmc.txt"), QUESTION, json_mode=False)

    assert a.template_hash == b.template_hash  # same sub-task, different question
    assert a.artifact_id != b.artifact_id
    assert a.template_hash != c.template_hash  # different evidence is a different sub-task
    assert sub_task("other", prompt(QUESTION), QUESTION, False).template_hash != a.template_hash
    assert sub_task("m", prompt(QUESTION), QUESTION, True).template_hash != a.template_hash


def test_normalize_collapses_case_and_whitespace() -> None:
    assert normalize("  Which\n Battery  ") == "which battery"


async def test_repeating_a_sub_task_is_answered_from_the_cache(memory_bus: MemoryBus) -> None:
    first, first_llm, _ = client_for(memory_bus, QUESTION)
    original = await first.complete(prompt(QUESTION))

    again, again_llm, meter = client_for(memory_bus, QUESTION)
    cached = await again.complete(prompt(QUESTION))

    assert cached.cached is True
    assert cached.text == original.text
    assert (cached.tokens_in, cached.tokens_out) == (0, 0)
    assert len(first_llm.calls) == 1
    assert again_llm.calls == []
    assert meter.snapshot()["memory_hits"] == 1
    assert meter.snapshot()["llm_calls"] == 0


async def test_a_similar_question_reuses_the_artifact(memory_bus: MemoryBus) -> None:
    first, _, _ = client_for(memory_bus, QUESTION)
    await first.complete(prompt(QUESTION))

    similar, llm, meter = client_for(memory_bus, SIMILAR)
    response = await similar.complete(prompt(SIMILAR))

    assert response.cached is True
    assert llm.calls == []
    assert meter.memory_hits == 1


async def test_a_different_question_misses(memory_bus: MemoryBus) -> None:
    first, _, _ = client_for(memory_bus, QUESTION)
    await first.complete(prompt(QUESTION))

    different, llm, meter = client_for(memory_bus, DIFFERENT)
    response = await different.complete(prompt(DIFFERENT))

    assert response.cached is False
    assert len(llm.calls) == 1
    assert meter.memory_hits == 0


async def test_different_evidence_never_reuses_an_answer(memory_bus: MemoryBus) -> None:
    first, _, _ = client_for(memory_bus, QUESTION)
    await first.complete(prompt(QUESTION))

    same_question, llm, _ = client_for(memory_bus, QUESTION)
    response = await same_question.complete(prompt(QUESTION, evidence="[E1] nmc.txt: dense"))

    assert response.cached is False
    assert len(llm.calls) == 1


async def test_the_threshold_controls_how_similar_is_similar_enough(memory_bus: MemoryBus) -> None:
    first, _, _ = client_for(memory_bus, QUESTION)
    await first.complete(prompt(QUESTION))

    strict, llm, _ = client_for(memory_bus, SIMILAR, threshold=0.999)
    await strict.complete(prompt(SIMILAR))

    assert len(llm.calls) == 1


async def test_expired_artifacts_are_not_reused(memory_bus: MemoryBus) -> None:
    first, _, _ = client_for(memory_bus, QUESTION)
    await first.complete(prompt(QUESTION))

    stale, llm, _ = client_for(memory_bus, QUESTION, ttl=-1)
    await stale.complete(prompt(QUESTION))

    assert len(llm.calls) == 1


async def test_hits_report_their_similarity(memory_bus: MemoryBus) -> None:
    first, _, _ = client_for(memory_bus, QUESTION)
    await first.complete(prompt(QUESTION))
    seen: list[float] = []

    async def on_hit(similarity: float) -> None:
        seen.append(similarity)

    meter = RunMeter()
    client = CachedClient(
        MeteredClient(FakeLLM(), meter), ArtifactCache(memory_bus, QUESTION), meter, on_hit=on_hit
    )
    await client.complete(prompt(QUESTION))

    assert seen == [1.0]


async def test_clearing_artifacts(memory_bus: MemoryBus) -> None:
    client, _, _ = client_for(memory_bus, QUESTION)
    await client.complete(prompt(QUESTION))
    assert await memory_bus.artifact_count() == 1

    assert await memory_bus.clear_artifacts() == 1
    assert await memory_bus.artifact_count() == 0
    assert await memory_bus.clear_artifacts() == 0


def test_the_cache_can_be_turned_off(memory_bus: MemoryBus) -> None:
    on = RunRequest(question=QUESTION)
    off = RunRequest(question=QUESTION, use_cache=False)

    assert make_artifact_cache(memory_bus, on, CacheSettings()) is not None
    assert make_artifact_cache(memory_bus, off, CacheSettings()) is None
    assert make_artifact_cache(memory_bus, on, CacheSettings(enabled=False)) is None
    assert make_artifact_cache(memory_bus, on, None) is None


async def test_a_reused_reply_carries_the_new_question(memory_bus: MemoryBus) -> None:
    echo = FakeLLM(lambda messages: f"Delegating: {messages[-1].content.splitlines()[0]}")
    meter = RunMeter()
    first = CachedClient(MeteredClient(echo, meter), ArtifactCache(memory_bus, QUESTION), meter)
    original = await first.complete(prompt(QUESTION))
    assert QUESTION in original.text

    similar, _, _ = client_for(memory_bus, SIMILAR)
    reused = await similar.complete(prompt(SIMILAR))

    assert reused.cached is True
    assert reused.text == f"Delegating: Question: {SIMILAR}"
