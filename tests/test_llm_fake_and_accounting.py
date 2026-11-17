import math
from collections.abc import Sequence

import pytest

from agentflow.llm.accounting import MeteredClient, RunMeter
from agentflow.llm.base import Embedder, LLMClient, LLMError, LLMResponse, Message
from agentflow.llm.fake import FakeEmbedder, FakeLLM
from agentflow.llm.ollama import OllamaClient

USER_HI = [Message(role="user", content="hi there")]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


async def test_fake_llm_returns_scripted_responses_in_order_then_fails() -> None:
    llm = FakeLLM(["first", "second"])

    assert (await llm.complete(USER_HI)).text == "first"
    assert (await llm.complete(USER_HI)).text == "second"
    with pytest.raises(LLMError, match="no scripted response"):
        await llm.complete(USER_HI)
    assert len(llm.calls) == 3


async def test_fake_llm_responder_sees_the_messages() -> None:
    llm = FakeLLM(lambda messages: messages[-1].content.upper())

    assert (await llm.complete(USER_HI)).text == "HI THERE"


async def test_fake_llm_counts_words_as_tokens() -> None:
    response = await FakeLLM(["one two three"]).complete(USER_HI)

    assert (response.tokens_in, response.tokens_out) == (2, 3)


async def test_fake_embedder_is_deterministic_and_unit_length() -> None:
    first, second = FakeEmbedder(), FakeEmbedder()

    [a] = await first.embed(["lithium iron phosphate"])
    [b] = await second.embed(["lithium iron phosphate"])

    assert a == b
    assert math.isclose(math.sqrt(sum(v * v for v in a)), 1.0)


async def test_fake_embedder_puts_related_texts_closer() -> None:
    query, related, unrelated = await FakeEmbedder().embed(
        ["cheap lithium battery", "lithium battery cells are cheap", "weather in the alps"]
    )

    assert cosine(query, related) > cosine(query, unrelated)


async def test_fake_embedder_handles_text_without_words() -> None:
    [vector] = await FakeEmbedder().embed(["!!!"])

    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0)


async def test_metered_client_records_every_call() -> None:
    meter = RunMeter()
    client = MeteredClient(FakeLLM(["one two", "three"]), meter)

    await client.complete(USER_HI)
    await client.complete(USER_HI)

    snapshot = meter.snapshot()
    assert snapshot["llm_calls"] == 2
    assert snapshot["tokens_in"] == 4
    assert snapshot["tokens_out"] == 3
    assert client.model == "fake-llm"


def test_run_meter_counts_memory_hits_and_freezes_time_on_stop() -> None:
    meter = RunMeter()
    meter.record(LLMResponse(text="x", model="m", tokens_in=5, tokens_out=7))
    meter.record_memory_hit()
    meter.record_memory_hit()
    meter.stop()

    frozen = meter.seconds
    assert frozen >= 0
    assert meter.seconds == frozen
    assert meter.snapshot() == {
        "llm_calls": 1,
        "tokens_in": 5,
        "tokens_out": 7,
        "memory_hits": 2,
        "seconds": round(frozen, 3),
    }


def test_clients_satisfy_the_protocols() -> None:
    ollama = OllamaClient("http://ollama.test", "mistral:7b-instruct", "nomic-embed-text")

    assert isinstance(FakeLLM(), LLMClient)
    assert isinstance(MeteredClient(FakeLLM(), RunMeter()), LLMClient)
    assert isinstance(ollama, LLMClient)
    assert isinstance(ollama, Embedder)
    assert isinstance(FakeEmbedder(), Embedder)
