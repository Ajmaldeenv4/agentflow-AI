import asyncio
from types import SimpleNamespace

import pytest

from agentflow.llm.base import LLMResponse, Message
from agentflow.llm.fake import FakeLLM
from agentflow.orchestration.crewai_llm import (
    CrewLLMAdapter,
    strip_echoed_tool_reminder,
    to_messages,
    truncate_at_stop,
)


async def test_call_from_a_worker_thread_runs_on_the_loop_and_reports_usage() -> None:
    fake = FakeLLM(["Thought: done\nFinal Answer: hi\nObservation: invented"])
    seen: list[tuple[str | None, int]] = []

    async def hook(role: str | None, response: LLMResponse) -> None:
        seen.append((role, response.tokens_out))

    adapter = CrewLLMAdapter(fake, asyncio.get_running_loop(), on_call=hook)
    adapter.stop = ["\nObservation:"]
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]

    text = await asyncio.to_thread(
        adapter.call, messages, from_agent=SimpleNamespace(role="Researcher")
    )

    assert text == "Thought: done\nFinal Answer: hi"
    assert fake.calls[0] == [
        Message(role="system", content="sys"),
        Message(role="user", content="go"),
    ]
    assert seen == [("Researcher", 7)]  # FakeLLM counts words of the untruncated reply
    usage = adapter.get_token_usage_summary()
    assert usage.successful_requests == 1
    assert usage.completion_tokens == 7


async def test_call_on_the_event_loop_thread_is_refused() -> None:
    adapter = CrewLLMAdapter(FakeLLM(["x"]), asyncio.get_running_loop())

    with pytest.raises(RuntimeError, match=r"asyncio\.to_thread"):
        adapter.call("hello")


async def test_acall_runs_directly_on_the_loop() -> None:
    adapter = CrewLLMAdapter(FakeLLM(["async reply"]), asyncio.get_running_loop())

    assert await adapter.acall("hello") == "async reply"


def test_message_conversion() -> None:
    assert to_messages("hi") == [Message(role="user", content="hi")]
    converted = to_messages(
        [
            {"role": "tool", "content": "result"},
            {"role": "assistant", "content": [{"type": "text", "text": "a"}, {"text": "b"}]},
            {"role": "user", "content": None},
        ]
    )
    assert converted == [
        Message(role="user", content="result"),
        Message(role="assistant", content="ab"),
        Message(role="user", content=""),
    ]


@pytest.mark.parametrize(
    ("text", "stop", "expected"),
    [
        ("abc\nObservation: x", ["\nObservation:"], "abc"),
        ("abc", ["\nObservation:"], "abc"),
        ("abc", None, "abc"),
        ("a STOP b HALT", ["HALT", "STOP"], "a "),
    ],
)
def test_truncate_at_stop(text: str, stop: list[str] | None, expected: str) -> None:
    assert truncate_at_stop(text, stop) == expected


async def test_adapter_uses_text_react_and_reports_context_window() -> None:
    adapter = CrewLLMAdapter(FakeLLM(), asyncio.get_running_loop(), context_window=16384)

    assert adapter.supports_function_calling() is False
    assert adapter.supports_stop_words() is True
    assert adapter.get_context_window_size() == 16384
    assert adapter.model == "fake-llm"


def test_an_echoed_crewai_tool_reminder_is_cut_off() -> None:
    reply = (
        'Thought: I now know the final answer\nFinal Answer: {"claims": []}\n\n\n'
        "You ONLY have access to the following tools, and should NEVER make up tools...\n"
        "Final Answer: the final answer to the original input question"
    )

    assert strip_echoed_tool_reminder(reply) == (
        'Thought: I now know the final answer\nFinal Answer: {"claims": []}'
    )
    assert strip_echoed_tool_reminder("plain answer") == "plain answer"
