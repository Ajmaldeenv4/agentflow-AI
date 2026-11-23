import pytest
from autogen_core.models import AssistantMessage, SystemMessage, UserMessage
from autogen_core.tools import FunctionTool

from agentflow.llm.base import Message
from agentflow.llm.fake import FakeLLM
from agentflow.orchestration.autogen_client import AutoGenClientAdapter, to_messages
from agentflow.orchestration.autogen_engine import final_answer, parse_action


def test_group_chat_messages_name_the_speaker() -> None:
    converted = to_messages(
        [
            SystemMessage(content="You are Analyzer."),
            UserMessage(content="Question: Which cell?", source="user"),
            UserMessage(content="[E1] lfp.txt", source="researcher"),
            AssistantMessage(content='{"claims": []}', source="analyzer"),
        ]
    )

    assert converted == [
        Message(role="system", content="You are Analyzer."),
        Message(role="user", content="Question: Which cell?"),
        Message(role="user", content="researcher: [E1] lfp.txt"),
        Message(role="assistant", content='{"claims": []}'),
    ]


async def test_create_returns_text_and_tracks_usage() -> None:
    fake = FakeLLM(["one two three", "four"])
    client = AutoGenClientAdapter(fake)

    first = await client.create([UserMessage(content="hi there", source="user")])
    await client.create([UserMessage(content="again", source="user")], json_output=True)

    assert first.content == "one two three"
    assert first.finish_reason == "stop"
    assert (first.usage.prompt_tokens, first.usage.completion_tokens) == (2, 3)
    assert client.actual_usage().completion_tokens == 1
    assert client.total_usage().completion_tokens == 4
    assert client.model_info["function_calling"] is False


async def test_streaming_yields_the_single_result() -> None:
    client = AutoGenClientAdapter(FakeLLM(["streamed"]))
    messages = [UserMessage(content="x", source="user")]

    chunks = [chunk async for chunk in client.create_stream(messages)]

    assert len(chunks) == 1
    assert chunks[0].content == "streamed"  # type: ignore[union-attr]


async def test_native_tools_are_refused() -> None:
    def search(query: str) -> str:
        return query

    tool = FunctionTool(search, description="search")

    with pytest.raises(ValueError, match="text-only"):
        await AutoGenClientAdapter(FakeLLM(["x"])).create(
            [UserMessage(content="x", source="user")], tools=[tool]
        )


def test_token_estimates_leave_room_in_the_context_window() -> None:
    client = AutoGenClientAdapter(FakeLLM(), context_window=100)
    messages = [UserMessage(content="x" * 40, source="user")]

    assert client.count_tokens(messages) == 10
    assert client.remaining_tokens(messages) == 90


ACTION = 'Thought: look\nAction: search_documents\nAction Input: {"query": "lfp"}'


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (ACTION, ("search_documents", "lfp")),
        ("Thought: done\nFinal Answer: {}", None),
        ("Action: search_documents\nAction Input: {not json}", None),
        ("just text", None),
    ],
)
def test_react_actions_are_parsed(text: str, expected: tuple[str, str] | None) -> None:
    assert parse_action(text) == expected


def test_final_answer_strips_the_react_prefix() -> None:
    assert final_answer('Thought: ok\nFinal Answer: {"a": 1}') == '{"a": 1}'
    assert final_answer('{"a": 1}') == '{"a": 1}'
