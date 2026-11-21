"""An AutoGen ChatCompletionClient over our LLMClient, so AutoGen agents use the same models and
token accounting as CrewAI (spec §4.1).

The client is text-only: tools are run by AgentFlow's own agents with a ReAct text format, which
small local models follow far more reliably than native function calling.
"""

from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal

from autogen_core import CancellationToken
from autogen_core.models import (
    AssistantMessage,
    ChatCompletionClient,
    CreateResult,
    LLMMessage,
    ModelCapabilities,  # type: ignore[attr-defined]
    ModelFamily,
    ModelInfo,
    RequestUsage,
    SystemMessage,
    UserMessage,
)
from autogen_core.tools import Tool, ToolSchema
from pydantic import BaseModel

from agentflow.llm.base import LLMClient, LLMResponse, Message

ResponseHook = Callable[[LLMResponse], Awaitable[None]]


def _text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(part for part in content if isinstance(part, str))
    return str(content)


def to_messages(messages: Sequence[LLMMessage]) -> list[Message]:
    converted: list[Message] = []
    for message in messages:
        if isinstance(message, SystemMessage):
            converted.append(Message(role="system", content=message.content))
        elif isinstance(message, UserMessage):
            text = _text(message.content)
            # In a group chat other agents' turns arrive as user messages; name the speaker.
            if message.source and message.source != "user":
                text = f"{message.source}: {text}"
            converted.append(Message(role="user", content=text))
        elif isinstance(message, AssistantMessage):
            converted.append(Message(role="assistant", content=_text(message.content)))
        else:
            converted.append(Message(role="user", content=_text(getattr(message, "content", ""))))
    return converted


class AutoGenClientAdapter(ChatCompletionClient):
    def __init__(self, client: LLMClient, *, context_window: int = 8192) -> None:
        self._client = client
        self._context_window = context_window
        self._last = RequestUsage(prompt_tokens=0, completion_tokens=0)
        self._total = RequestUsage(prompt_tokens=0, completion_tokens=0)

    async def create(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = [],
        tool_choice: Tool | Literal["auto", "required", "none"] = "auto",
        json_output: bool | type[BaseModel] | None = None,
        extra_create_args: Mapping[str, Any] = {},
        cancellation_token: CancellationToken | None = None,
    ) -> CreateResult:
        if tools:
            raise ValueError("AutoGenClientAdapter is text-only; run tools through a ReAct agent")
        response = await self._client.complete(to_messages(messages), json_mode=bool(json_output))
        self._last = RequestUsage(
            prompt_tokens=response.tokens_in, completion_tokens=response.tokens_out
        )
        self._total = RequestUsage(
            prompt_tokens=self._total.prompt_tokens + response.tokens_in,
            completion_tokens=self._total.completion_tokens + response.tokens_out,
        )
        return CreateResult(
            finish_reason="stop", content=response.text, usage=self._last, cached=False
        )

    def create_stream(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Tool | ToolSchema] = [],
        tool_choice: Tool | Literal["auto", "required", "none"] = "auto",
        json_output: bool | type[BaseModel] | None = None,
        extra_create_args: Mapping[str, Any] = {},
        cancellation_token: CancellationToken | None = None,
    ) -> AsyncGenerator[str | CreateResult, None]:
        async def single() -> AsyncGenerator[str | CreateResult, None]:
            yield await self.create(
                messages,
                tools=tools,
                json_output=json_output,
                cancellation_token=cancellation_token,
            )

        return single()

    async def close(self) -> None:
        return None

    def actual_usage(self) -> RequestUsage:
        return self._last

    def total_usage(self) -> RequestUsage:
        return self._total

    def count_tokens(
        self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = []
    ) -> int:
        # Rough estimate (4 characters per token); only used for context-window checks.
        return sum(len(m.content) for m in to_messages(messages)) // 4

    def remaining_tokens(
        self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = []
    ) -> int:
        return self._context_window - self.count_tokens(messages)

    @property
    def capabilities(self) -> ModelCapabilities:  # deprecated in AutoGen, still abstract
        return ModelCapabilities(vision=False, function_calling=False, json_output=True)

    @property
    def model_info(self) -> ModelInfo:
        return ModelInfo(
            vision=False,
            function_calling=False,
            json_output=True,
            family=ModelFamily.UNKNOWN,
            structured_output=False,
            multiple_system_messages=True,
        )
