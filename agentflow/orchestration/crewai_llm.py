"""Lets CrewAI agents use our LLMClient, so token accounting is the same for every engine.

CrewAI calls `call()` synchronously from a worker thread. The adapter hands each request back to
the main event loop, so the shared async clients only ever run on one loop.
"""

import asyncio
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from typing import Any, TypeVar

from crewai import BaseLLM
from pydantic import PrivateAttr

from agentflow.llm.base import LLMClient, LLMResponse, Message

CallHook = Callable[[str | None, LLMResponse], Awaitable[None]]
T = TypeVar("T")

_ROLES = ("system", "user", "assistant")


def run_on_loop(coro: Coroutine[Any, Any, T], loop: asyncio.AbstractEventLoop) -> T:
    """Run `coro` on `loop` from a worker thread and wait for the result."""
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is loop:
        coro.close()
        raise RuntimeError(
            "Blocking call on the event loop thread; run the crew via asyncio.to_thread"
        )
    return asyncio.run_coroutine_threadsafe(coro, loop).result()


def to_messages(messages: str | Sequence[dict[str, Any]]) -> list[Message]:
    if isinstance(messages, str):
        return [Message(role="user", content=messages)]
    converted = []
    for message in messages:
        role = message.get("role", "user")
        converted.append(
            Message(
                role=role if role in _ROLES else "user",
                content=_text(message.get("content")),
            )
        )
    return converted


def _text(content: object) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content)


# CrewAI appends this reminder to some tool results. A model that copies the result back would
# also copy its template line "Final Answer: the final answer to the original input question",
# and CrewAI's parser takes the last "Final Answer:" it sees.
_TOOL_REMINDER = "You ONLY have access to the following tools"


def strip_echoed_tool_reminder(text: str) -> str:
    index = text.find(_TOOL_REMINDER)
    return text if index == -1 else text[:index].rstrip()


def truncate_at_stop(text: str, stop: Sequence[str] | None) -> str:
    if not stop:
        return text
    cut = min((index for s in stop if (index := text.find(s)) != -1), default=len(text))
    return text[:cut]


class CrewLLMAdapter(BaseLLM):
    _client: Any = PrivateAttr()
    _loop: Any = PrivateAttr()
    _on_call: Any = PrivateAttr(default=None)
    _context_window: int = PrivateAttr(default=8192)

    def __init__(
        self,
        client: LLMClient,
        loop: asyncio.AbstractEventLoop,
        *,
        on_call: CallHook | None = None,
        context_window: int = 8192,
        temperature: float | None = 0.2,
    ) -> None:
        super().__init__(model=client.model, temperature=temperature)
        self._client = client
        self._loop = loop
        self._on_call = on_call
        self._context_window = context_window

    def call(
        self,
        messages: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: Any | None = None,
    ) -> str:
        return run_on_loop(self._complete(messages, from_agent), self._loop)

    async def acall(
        self,
        messages: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Any | None = None,
        from_agent: Any | None = None,
        response_model: Any | None = None,
    ) -> str:
        return await self._complete(messages, from_agent)

    async def _complete(
        self, messages: str | Sequence[dict[str, Any]], from_agent: Any | None
    ) -> str:
        stop = list(self.stop) if self.stop else None
        response = await self._client.complete(
            to_messages(messages), temperature=self.temperature, stop=stop
        )
        self._track_token_usage_internal(
            {
                "prompt_tokens": response.tokens_in,
                "completion_tokens": response.tokens_out,
                "total_tokens": response.tokens_in + response.tokens_out,
            }
        )
        if self._on_call is not None:
            await self._on_call(getattr(from_agent, "role", None), response)
        return strip_echoed_tool_reminder(truncate_at_stop(response.text, stop))

    def supports_function_calling(self) -> bool:
        # Mistral-7B is far more reliable with CrewAI's text ReAct format than native tools.
        return False

    def supports_stop_words(self) -> bool:
        return True

    def get_context_window_size(self) -> int:
        return self._context_window
