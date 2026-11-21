"""Provider-neutral LLM types. Every engine (CrewAI, AutoGen, LangChain) talks to these."""

from collections.abc import Sequence
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel

Role = Literal["system", "user", "assistant"]


class Message(BaseModel):
    role: Role
    content: str


class LLMResponse(BaseModel):
    text: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    cached: bool = False  # True when the artifact cache answered instead of the model


class LLMError(RuntimeError):
    """A provider call failed. The message says what went wrong and, if possible, how to fix it."""


@runtime_checkable
class LLMClient(Protocol):
    model: str

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        stop: Sequence[str] | None = None,
    ) -> LLMResponse: ...


@runtime_checkable
class Embedder(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...
