"""Per-run metrics: LLM calls, tokens, memory hits and wall-clock seconds (spec §4.3)."""

import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

from agentflow.llm.base import LLMClient, LLMResponse, Message


@dataclass
class RunMeter:
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    memory_hits: int = 0
    _started: float = field(default_factory=time.perf_counter, repr=False)
    _stopped: float | None = field(default=None, repr=False)

    def record(self, response: LLMResponse) -> None:
        self.llm_calls += 1
        self.tokens_in += response.tokens_in
        self.tokens_out += response.tokens_out

    def record_memory_hit(self) -> None:
        self.memory_hits += 1

    def stop(self) -> None:
        if self._stopped is None:
            self._stopped = time.perf_counter()

    @property
    def seconds(self) -> float:
        end = self._stopped if self._stopped is not None else time.perf_counter()
        return end - self._started

    def snapshot(self) -> dict[str, float | int]:
        return {
            "llm_calls": self.llm_calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "memory_hits": self.memory_hits,
            "seconds": round(self.seconds, 3),
        }


class CallbackClient:
    """Wraps any LLMClient and awaits `on_response` after every completion (e.g. to emit events)."""

    def __init__(
        self, inner: LLMClient, on_response: Callable[[LLMResponse], Awaitable[None]]
    ) -> None:
        self.inner = inner
        self.on_response = on_response

    @property
    def model(self) -> str:
        return self.inner.model

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        stop: Sequence[str] | None = None,
    ) -> LLMResponse:
        response = await self.inner.complete(
            messages, json_mode=json_mode, temperature=temperature, stop=stop
        )
        await self.on_response(response)
        return response


class MeteredClient:
    """Wraps any LLMClient and records every completion on a RunMeter."""

    def __init__(self, inner: LLMClient, meter: RunMeter) -> None:
        self.inner = inner
        self.meter = meter

    @property
    def model(self) -> str:
        return self.inner.model

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        stop: Sequence[str] | None = None,
    ) -> LLMResponse:
        response = await self.inner.complete(
            messages, json_mode=json_mode, temperature=temperature, stop=stop
        )
        self.meter.record(response)
        return response
