"""Deterministic stand-ins for tests: no network, no model downloads."""

import hashlib
import math
import re
from collections.abc import Callable, Sequence

from agentflow.llm.base import LLMError, LLMResponse, Message

Responder = Callable[[Sequence[Message]], str]

_TOKEN = re.compile(r"[a-z0-9]+")


class FakeLLM:
    """Returns scripted responses in order, or whatever a responder function returns."""

    def __init__(self, responses: Sequence[str] | Responder = (), *, model: str = "fake-llm"):
        self.model = model
        self.calls: list[list[Message]] = []
        self._responder = responses if callable(responses) else None
        self._scripted = [] if callable(responses) else list(responses)

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        stop: Sequence[str] | None = None,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if self._responder is not None:
            text = self._responder(messages)
        elif self._scripted:
            text = self._scripted.pop(0)
        else:
            raise LLMError("FakeLLM has no scripted response left")
        return LLMResponse(
            text=text,
            model=self.model,
            tokens_in=sum(len(m.content.split()) for m in messages),
            tokens_out=len(text.split()),
        )


class FakeEmbedder:
    """Hashed bag-of-words vectors: texts that share words end up close in cosine space."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.calls = 0

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in _TOKEN.findall(text.lower()):
            digest = hashlib.sha1(token.encode(), usedforsecurity=False).digest()
            vector[int.from_bytes(digest[:4], "big") % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:
            vector[0] = 1.0
            return vector
        return [v / norm for v in vector]
