"""Artifact cache: reuse earlier LLM work instead of calling the model again (spec §4.3).

A *sub-task* is one LLM call: its full prompt (agent persona, task, evidence, turn history) with
the run's question masked out. An artifact is reused when the sub-task is identical and either
the question is the same, or its embedding is at least `threshold` similar (cosine) to the cached
one. The artifact must also be newer than the TTL.

Matching the masked prompt exactly is what keeps reuse safe: evidence IDs (E1, E2, ...) are only
meaningful for the exact evidence a prompt listed, so an answer is never reused with a different
evidence list.
"""

import hashlib
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

from agentflow.llm.accounting import RunMeter
from agentflow.llm.base import LLMClient, LLMResponse, Message
from agentflow.memory.bus import MemoryBus

_SPACE = re.compile(r"\s+")

HitHook = Callable[[float], Awaitable[None]]


def normalize(text: str) -> str:
    return _SPACE.sub(" ", text).strip().lower()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class CacheSettings:
    enabled: bool = True
    threshold: float = 0.92
    ttl_seconds: float = 7 * 24 * 3600


@dataclass(frozen=True)
class SubTask:
    template_hash: str  # the prompt with the question masked out
    artifact_id: str  # template + exact question


def sub_task(model: str, messages: Sequence[Message], question: str, json_mode: bool) -> SubTask:
    prompt = normalize("\n".join(f"{m.role}: {m.content}" for m in messages))
    asked = normalize(question)
    masked = prompt.replace(asked, "{question}") if asked else prompt
    template_hash = _sha(f"{model}|json={json_mode}|{masked}")
    return SubTask(template_hash=template_hash, artifact_id=_sha(f"{template_hash}|{asked}"))


@dataclass
class ArtifactCache:
    """One per run: knows the run's question and remembers its embedding."""

    bus: MemoryBus
    question: str
    threshold: float = 0.92
    ttl_seconds: float = 7 * 24 * 3600
    _question_vector: list[float] | None = field(default=None, repr=False)

    async def _vector(self) -> list[float]:
        if self._question_vector is None:
            [self._question_vector] = await self.bus.embedder.embed([self.question])
        return self._question_vector

    async def lookup(self, task: SubTask) -> tuple[LLMResponse, float] | None:
        """A cached response and its similarity, or None."""
        fresh_after = time.time() - self.ttl_seconds
        exact = await self.bus.get_artifact(task.artifact_id)
        if exact is not None and float(exact["created_at"]) >= fresh_after:
            return self._response(exact), 1.0
        found = await self.bus.find_artifact(await self._vector(), task.template_hash, fresh_after)
        if found is not None and found[1] >= self.threshold:
            return self._response(found[0]), found[1]
        return None

    def _response(self, metadata: dict[str, object]) -> LLMResponse:
        text = str(metadata["response"])
        # A reply that quotes the earlier question (a Manager delegating a task, say) must carry
        # this run's question instead, or the next agent would answer the old one.
        earlier = str(metadata.get("question", ""))
        if earlier and earlier != self.question:
            text = text.replace(earlier, self.question)
        # A hit costs no tokens; the original counts stay in the artifact for reporting.
        return LLMResponse(text=text, model=str(metadata["model"]), cached=True)

    async def store(self, task: SubTask, response: LLMResponse) -> None:
        await self.bus.put_artifact(
            task.artifact_id,
            self.question,
            {
                "template_hash": task.template_hash,
                "question": self.question,
                "model": response.model,
                "response": response.text,
                "tokens_in": response.tokens_in,
                "tokens_out": response.tokens_out,
                "created_at": time.time(),
            },
        )


class CachedClient:
    """Wraps an LLMClient: answers from the artifact cache when it can, stores new answers."""

    def __init__(
        self,
        inner: LLMClient,
        cache: ArtifactCache,
        meter: RunMeter,
        *,
        on_hit: HitHook | None = None,
    ) -> None:
        self.inner = inner
        self.cache = cache
        self.meter = meter
        self.on_hit = on_hit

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
        task = sub_task(self.inner.model, messages, self.cache.question, json_mode)
        started = time.perf_counter()
        hit = await self.cache.lookup(task)
        if hit is not None:
            response, similarity = hit
            self.meter.record_memory_hit()
            if self.on_hit is not None:
                await self.on_hit(similarity)
            return response.model_copy(
                update={"latency_ms": (time.perf_counter() - started) * 1000}
            )
        response = await self.inner.complete(
            messages, json_mode=json_mode, temperature=temperature, stop=stop
        )
        await self.cache.store(task, response)
        return response
