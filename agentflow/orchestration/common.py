"""Pieces both engines share, so CrewAI and AutoGen runs are measured and reported the same way."""

import logging
from collections import Counter
from collections.abc import Sequence
from typing import Any, TypeVar

from pydantic import BaseModel

from agentflow.agents.schemas import (
    FORMAT_EXAMPLES,
    Claim,
    Draft,
    OutputParseError,
    ReportProse,
    ResearchOutput,
    parse_json_output,
)
from agentflow.events import Event, EventSink, EventType
from agentflow.llm.accounting import MeteredClient, RunMeter
from agentflow.llm.base import LLMClient, LLMResponse
from agentflow.memory.artifacts import ArtifactCache, CachedClient, CacheSettings
from agentflow.memory.bus import MemoryBus
from agentflow.memory.models import Evidence
from agentflow.orchestration.base import RunRequest, RunResult
from agentflow.orchestration.evidence import EvidenceRegistry
from agentflow.orchestration.report import assemble_report, render_markdown
from agentflow.validation.loop import ValidationLoop
from agentflow.validation.parsers import DraftParser

logger = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)


class Emitter:
    def __init__(self, run_id: str, sink: EventSink) -> None:
        self.run_id = run_id
        self.sink = sink

    async def __call__(
        self,
        event_type: EventType,
        *,
        agent: str | None = None,
        payload: dict[str, Any] | None = None,
        tokens: int = 0,
        latency_ms: float = 0.0,
    ) -> None:
        await self.sink.emit(
            Event(
                run_id=self.run_id,
                type=event_type,
                agent=agent,
                payload=payload or {},
                tokens=tokens,
                latency_ms=latency_ms,
            )
        )


class CallTracker:
    """Emits agent_started when a different agent starts calling the LLM, then llm_call."""

    def __init__(self, emit: Emitter) -> None:
        self.emit = emit
        self.active: str | None = None
        self.calls: Counter[str] = Counter()

    async def record(self, agent: str, response: LLMResponse, purpose: str | None = None) -> None:
        self.calls[agent] += 1
        if agent != self.active:
            self.active = agent
            await self.emit(EventType.AGENT_STARTED, agent=agent)
        if response.cached:
            await self.emit(
                EventType.MEMORY_HIT,
                agent=agent,
                payload={"model": response.model, **({"purpose": purpose} if purpose else {})},
                latency_ms=response.latency_ms,
            )
            return
        payload: dict[str, Any] = {
            "model": response.model,
            "tokens_in": response.tokens_in,
            "tokens_out": response.tokens_out,
        }
        if purpose:
            payload["purpose"] = purpose
        await self.emit(
            EventType.LLM_CALL,
            agent=agent,
            payload=payload,
            tokens=response.tokens_in + response.tokens_out,
            latency_ms=response.latency_ms,
        )


def make_artifact_cache(
    bus: MemoryBus, request: RunRequest, settings: CacheSettings | None
) -> ArtifactCache | None:
    if settings is None or not settings.enabled or not request.use_cache:
        return None
    return ArtifactCache(
        bus, request.question, threshold=settings.threshold, ttl_seconds=settings.ttl_seconds
    )


def metered_client(client: LLMClient, meter: RunMeter, cache: ArtifactCache | None) -> LLMClient:
    """Every engine's clients: metered, and answered from the artifact cache when possible."""
    inner = MeteredClient(client, meter)
    return CachedClient(inner, cache, meter) if cache is not None else inner


def try_parse(raw: str, model: type[M]) -> M | None:
    try:
        return parse_json_output(raw, model)
    except OutputParseError as exc:
        logger.warning("Could not parse %s: %s", model.__name__, exc)
        return None


def record_findings(raw: str, registry: EvidenceRegistry) -> list[Evidence]:
    """Turn the Researcher's findings into Evidence; fall back to the retrieved sources."""
    research = try_parse(raw, ResearchOutput)
    findings = (
        [f for f in research.findings if f.claim.strip() not in FORMAT_EXAMPLES] if research else []
    )
    evidence = registry.record_findings(findings, "researcher")
    if not evidence:
        # Mistral sometimes ignores the format; the retrieved sources still count as evidence.
        evidence = registry.record_sources_as_evidence("researcher")
    return evidence


async def store_evidence(bus: MemoryBus, evidence: Sequence[Evidence]) -> None:
    for item in evidence:
        await bus.add_evidence(item)


def claims_text(claims: Sequence[Claim]) -> str:
    if not claims:
        return "(none yet)"
    return "\n".join(f"- {c.text} [{', '.join(c.evidence_ids)}]" for c in claims)


def build_result(
    *,
    run_id: str,
    question: str,
    registry: EvidenceRegistry,
    reporter_output: str,
    claims: Sequence[Claim],
    removed: Sequence[Claim],
    draft: Draft | None,
    validation: ValidationLoop | None,
    parser: DraftParser | None,
    meter: RunMeter,
    judge: str | None,
    agent_outputs: dict[str, str],
) -> RunResult:
    """The same report, Markdown and metrics for every engine."""
    report = assemble_report(
        question,
        try_parse(reporter_output, ReportProse),
        claims=claims,
        removed=removed,
        draft=draft,
    )
    meter.stop()
    outcome = validation.outcome if validation else None
    metrics: dict[str, float | int] = meter.snapshot() | {
        "corrections": outcome.corrections if outcome else 0,
        "claims_flagged": outcome.flagged_total if outcome else 0,
        "claims_removed": len(removed),
        "draft_fix_attempts": parser.fix_attempts if parser else 0,
    }
    return RunResult(
        run_id=run_id,
        status="succeeded",
        report=report,
        report_markdown=render_markdown(report, registry.evidence),
        evidence=registry.evidence,
        agent_outputs=agent_outputs,
        metrics=metrics,
        judge=judge,
    )


def failed_result(
    run_id: str, exc: Exception, registry: EvidenceRegistry, meter: RunMeter, judge: str | None
) -> RunResult:
    meter.stop()
    logger.error("Run %s failed", run_id, exc_info=exc)
    return RunResult(
        run_id=run_id,
        status="failed",
        evidence=registry.evidence,
        metrics=meter.snapshot(),
        judge=judge,
        error=public_error(exc),
    )


ERROR_CHARS = 300


def public_error(exc: BaseException) -> str:
    """What a failed run shows over the API: the exception's first line, without a traceback.

    Some libraries (AutoGen) put a whole traceback, with file paths, in the message. The server
    log keeps the details.
    """
    message = str(exc).split("Traceback (most recent call last)", 1)[0].strip()
    first = message.splitlines()[0].strip() if message else ""
    text = f"{type(exc).__name__}: {first}" if first else type(exc).__name__
    return text if len(text) <= ERROR_CHARS else text[: ERROR_CHARS - 1] + "…"
