"""The self-correcting feedback loop (spec §4.4).

Each Analyzer draft is parsed and judged. If a claim isn't supported, the draft goes back with
specific feedback, up to `max_corrections` times. Claims still unsupported after that are removed.
The engine runs `check()` as the Analyzer task's guardrail.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from agentflow.agents.schemas import Claim, Draft
from agentflow.events import EventType
from agentflow.orchestration.evidence import EvidenceRegistry
from agentflow.validation.judge import ClaimJudge, ClaimVerdict
from agentflow.validation.parsers import DraftParseError, DraftParser

Emit = Callable[..., Awaitable[None]]

FEEDBACK_HEADER = "The Validator checked your draft against the evidence. Fix these claims:"


@dataclass
class ValidationOutcome:
    draft: Draft
    verdicts: list[ClaimVerdict]
    corrections: int
    flagged_total: int = 0

    @property
    def supported_claims(self) -> list[Claim]:
        return [
            Claim(text=v.text, evidence_ids=v.evidence_ids) for v in self.verdicts if v.supported
        ]

    @property
    def removed_claims(self) -> list[Claim]:
        return [
            Claim(text=v.text, evidence_ids=v.evidence_ids)
            for v in self.verdicts
            if not v.supported
        ]


def build_feedback(flagged: list[ClaimVerdict]) -> str:
    lines = [FEEDBACK_HEADER]
    for verdict in flagged:
        lines.append(
            f'- Claim {verdict.index} "{verdict.text}" is {verdict.verdict}: {verdict.reason} '
            "Remove it, or rewrite it so the cited evidence states it."
        )
    lines.append(
        "Keep the supported claims unchanged and cite only valid evidence IDs. "
        "Reply with the complete corrected JSON object."
    )
    return "\n".join(lines)


@dataclass
class ValidationLoop:
    question: str
    registry: EvidenceRegistry
    parser: DraftParser
    judge: ClaimJudge
    emit: Emit
    max_corrections: int = 2
    attempts: int = 0
    outcome: ValidationOutcome | None = None
    _flagged_total: int = field(default=0, repr=False)

    async def check(self, raw: str) -> tuple[bool, str]:
        """(True, cleaned draft JSON) accepts the draft; (False, feedback) sends it back."""
        try:
            draft = await self.parser.parse(raw)
        except DraftParseError as exc:
            if self.attempts >= self.max_corrections:
                raise
            self.attempts += 1
            await self.emit(
                EventType.CORRECTION,
                agent="validator",
                payload={"attempt": self.attempts, "reason": "unparseable_draft"},
            )
            return False, f"{exc}\nReply with only the JSON object in the required shape."

        verdicts = await self.judge.judge(self.question, draft, self.registry)
        flagged = [v for v in verdicts if not v.supported]
        self._flagged_total += len(flagged)
        for verdict in flagged:
            await self.emit(
                EventType.CLAIM_FLAGGED,
                agent="validator",
                payload={
                    "attempt": self.attempts,
                    "claim_index": verdict.index,
                    "claim": verdict.text,
                    "verdict": verdict.verdict,
                    "reason": verdict.reason,
                },
            )
        self.outcome = ValidationOutcome(
            draft=draft,
            verdicts=verdicts,
            corrections=self.attempts,
            flagged_total=self._flagged_total,
        )
        if not flagged or self.attempts >= self.max_corrections:
            return True, draft.model_dump_json()

        self.attempts += 1
        feedback = build_feedback(flagged)
        await self.emit(
            EventType.CORRECTION,
            agent="validator",
            payload={"attempt": self.attempts, "flagged": len(flagged), "feedback": feedback},
        )
        return False, feedback
