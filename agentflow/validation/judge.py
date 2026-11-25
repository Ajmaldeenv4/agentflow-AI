"""Judge each claim against the evidence it cites (spec §4.4).

Gemini is the judge when GEMINI_API_KEY is set; otherwise Mistral judges and the run records it.
"""

import json
import logging
from collections.abc import Sequence

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

from agentflow.agents.loader import AgentSpec
from agentflow.agents.schemas import (
    FORMAT_EXAMPLES,
    Draft,
    ValidationOutput,
    VerdictLabel,
    extract_json_block,
)
from agentflow.llm.base import LLMClient, LLMError, Message
from agentflow.memory.models import Evidence
from agentflow.orchestration.evidence import LABEL_CHARS, EvidenceRegistry, quote

logger = logging.getLogger(__name__)

JUDGE_SNIPPET_CHARS = 800


class ClaimVerdict(BaseModel):
    index: int
    text: str
    evidence_ids: list[str]
    verdict: VerdictLabel
    reason: str

    @property
    def supported(self) -> bool:
        return self.verdict == "supported"


def format_claims(claims: Sequence[tuple[int, str, list[Evidence]]]) -> str:
    blocks = []
    for index, text, evidence in claims:
        cited = "\n".join(
            # json.dumps escapes quotes, so a snippet can't close its own quotation.
            f"  [{e.id}] {quote(e.source, LABEL_CHARS)}: "
            f"{json.dumps(quote(e.snippet, JUDGE_SNIPPET_CHARS), ensure_ascii=False)}"
            for e in evidence
        )
        # On one line: a line break would let a claim start a fake "Claim 2:" of its own.
        claim = " ".join(text.split())
        blocks.append(f"Claim {index}: {claim}\nCited evidence:\n{cited}")
    return "\n\n".join(blocks)


class ClaimJudge:
    def __init__(self, client: LLMClient, spec: AgentSpec, *, name: str) -> None:
        self.client = client
        self.spec = spec
        self.name = name
        self._parser = PydanticOutputParser(pydantic_object=ValidationOutput)

    async def judge(
        self, question: str, draft: Draft, registry: EvidenceRegistry
    ) -> list[ClaimVerdict]:
        evidence_by_id = {e.id: e for e in registry.evidence}
        verdicts: dict[int, ClaimVerdict] = {}
        to_check: list[tuple[int, str, list[Evidence]]] = []

        for index, claim in enumerate(draft.claims):
            ids = list(dict.fromkeys(i.strip() for i in claim.evidence_ids))
            cited = [evidence_by_id[i] for i in ids if i in evidence_by_id]
            # Two cases need no LLM call: nothing to check against, or copied example text.
            reason = None
            if not cited:
                reason = "It cites no known evidence ID."
            elif claim.text.strip() in FORMAT_EXAMPLES:
                reason = "It is the placeholder text from the format example, not a real claim."
            if reason is not None:
                verdicts[index] = ClaimVerdict(
                    index=index,
                    text=claim.text,
                    evidence_ids=ids,
                    verdict="unsupported",
                    reason=reason,
                )
            else:
                to_check.append((index, claim.text, cited))

        if to_check:
            labels = await self._ask(question, to_check)
            for index, text, cited in to_check:
                verdict, reason = labels.get(index, ("unsupported", "The judge gave no verdict."))
                verdicts[index] = ClaimVerdict(
                    index=index,
                    text=text,
                    evidence_ids=[e.id for e in cited],
                    verdict=verdict,
                    reason=reason,
                )
        return [verdicts[i] for i in range(len(draft.claims))]

    async def _ask(
        self, question: str, claims: Sequence[tuple[int, str, list[Evidence]]]
    ) -> dict[int, tuple[VerdictLabel, str]]:
        messages = [
            Message(
                role="system",
                content=f"You are {self.spec.role}. {self.spec.backstory.strip()}\n"
                f"Your goal: {self.spec.goal}",
            ),
            Message(
                role="user",
                content=self.spec.task_description(question=question, claims=format_claims(claims)),
            ),
        ]
        for attempt in range(2):
            response = await self.client.complete(messages, json_mode=True, temperature=0.0)
            try:
                parsed = self._parser.parse(extract_json_block(response.text) or response.text)
            except OutputParserException as exc:
                logger.warning("Judge %s returned unreadable output: %s", self.name, exc)
                if attempt == 0:
                    messages += [
                        Message(role="assistant", content=response.text),
                        Message(
                            role="user",
                            content="That was not valid JSON in the required shape. "
                            "Reply with only the JSON object.",
                        ),
                    ]
                continue
            return {v.claim_index: (v.verdict, v.reason) for v in parsed.verdicts}
        raise LLMError(f"Judge {self.name} returned unreadable verdicts twice")
