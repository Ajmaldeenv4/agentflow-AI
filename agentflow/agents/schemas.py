"""The JSON each agent must return, plus a lenient parser for LLM output.

Phase 3 swaps the parser for LangChain's PydanticOutputParser + OutputFixingParser.
"""

import json
import re
from typing import Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError

VerdictLabel = Literal["supported", "unsupported", "contradicted"]

# Placeholder text from the JSON examples in the agent prompts. Small models sometimes copy it.
FORMAT_EXAMPLES = frozenset({"One-sentence claim.", "One short factual sentence."})


class Finding(BaseModel):
    evidence_id: str
    claim: str = Field(min_length=1)


class ResearchOutput(BaseModel):
    findings: list[Finding] = Field(default_factory=list)


class Claim(BaseModel):
    text: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)


class Draft(BaseModel):
    claims: list[Claim]
    recommendation: str = ""


class Verdict(BaseModel):
    claim_index: int = Field(ge=0)
    verdict: VerdictLabel
    reason: str = ""


class ValidationOutput(BaseModel):
    verdicts: list[Verdict] = Field(default_factory=list)


class ReportProse(BaseModel):
    """What the Reporter writes. The claims come from the validated draft, not the Reporter."""

    title: str = Field(min_length=1)
    summary: str = ""
    recommendation: str = ""


class Report(BaseModel):
    title: str
    summary: str = ""
    claims: list[Claim] = Field(default_factory=list)
    recommendation: str = ""
    removed_claims: list[Claim] = Field(default_factory=list)


class OutputParseError(ValueError):
    """An agent's output could not be parsed into the expected JSON shape."""


T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


_DECODER = json.JSONDecoder()


def extract_json_block(text: str) -> str | None:
    """The first complete JSON object in `text`, ignoring code fences and anything around it.

    Taking the first *complete* object matters: agents often echo extra text after the JSON
    (CrewAI's manager, for one, can repeat a tool listing full of braces).
    """
    fenced = _FENCE.search(text)
    for candidate in ([fenced.group(1)] if fenced else []) + [text]:
        index = candidate.find("{")
        while index != -1:
            try:
                value, end = _DECODER.raw_decode(candidate, index)
            except json.JSONDecodeError:
                value, end = None, index
            if isinstance(value, dict):
                return candidate[index:end]
            index = candidate.find("{", index + 1)
    # Nothing decodes: hand back the outermost braces so the parser's error says what's wrong.
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else None


def parse_json_output(text: str, model: type[T]) -> T:
    """Parse the first JSON object in `text`, tolerating code fences and surrounding prose."""
    block = extract_json_block(text)
    if block is None:
        raise OutputParseError(f"No JSON object found in output: {text[:200]!r}")
    try:
        return model.model_validate(json.loads(block))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise OutputParseError(f"Output is not a valid {model.__name__}: {exc}") from exc
