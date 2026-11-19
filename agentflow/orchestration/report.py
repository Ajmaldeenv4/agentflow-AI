"""Final report: validated claims plus the Reporter's prose, as JSON and Markdown."""

from collections.abc import Sequence

from agentflow.agents.schemas import Claim, Draft, Report, ReportProse
from agentflow.memory.models import Evidence
from agentflow.orchestration.evidence import clip


def assemble_report(
    question: str,
    prose: ReportProse | None,
    *,
    claims: Sequence[Claim],
    removed: Sequence[Claim] = (),
    draft: Draft | None = None,
) -> Report:
    """Claims come from the (validated) draft; the Reporter only supplies the prose around them."""
    fallback_recommendation = draft.recommendation if draft else ""
    return Report(
        title=prose.title if prose else question,
        summary=prose.summary if prose else "",
        claims=list(claims),
        recommendation=(prose.recommendation if prose else "") or fallback_recommendation,
        removed_claims=list(removed),
    )


def render_markdown(report: Report, evidence: Sequence[Evidence]) -> str:
    by_id = {e.id: e for e in evidence}
    lines = [f"# {report.title}", ""]
    if report.summary:
        lines += [report.summary, ""]

    lines += ["## Findings", ""]
    if report.claims:
        for claim in report.claims:
            citations = "".join(f"[{i}]" for i in claim.evidence_ids)
            lines.append(f"- {claim.text} {citations}".rstrip())
    else:
        lines.append("_No claims were supported by the evidence._")
    lines.append("")

    if report.recommendation:
        lines += ["## Recommendation", "", report.recommendation, ""]

    if report.removed_claims:
        lines += [
            "## Removed claims",
            "",
            "The Validator could not match these to the evidence they cite, so they were dropped:",
            "",
        ]
        lines += [f"- {claim.text}" for claim in report.removed_claims]
        lines.append("")

    cited = list(dict.fromkeys(i for claim in report.claims for i in claim.evidence_ids))
    sources = [(i, by_id[i]) for i in cited if i in by_id]
    if sources:
        lines += ["## Sources", ""]
        lines += [
            f'- **[{evidence_id}]** {item.source}: "{clip(item.snippet, 240)}"'
            for evidence_id, item in sources
        ]
    return "\n".join(lines).rstrip() + "\n"
