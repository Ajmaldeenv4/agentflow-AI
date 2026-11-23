"""Final report: keep only properly cited claims, then render Markdown alongside the JSON."""

from collections.abc import Sequence

from agentflow.agents.schemas import Claim, Draft, Report
from agentflow.memory.models import Evidence
from agentflow.orchestration.evidence import EvidenceRegistry, clip


def report_from_draft(question: str, draft: Draft | None) -> Report:
    """Fallback when the Reporter's output can't be parsed."""
    if draft is None:
        return Report(title=question)
    return Report(
        title=question,
        summary=draft.recommendation,
        claims=draft.claims,
        recommendation=draft.recommendation,
    )


def finalize_report(report: Report, registry: EvidenceRegistry) -> Report:
    """Drop citations to unknown evidence. Claims left without any citation are removed."""
    kept: list[Claim] = []
    removed = list(report.removed_claims)
    for claim in report.claims:
        ids = [
            evidence_id
            for evidence_id in dict.fromkeys(i.strip() for i in claim.evidence_ids)
            if registry.has_evidence(evidence_id)
        ]
        if ids:
            kept.append(Claim(text=claim.text, evidence_ids=ids))
        else:
            removed.append(claim)
    return report.model_copy(update={"claims": kept, "removed_claims": removed})


def render_markdown(report: Report, evidence: Sequence[Evidence]) -> str:
    by_id = {e.id: e for e in evidence}
    lines = [f"# {report.title}", ""]
    if report.summary:
        lines += [report.summary, ""]

    lines += ["## Findings", ""]
    if report.claims:
        for claim in report.claims:
            citations = "".join(f"[{i}]" for i in claim.evidence_ids)
            lines.append(f"- {claim.text} {citations}")
    else:
        lines.append("_No claims were supported by the evidence._")
    lines.append("")

    if report.recommendation:
        lines += ["## Recommendation", "", report.recommendation, ""]

    if report.removed_claims:
        lines += ["## Removed claims", "", "Dropped because the evidence did not support them:", ""]
        lines += [f"- {claim.text}" for claim in report.removed_claims]
        lines.append("")

    cited = list(dict.fromkeys(i for claim in report.claims for i in claim.evidence_ids))
    if cited:
        lines += ["## Sources", ""]
        for evidence_id in cited:
            item = by_id.get(evidence_id)
            if item is not None:
                lines.append(f'- **[{evidence_id}]** {item.source}: "{clip(item.snippet, 240)}"')
    return "\n".join(lines).rstrip() + "\n"
