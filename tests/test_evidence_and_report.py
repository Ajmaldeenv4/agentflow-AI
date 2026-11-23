from agentflow.agents.schemas import Claim, Draft, Finding, Report, ReportProse
from agentflow.memory.models import SearchHit
from agentflow.orchestration.evidence import EvidenceRegistry, clip
from agentflow.orchestration.report import assemble_report, render_markdown


def hit(chunk_id: str, text: str, source: str = "cells.pdf", page: int | None = 1) -> SearchHit:
    return SearchHit(chunk_id=chunk_id, text=text, source=source, page=page, score=0.9)


def registry_with_two_sources() -> EvidenceRegistry:
    registry = EvidenceRegistry("run-1")
    registry.add_hits(
        [
            hit("c1", "LFP cells are cheap. They last long."),
            hit("c2", "NMC is dense.", "nmc.md", None),
        ]
    )
    return registry


def test_sources_get_sequential_ids_and_repeat_hits_keep_theirs() -> None:
    registry = registry_with_two_sources()

    again = registry.add_hits([hit("c2", "NMC is dense.", "nmc.md", None), hit("c3", "Na-ion")])

    assert [s.id for s in again] == ["E2", "E3"]
    assert [s.id for s in registry.sources] == ["E1", "E2", "E3"]
    assert registry.sources[0].label == "cells.pdf p.1"
    assert registry.sources[1].label == "nmc.md"


def test_findings_become_evidence_and_unknown_or_repeated_ids_are_ignored() -> None:
    registry = registry_with_two_sources()

    recorded = registry.record_findings(
        [
            Finding(evidence_id=" E1 ", claim="LFP is cheap."),
            Finding(evidence_id="E9", claim="Made up."),
            Finding(evidence_id="E1", claim="Duplicate."),
        ],
        "researcher",
    )

    assert [e.id for e in recorded] == ["E1"]
    evidence = registry.evidence[0]
    assert (evidence.claim, evidence.source, evidence.agent) == (
        "LFP is cheap.",
        "cells.pdf p.1",
        "researcher",
    )
    assert evidence.snippet == "LFP cells are cheap. They last long."
    assert registry.has_evidence("E1") and not registry.has_evidence("E2")


def test_fallback_turns_every_source_into_evidence() -> None:
    registry = registry_with_two_sources()

    recorded = registry.record_sources_as_evidence("researcher")

    assert [e.id for e in recorded] == ["E1", "E2"]
    assert recorded[0].claim == "LFP cells are cheap."


def test_prompt_text_shows_sources_then_findings() -> None:
    registry = registry_with_two_sources()
    assert "[E1] cells.pdf p.1\nLFP cells are cheap." in registry.evidence_text()

    registry.record_findings([Finding(evidence_id="E2", claim="NMC is dense.")], "researcher")

    text = registry.evidence_text()
    assert "[E2] nmc.md\nFinding: NMC is dense." in text
    assert "[E1]" not in text
    assert text.endswith("Valid evidence IDs: E2. Do not cite any other ID.")


def test_source_text_lists_the_valid_ids() -> None:
    assert (
        registry_with_two_sources()
        .sources_text()
        .endswith("Valid evidence IDs: E1, E2. Do not cite any other ID.")
    )


def test_empty_registry_says_nothing_matched() -> None:
    assert "no documents matched" in EvidenceRegistry("r").evidence_text()


def test_clip_collapses_whitespace_and_truncates() -> None:
    assert clip("a  b\n c") == "a b c"
    assert clip("x" * 10, 5) == "xxxx…"


def test_report_takes_claims_from_the_validated_draft_and_prose_from_the_reporter() -> None:
    kept = [Claim(text="LFP is cheap.", evidence_ids=["E1"])]
    removed = [Claim(text="Unicorns.", evidence_ids=["E9"])]
    prose = ReportProse(title="Battery choice", summary="LFP wins.", recommendation="Use LFP.")

    report = assemble_report("Which cell?", prose, claims=kept, removed=removed)

    assert report == Report(
        title="Battery choice",
        summary="LFP wins.",
        claims=kept,
        recommendation="Use LFP.",
        removed_claims=removed,
    )


def test_markdown_has_findings_recommendation_removed_claims_and_cited_sources() -> None:
    registry = registry_with_two_sources()
    registry.record_sources_as_evidence("researcher")
    report = Report(
        title="Battery choice",
        summary="LFP wins.",
        claims=[Claim(text="LFP is cheap.", evidence_ids=["E1"])],
        recommendation="Use LFP.",
        removed_claims=[Claim(text="Unicorns.", evidence_ids=[])],
    )

    markdown = render_markdown(report, registry.evidence)

    assert markdown.startswith("# Battery choice\n\nLFP wins.\n")
    assert "- LFP is cheap. [E1]" in markdown
    assert "## Recommendation\n\nUse LFP." in markdown
    assert "## Removed claims" in markdown and "- Unicorns." in markdown
    assert '- **[E1]** cells.pdf p.1: "LFP cells are cheap. They last long."' in markdown
    assert "[E2]" not in markdown  # only cited sources are listed


def test_markdown_without_claims_says_so() -> None:
    assert "_No claims were supported" in render_markdown(Report(title="T"), [])


def test_missing_prose_falls_back_to_the_question_and_the_draft_recommendation() -> None:
    draft = Draft(claims=[Claim(text="x", evidence_ids=["E1"])], recommendation="Pick LFP.")

    report = assemble_report("Which cell?", None, claims=draft.claims, draft=draft)

    assert (report.title, report.summary, report.recommendation, report.claims) == (
        "Which cell?",
        "",
        "Pick LFP.",
        draft.claims,
    )
    assert assemble_report("Q", None, claims=[]) == Report(title="Q")


def test_markdown_skips_sources_it_does_not_know() -> None:
    report = Report(title="T", claims=[Claim(text="Raw claim.", evidence_ids=["E9"])])

    markdown = render_markdown(report, [])

    assert "- Raw claim. [E9]" in markdown
    assert "## Sources" not in markdown


def test_placeholder_findings_are_ignored() -> None:
    from agentflow.orchestration.common import record_findings

    registry = registry_with_two_sources()
    raw = (
        '{"findings": [{"evidence_id": "E1", "claim": "One short factual sentence."},'
        ' {"evidence_id": "E2", "claim": "NMC is dense."}]}'
    )

    recorded = record_findings(raw, registry)

    assert [(e.id, e.claim) for e in recorded] == [("E2", "NMC is dense.")]


def test_a_finished_runs_evidence_can_be_reloaded() -> None:
    original = registry_with_two_sources()
    original.record_sources_as_evidence("researcher")

    reloaded = EvidenceRegistry.from_evidence("run-1", original.evidence)

    assert reloaded.evidence == original.evidence
    assert reloaded.has_evidence("E2")
