import pytest

from agentflow.agents.schemas import Draft, OutputParseError, ResearchOutput, parse_json_output


def test_plain_json_parses() -> None:
    draft = parse_json_output(
        '{"claims": [{"text": "LFP is cheap.", "evidence_ids": ["E1"]}], "recommendation": "LFP"}',
        Draft,
    )

    assert draft.claims[0].evidence_ids == ["E1"]
    assert draft.recommendation == "LFP"


def test_code_fences_and_surrounding_prose_are_ignored() -> None:
    text = 'Here you go:\n```json\n{"findings": [{"evidence_id": "E2", "claim": "x"}]}\n```\nDone.'

    assert parse_json_output(text, ResearchOutput).findings[0].evidence_id == "E2"


def test_json_after_a_thought_line_parses() -> None:
    text = 'I checked everything. {"findings": []} '

    assert parse_json_output(text, ResearchOutput).findings == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("no json here", "No JSON object"),
        ('{"claims": [', "No JSON object"),
        ('{"claims": [}', "not a valid Draft"),
        ('{"claims": "not a list"}', "not a valid Draft"),
        ('{"claims": [{"text": "", "evidence_ids": []}]}', "not a valid Draft"),
    ],
)
def test_bad_output_raises_parse_error(text: str, message: str) -> None:
    with pytest.raises(OutputParseError, match=message):
        parse_json_output(text, Draft)
