import json
import shutil
from pathlib import Path

import pytest

from agentflow.agents.loader import AGENT_NAMES, DEFAULT_DIR, AgentSpecError, load_agent_specs


def test_all_four_agents_load_from_yaml() -> None:
    specs = load_agent_specs()

    assert list(specs) == list(AGENT_NAMES)
    assert [spec.role for spec in specs.values()] == [
        "Researcher",
        "Analyzer",
        "Validator",
        "Reporter",
    ]


@pytest.mark.parametrize("name", AGENT_NAMES)
def test_task_prompt_fills_placeholders_and_keeps_a_valid_json_example(name: str) -> None:
    spec = load_agent_specs()[name]
    values = {"question": "Which cell?", "evidence": "[E1] x", "claims": "- LFP is cheap. [E1]"}

    prompt = spec.task_description(**values)

    assert "Question: Which cell?" in prompt
    for placeholder, value in values.items():
        if "{" + placeholder + "}" in spec.task.description:
            assert value in prompt
    assert "{question}" not in prompt
    example = prompt.strip().splitlines()[-1]
    assert isinstance(json.loads(example), dict)


def test_a_missing_placeholder_value_is_reported() -> None:
    with pytest.raises(AgentSpecError, match="validator: no value for placeholder 'claims'"):
        load_agent_specs()["validator"].task_description(question="Which cell?")


def copy_specs(tmp_path: Path) -> Path:
    for name in AGENT_NAMES:
        shutil.copy(DEFAULT_DIR / f"{name}.yaml", tmp_path / f"{name}.yaml")
    return tmp_path


def test_missing_definition_is_reported(tmp_path: Path) -> None:
    directory = copy_specs(tmp_path)
    (directory / "validator.yaml").unlink()

    with pytest.raises(AgentSpecError, match="Missing agent definition"):
        load_agent_specs(directory)


def test_invalid_yaml_is_reported(tmp_path: Path) -> None:
    directory = copy_specs(tmp_path)
    (directory / "analyzer.yaml").write_text("name: analyzer\nrole: [unclosed", encoding="utf-8")

    with pytest.raises(AgentSpecError, match=r"Invalid agent definition analyzer\.yaml"):
        load_agent_specs(directory)


def test_missing_fields_are_reported(tmp_path: Path) -> None:
    directory = copy_specs(tmp_path)
    (directory / "reporter.yaml").write_text("name: reporter\nrole: Reporter\n", encoding="utf-8")

    with pytest.raises(AgentSpecError, match=r"reporter\.yaml"):
        load_agent_specs(directory)


def test_name_must_match_the_file(tmp_path: Path) -> None:
    directory = copy_specs(tmp_path)
    text = (directory / "researcher.yaml").read_text(encoding="utf-8")
    (directory / "researcher.yaml").write_text(
        text.replace("name: researcher", "name: scout"), encoding="utf-8"
    )

    with pytest.raises(AgentSpecError, match="expected 'researcher'"):
        load_agent_specs(directory)
