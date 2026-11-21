"""Load agent definitions (role, goal, backstory, task prompt) from YAML (spec §4.2)."""

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, ValidationError

AGENT_NAMES = ("researcher", "analyzer", "validator", "reporter")
MANAGER = "manager"  # only used by CrewAI's hierarchical mode
ALL_AGENTS = (*AGENT_NAMES, MANAGER)
DEFAULT_DIR = Path(__file__).parent


class AgentSpecError(ValueError):
    """An agent definition file is missing or invalid."""


class TaskSpec(BaseModel):
    description: str = Field(min_length=1)
    expected_output: str = Field(min_length=1)


class AgentSpec(BaseModel):
    name: str
    role: str
    goal: str
    backstory: str
    max_iter: int = Field(default=3, ge=1, le=20)
    task: TaskSpec

    def task_description(self, **values: str) -> str:
        """Fill the prompt's placeholders, e.g. {question}, {evidence}, {claims}."""
        try:
            return self.task.description.format(**values)
        except KeyError as exc:
            raise AgentSpecError(f"{self.name}: no value for placeholder {exc}") from exc


def load_agent_specs(
    directory: Path = DEFAULT_DIR, names: tuple[str, ...] = ALL_AGENTS
) -> dict[str, AgentSpec]:
    specs: dict[str, AgentSpec] = {}
    for name in names:
        path = directory / f"{name}.yaml"
        if not path.is_file():
            raise AgentSpecError(f"Missing agent definition: {path}")
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            spec = AgentSpec.model_validate(data)
        except (yaml.YAMLError, ValidationError) as exc:
            raise AgentSpecError(f"Invalid agent definition {path.name}: {exc}") from exc
        if spec.name != name:
            raise AgentSpecError(f"{path.name} declares name '{spec.name}', expected '{name}'")
        specs[name] = spec
    return specs
