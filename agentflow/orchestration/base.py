"""Orchestrator interface shared by the CrewAI and AutoGen engines (spec §4.1)."""

from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agentflow.agents.schemas import Report
from agentflow.events import EventSink
from agentflow.memory.models import Evidence

Engine = Literal["crewai", "autogen"]
Mode = Literal["sequential", "hierarchical"]
RunStatus = Literal["queued", "running", "succeeded", "failed"]


class RunRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=3, max_length=2000)
    engine: Engine = "crewai"
    mode: Mode = "sequential"
    validation: bool = Field(
        default=True, description="Run the self-correcting validation loop (off for baselines)"
    )
    use_cache: bool = Field(
        default=True, description="Reuse matching earlier LLM work from the artifact cache"
    )


class RunResult(BaseModel):
    run_id: str
    status: Literal["succeeded", "failed"]
    report: Report | None = None
    report_markdown: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    agent_outputs: dict[str, str] = Field(default_factory=dict)
    metrics: dict[str, float | int] = Field(default_factory=dict)
    judge: str | None = Field(default=None, description="Which model judged the claims, if any")
    error: str | None = None


class Orchestrator(ABC):
    @abstractmethod
    async def run(self, run_id: str, request: RunRequest, events: EventSink) -> RunResult:
        """Answer the question with the four agents. Failures are returned, not raised."""
