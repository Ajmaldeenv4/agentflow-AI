"""Orchestrator interface plus the CrewAI and AutoGen engines."""

import os

# CrewAI sends anonymous telemetry and traces by default. Turn both off before it is imported.
for _name, _value in (
    ("CREWAI_DISABLE_TELEMETRY", "true"),
    ("CREWAI_TRACING_ENABLED", "false"),
    ("OTEL_SDK_DISABLED", "true"),
):
    os.environ.setdefault(_name, _value)
