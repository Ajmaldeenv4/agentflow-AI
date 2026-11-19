from pathlib import Path

from sqlalchemy import create_engine, inspect, text

from agentflow.api.app import select_judge
from agentflow.config import Settings
from agentflow.llm.fake import FakeLLM
from agentflow.llm.gemini import GeminiClient
from agentflow.orchestration.base import RunRequest, RunResult
from agentflow.storage.run_store import RunStore


def settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


def test_gemini_judges_when_a_key_is_set() -> None:
    judge, name = select_judge(
        settings(gemini_api_key="test-key", gemini_model="gemini-3.8-flash"), FakeLLM()
    )

    assert isinstance(judge, GeminiClient)
    assert name == "gemini:gemini-3.8-flash"


def test_mistral_judges_without_a_key_and_the_fallback_is_named() -> None:
    fallback = FakeLLM(model="mistral:7b-instruct")

    for key in (None, ""):
        judge, name = select_judge(settings(gemini_api_key=key), fallback)
        assert judge is fallback
        assert name == "ollama:mistral:7b-instruct (fallback: GEMINI_API_KEY not set)"


async def test_judge_and_validation_flag_are_stored_with_the_run() -> None:
    store = RunStore("sqlite://")
    await store.create("run-1", RunRequest(question="Which cell?", validation=False))
    await store.finish(RunResult(run_id="run-1", status="succeeded", judge="fake-judge"))

    run = await store.get("run-1")

    assert run is not None
    assert (run.validation, run.judge) == (False, "fake-judge")
    [summary] = await store.list_runs()
    assert (summary.validation, summary.judge) == (False, "fake-judge")


async def test_an_older_database_gains_the_new_columns(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    old = create_engine(f"sqlite:///{path.as_posix()}")
    with old.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE runs (id VARCHAR(32) PRIMARY KEY, question TEXT, engine VARCHAR(16),"
                " mode VARCHAR(16), status VARCHAR(16), created_at DATETIME, started_at DATETIME,"
                " finished_at DATETIME, metrics JSON, report JSON, report_markdown TEXT,"
                " agent_outputs JSON, error TEXT)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO runs VALUES ('old-run', 'Q?', 'crewai', 'sequential', 'succeeded',"
                " '2026-01-01 00:00:00', NULL, NULL, '{}', NULL, NULL, '{}', NULL)"
            )
        )
    old.dispose()

    store = RunStore(f"sqlite:///{path.as_posix()}")

    columns = {c["name"] for c in inspect(store.engine).get_columns("runs")}
    assert {"validation", "judge"} <= columns
    run = await store.get("old-run")
    assert run is not None
    assert (run.validation, run.judge) == (True, None)
