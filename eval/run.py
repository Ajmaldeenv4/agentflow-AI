"""Measure AgentFlow (spec §7): validation on vs off, first vs repeat runs, and the three engines.

    python -m eval.run --limit 3

Talks to a running API (default http://localhost:8000). Every run's final claims are scored by one
independent judge pass (Gemini when GEMINI_API_KEY is set, otherwise Mistral via Ollama), so
runs with and without the validation loop are measured the same way. Results are printed as
Markdown and saved to eval/results/.
"""

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

import httpx

from agentflow.agents.loader import load_agent_specs
from agentflow.agents.schemas import Claim, Draft
from agentflow.config import Settings
from agentflow.llm.base import LLMClient
from agentflow.llm.gemini import GeminiClient
from agentflow.llm.ollama import OllamaClient
from agentflow.memory.models import Evidence
from agentflow.orchestration.evidence import EvidenceRegistry
from agentflow.validation.judge import ClaimJudge

HERE = Path(__file__).parent
COMBINATIONS = [("crewai", "sequential"), ("crewai", "hierarchical"), ("autogen", "sequential")]


@dataclass
class Scored:
    question_id: str
    config: str
    status: str
    claims: int
    unsupported: int
    metrics: dict[str, float]
    error: str | None = None


@dataclass
class Results:
    judge: str
    questions: int
    runs: list[Scored] = field(default_factory=list)


class Api:
    def __init__(self, base_url: str, timeout_s: float) -> None:
        self.http = httpx.AsyncClient(base_url=base_url, timeout=60)
        self.timeout_s = timeout_s

    async def upload_corpus(self) -> None:
        for path in sorted((HERE / "documents").glob("*.md")):
            files = {"file": (path.name, path.read_bytes(), "text/markdown")}
            (await self.http.post("/documents", files=files)).raise_for_status()

    async def clear_memory(self) -> int:
        response = await self.http.delete("/memory/artifacts")
        response.raise_for_status()
        return int(response.json()["deleted"])

    async def run(self, question: str, *, engine: str, mode: str, validation: bool, cache: bool):
        body = {
            "question": question,
            "engine": engine,
            "mode": mode,
            "validation": validation,
            "use_cache": cache,
        }
        response = await self.http.post("/runs", json=body)
        response.raise_for_status()
        run_id = response.json()["run_id"]
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            try:
                run = (await self.http.get(f"/runs/{run_id}")).json()
            except httpx.TransportError:
                run = None  # a dropped status read says nothing about the run; ask again
            if run and run["status"] in ("succeeded", "failed"):
                return run
            await asyncio.sleep(5)
        raise TimeoutError(f"Run {run_id} did not finish within {self.timeout_s:.0f}s")


def make_judge(settings: Settings, ollama_url: str) -> tuple[ClaimJudge, LLMClient, str]:
    key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else ""
    client: LLMClient
    if key:
        client, name = GeminiClient(key, settings.gemini_model), f"gemini:{settings.gemini_model}"
    else:
        client = OllamaClient(
            ollama_url, settings.ollama_model, settings.embed_model, timeout=600, num_ctx=8192
        )
        name = f"ollama:{settings.ollama_model} (no GEMINI_API_KEY)"
    return ClaimJudge(client, load_agent_specs()["validator"], name=name), client, name


async def score(judge: ClaimJudge, run: dict[str, Any], question_id: str, config: str) -> Scored:
    report = run.get("report") or {}
    claims = [Claim.model_validate(c) for c in report.get("claims", [])]
    unsupported = 0
    if claims:
        registry = EvidenceRegistry.from_evidence(
            run["id"], [Evidence.model_validate(e) for e in run.get("evidence", [])]
        )
        verdicts = await judge.judge(run["question"], Draft(claims=claims), registry)
        unsupported = sum(1 for v in verdicts if not v.supported)
    return Scored(
        question_id=question_id,
        config=config,
        status=run["status"],
        claims=len(claims),
        unsupported=unsupported,
        metrics=run.get("metrics", {}),
        error=run.get("error"),
    )


async def evaluate(args: argparse.Namespace) -> Results:
    questions = [json.loads(line) for line in (HERE / "questions.jsonl").read_text().splitlines()]
    questions = questions[: args.limit]
    api = Api(args.api, args.run_timeout)
    judge, judge_client, judge_name = make_judge(Settings(), args.ollama)
    results = Results(judge=judge_name, questions=len(questions))
    await api.upload_corpus()

    async def measure(question: dict, config: str, text: str | None = None, **run_args) -> None:
        print(f"  {question['id']} {config} ...", flush=True)
        try:
            run = await api.run(text or question["question"], **run_args)
            scored = await score(judge, run, question["id"], config)
        except Exception as exc:  # keep going; the failure is reported in the results
            scored = Scored(
                question["id"], config, "failed", 0, 0, {}, f"{type(exc).__name__}: {exc}"
            )
        results.runs.append(scored)

    experiments = set(args.experiments)
    if "validation" in experiments:
        print("Validation loop: off vs on", flush=True)
        for q in questions:
            for validation in (False, True):
                config = f"validation-{'on' if validation else 'off'}"
                await measure(
                    q,
                    config,
                    engine="crewai",
                    mode="sequential",
                    validation=validation,
                    cache=False,
                )
    if "memory" in experiments:
        print("Memory: first vs repeat vs similar question", flush=True)
        await api.clear_memory()
        for q in questions:
            for config, text in (("first", None), ("repeat", None), ("similar", q["paraphrase"])):
                await measure(
                    q, f"memory-{config}", text, engine="crewai", mode="sequential",
                    validation=True, cache=True,
                )  # fmt: skip
    if "engines" in experiments:
        print("Engines", flush=True)
        for engine, mode in COMBINATIONS:
            if engine == "crewai" and mode == "sequential" and "validation" in experiments:
                continue  # already measured as validation-on
            for q in questions:
                await measure(
                    q, f"engine-{engine}-{mode}", engine=engine, mode=mode, validation=True,
                    cache=False,
                )  # fmt: skip
    if isinstance(judge_client, OllamaClient):
        await judge_client.aclose()
    return results


# Reporting


def _avg(runs: list[Scored], metric: str) -> float | None:
    values = [r.metrics.get(metric) for r in runs if r.status == "succeeded"]
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def _rate(runs: list[Scored]) -> str:
    claims = sum(r.claims for r in runs if r.status == "succeeded")
    bad = sum(r.unsupported for r in runs if r.status == "succeeded")
    return f"{100 * bad / claims:.0f}% ({bad}/{claims})" if claims else "–"


def _fmt(value: float | None, digits: int = 1) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def render(results: Results) -> str:
    by: dict[str, list[Scored]] = {}
    for run in results.runs:
        by.setdefault(run.config, []).append(run)
    lines = [
        "# AgentFlow evaluation results",
        "",
        f"Questions: {results.questions} · claims judged by {results.judge}.",
        "",
    ]
    off, on = by.get("validation-off", []), by.get("validation-on", [])
    if off or on:
        lines += [
            "| Metric | Without validation | With validation loop |",
            "|---|---|---|",
            f"| Unsupported-claim rate | {_rate(off)} | {_rate(on)} |",
            f"| Avg corrections per run | – | {_fmt(_avg(on, 'corrections'))} |",
            f"| Avg LLM calls per run | {_fmt(_avg(off, 'llm_calls'))} | {_fmt(_avg(on, 'llm_calls'))} |",
            f"| Avg run time (s) | {_fmt(_avg(off, 'seconds'), 0)} | {_fmt(_avg(on, 'seconds'), 0)} |",
            "",
        ]  # fmt: skip
    first, repeat, similar = (by.get(f"memory-{k}", []) for k in ("first", "repeat", "similar"))
    if first:

        def tokens(runs: list[Scored]) -> float | None:
            a, b = _avg(runs, "tokens_in"), _avg(runs, "tokens_out")
            return None if a is None or b is None else a + b

        lines += [
            "| Metric (avg per run) | First run | Repeat question | Similar question |",
            "|---|---|---|---|",
            f"| LLM calls | {_fmt(_avg(first, 'llm_calls'))} | {_fmt(_avg(repeat, 'llm_calls'))} | {_fmt(_avg(similar, 'llm_calls'))} |",
            f"| Tokens | {_fmt(tokens(first), 0)} | {_fmt(tokens(repeat), 0)} | {_fmt(tokens(similar), 0)} |",
            f"| Memory hits | {_fmt(_avg(first, 'memory_hits'))} | {_fmt(_avg(repeat, 'memory_hits'))} | {_fmt(_avg(similar, 'memory_hits'))} |",
            f"| Run time (s) | {_fmt(_avg(first, 'seconds'), 0)} | {_fmt(_avg(repeat, 'seconds'), 0)} | {_fmt(_avg(similar, 'seconds'), 0)} |",
            "",
        ]  # fmt: skip
    engine_rows = []
    for engine, mode in COMBINATIONS:
        runs = by.get(f"engine-{engine}-{mode}") or (
            on if (engine, mode) == ("crewai", "sequential") else []
        )
        if runs:
            ok = sum(r.status == "succeeded" for r in runs)
            engine_rows.append(
                f"| {engine} / {mode} | {ok}/{len(runs)} | {_rate(runs)} | "
                f"{_fmt(_avg(runs, 'llm_calls'))} | {_fmt(_avg(runs, 'seconds'), 0)} |"
            )
    if engine_rows:
        lines += [
            "| Engine / mode | Succeeded | Unsupported-claim rate | Avg LLM calls | Avg run time (s) |",
            "|---|---|---|---|---|",
            *engine_rows,
            "",
        ]
    failures = [r for r in results.runs if r.status != "succeeded"]
    if failures:
        lines += ["Failed runs:", ""] + [
            f"- {r.question_id} {r.config}: {r.error}" for r in failures
        ]
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--ollama", default="http://localhost:11434", help="for the Mistral judge")
    parser.add_argument("--limit", type=int, default=30, help="number of questions to use")
    parser.add_argument("--run-timeout", type=float, default=3600)
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["validation", "memory", "engines"],
        choices=["validation", "memory", "engines"],
    )
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args(argv)

    results = asyncio.run(evaluate(args))
    markdown = render(results)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.md").write_text(markdown, encoding="utf-8")
    (args.out / "results.json").write_text(json.dumps(asdict(results), indent=2), encoding="utf-8")
    sys.stdout.write("\n" + markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
