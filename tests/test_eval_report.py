from eval.run import Results, Scored, render


def scored(config: str, claims: int, unsupported: int, **metrics: float) -> Scored:
    return Scored("q01", config, "succeeded", claims, unsupported, metrics)


def test_results_render_as_the_spec_tables() -> None:
    results = Results(judge="fake-judge", questions=1)
    results.runs = [
        scored("validation-off", 4, 2, llm_calls=3, seconds=100),
        scored("validation-on", 4, 0, llm_calls=5, seconds=150, corrections=1),
        scored("memory-first", 3, 0, llm_calls=5, tokens_in=900, tokens_out=100, memory_hits=0),
        scored("memory-repeat", 3, 0, llm_calls=0, tokens_in=0, tokens_out=0, memory_hits=5),
        scored("memory-similar", 3, 0, llm_calls=0, tokens_in=0, tokens_out=0, memory_hits=5),
        scored("engine-autogen-sequential", 2, 1, llm_calls=4, seconds=90),
        Scored("q01", "engine-crewai-hierarchical", "failed", 0, 0, {}, "TimeoutError: slow"),
    ]

    markdown = render(results)

    assert "| Unsupported-claim rate | 50% (2/4) | 0% (0/4) |" in markdown
    assert "| Avg corrections per run | – | 1.0 |" in markdown
    assert "| LLM calls | 5.0 | 0.0 | 0.0 |" in markdown
    assert "| Tokens | 1000 | 0 | 0 |" in markdown
    assert "| Memory hits | 0.0 | 5.0 | 5.0 |" in markdown
    assert "| crewai / sequential | 1/1 | 0% (0/4) | 5.0 | 150 |" in markdown
    assert "| autogen / sequential | 1/1 | 50% (1/2) | 4.0 | 90 |" in markdown
    assert "| crewai / hierarchical | 0/1 | – | – | – |" in markdown
    assert "- q01 engine-crewai-hierarchical: TimeoutError: slow" in markdown
