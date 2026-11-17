import pytest
from pydantic import ValidationError

from agentflow.config import Settings


def test_defaults_match_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("OLLAMA_MODEL", "ARTIFACT_SIM_THRESHOLD", "MAX_CORRECTIONS", "WEB_SEARCH_ENABLED"):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.ollama_model == "mistral:7b-instruct"
    assert settings.artifact_sim_threshold == 0.92
    assert settings.max_corrections == 2
    assert settings.web_search_enabled is False


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "llama3")
    monkeypatch.setenv("MAX_CORRECTIONS", "5")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.ollama_model == "llama3"
    assert settings.max_corrections == 5


def test_api_key_is_masked_in_repr() -> None:
    settings = Settings(_env_file=None, gemini_api_key="test-secret-value")  # type: ignore[call-arg]

    assert "test-secret-value" not in repr(settings)
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == "test-secret-value"


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_similarity_threshold_must_be_between_0_and_1(bad: float) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, artifact_sim_threshold=bad)  # type: ignore[call-arg]
