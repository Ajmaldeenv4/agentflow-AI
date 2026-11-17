from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors, types

from agentflow.llm.base import LLMError, Message
from agentflow.llm.gemini import GeminiClient


class FakeModels:
    def __init__(
        self,
        response: types.GenerateContentResponse | None = None,
        error: Exception | None = None,
    ) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def generate_content(self, **kwargs: Any) -> types.GenerateContentResponse:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response


def gemini_with(models: FakeModels) -> GeminiClient:
    fake_sdk = SimpleNamespace(aio=SimpleNamespace(models=models))
    return GeminiClient(None, "gemini-3.8-flash", client=fake_sdk)


def reply(
    text: str,
    *,
    prompt: int | None = 10,
    candidates: int | None = 4,
    thoughts: int | None = None,
    usage: bool = True,
) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(content=types.Content(role="model", parts=[types.Part(text=text)]))
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt,
            candidates_token_count=candidates,
            thoughts_token_count=thoughts,
        )
        if usage
        else None,
    )


async def test_complete_maps_roles_and_system_instruction() -> None:
    models = FakeModels(reply('{"verdict": "supported"}'))
    messages = [
        Message(role="system", content="You are a strict judge."),
        Message(role="user", content="Claim one"),
        Message(role="assistant", content="Noted"),
        Message(role="user", content="Claim two"),
    ]

    result = await gemini_with(models).complete(messages, json_mode=True, temperature=0.0)

    call = models.calls[0]
    assert call["model"] == "gemini-3.8-flash"
    assert [content.role for content in call["contents"]] == ["user", "model", "user"]
    assert call["contents"][0].parts[0].text == "Claim one"
    assert call["config"].system_instruction == "You are a strict judge."
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].temperature == 0.0
    assert result.text == '{"verdict": "supported"}'
    assert result.model == "gemini-3.8-flash"


async def test_plain_mode_sets_no_json_mime_type_or_system_instruction() -> None:
    models = FakeModels(reply("hi"))

    await gemini_with(models).complete([Message(role="user", content="Hello")])

    config = models.calls[0]["config"]
    assert config.response_mime_type is None
    assert config.system_instruction is None


async def test_thinking_tokens_count_as_output_tokens() -> None:
    models = FakeModels(reply("ok", prompt=10, candidates=4, thoughts=6))

    result = await gemini_with(models).complete([Message(role="user", content="Hello")])

    assert (result.tokens_in, result.tokens_out) == (10, 10)


async def test_missing_usage_metadata_counts_as_zero_tokens() -> None:
    models = FakeModels(reply("ok", usage=False))

    result = await gemini_with(models).complete([Message(role="user", content="Hello")])

    assert (result.tokens_in, result.tokens_out) == (0, 0)


async def test_api_error_becomes_llm_error() -> None:
    error = errors.APIError(
        429, {"error": {"code": 429, "message": "quota exceeded", "status": "RESOURCE_EXHAUSTED"}}
    )
    models = FakeModels(error=error)

    with pytest.raises(LLMError, match="429: quota exceeded"):
        await gemini_with(models).complete([Message(role="user", content="Hello")])


@pytest.mark.parametrize("key", [None, ""])
def test_missing_api_key_is_rejected(key: str | None) -> None:
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiClient(key, "gemini-3.8-flash")
