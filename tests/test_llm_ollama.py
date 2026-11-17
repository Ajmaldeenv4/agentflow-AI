import json
from collections.abc import Callable

import httpx
import pytest

from agentflow.llm.base import LLMError, Message
from agentflow.llm.ollama import OllamaClient

BASE_URL = "http://ollama.test"

Handler = Callable[[httpx.Request], httpx.Response]


def client_for(handler: Handler) -> OllamaClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OllamaClient(BASE_URL, "mistral:7b-instruct", "nomic-embed-text", http=http)


def chat_reply(content: str = "Hello") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "mistral:7b-instruct",
            "message": {"role": "assistant", "content": content},
            "prompt_eval_count": 12,
            "eval_count": 3,
        },
    )


async def test_complete_sends_chat_request_and_parses_tokens() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return chat_reply("Hello")

    messages = [Message(role="system", content="Be brief"), Message(role="user", content="Hi")]
    response = await client_for(handler).complete(
        messages, json_mode=True, temperature=0.1, stop=["\nObservation:"]
    )

    assert seen["url"] == f"{BASE_URL}/api/chat"
    assert seen["body"] == {
        "model": "mistral:7b-instruct",
        "messages": [
            {"role": "system", "content": "Be brief"},
            {"role": "user", "content": "Hi"},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1, "stop": ["\nObservation:"]},
    }
    assert (response.text, response.tokens_in, response.tokens_out) == ("Hello", 12, 3)
    assert response.model == "mistral:7b-instruct"
    assert response.latency_ms >= 0


async def test_complete_omits_optional_fields_by_default() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return chat_reply()

    await client_for(handler).complete([Message(role="user", content="Hi")])

    assert "format" not in bodies[0]
    assert "options" not in bodies[0]


async def test_missing_model_tells_user_to_pull_it() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404, json={"error": 'model "mistral:7b-instruct" not found, try pulling it first'}
        )

    with pytest.raises(LLMError, match="ollama pull mistral:7b-instruct"):
        await client_for(handler).complete([Message(role="user", content="Hi")])


async def test_server_error_raises_llm_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    with pytest.raises(LLMError, match="500: boom"):
        await client_for(handler).complete([Message(role="user", content="Hi")])


async def test_connection_failure_raises_llm_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(LLMError, match="Cannot reach Ollama"):
        await client_for(handler).complete([Message(role="user", content="Hi")])


async def test_timeout_raises_llm_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(LLMError, match="timed out"):
        await client_for(handler).complete([Message(role="user", content="Hi")])


async def test_embed_uses_embed_model_and_returns_vectors() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})

    vectors = await client_for(handler).embed(["a", "b"])

    assert bodies == [{"model": "nomic-embed-text", "input": ["a", "b"]}]
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]


async def test_embed_with_no_texts_makes_no_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    assert await client_for(handler).embed([]) == []


async def test_missing_embed_model_tells_user_to_pull_it() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": 'model "nomic-embed-text" not found'})

    with pytest.raises(LLMError, match="ollama pull nomic-embed-text"):
        await client_for(handler).embed(["a"])
