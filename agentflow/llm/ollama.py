"""Ollama client for chat completions (Mistral-7B) and embeddings (nomic-embed-text)."""

import time
from collections.abc import Sequence
from typing import Any

import httpx

from agentflow.llm.base import LLMError, LLMResponse, Message


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        embed_model: str,
        *,
        timeout: float = 120.0,
        num_ctx: int | None = None,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.embed_model = embed_model
        self.timeout = timeout
        # Ollama's default context is small and it truncates longer prompts silently.
        self.num_ctx = num_ctx
        self._owns_http = http is None
        self._http = http or httpx.AsyncClient(timeout=timeout)

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        stop: Sequence[str] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [message.model_dump() for message in messages],
            "stream": False,
        }
        if json_mode:
            payload["format"] = "json"
        options: dict[str, Any] = {}
        if temperature is not None:
            options["temperature"] = temperature
        if stop:
            options["stop"] = list(stop)
        if self.num_ctx:
            options["num_ctx"] = self.num_ctx
        if options:
            payload["options"] = options

        started = time.perf_counter()
        data = await self._post("/api/chat", payload)
        return LLMResponse(
            text=data["message"]["content"],
            model=data.get("model", self.model),
            tokens_in=data.get("prompt_eval_count", 0),
            tokens_out=data.get("eval_count", 0),
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        data = await self._post("/api/embed", {"model": self.embed_model, "input": list(texts)})
        return data["embeddings"]

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            response = await self._http.post(url, json=payload)
        except httpx.TimeoutException as exc:
            raise LLMError(f"Ollama timed out after {self.timeout}s at {url}") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Cannot reach Ollama at {self.base_url}: {exc!r}") from exc

        if response.status_code == 404:
            raise LLMError(
                f"Ollama model '{payload['model']}' is not available "
                f"({_error_text(response)}). Run: ollama pull {payload['model']}"
            )
        if response.is_error:
            raise LLMError(f"Ollama returned {response.status_code}: {_error_text(response)}")
        return response.json()


def _error_text(response: httpx.Response) -> str:
    try:
        return str(response.json().get("error", response.text))[:300]
    except ValueError:
        return response.text[:300]
