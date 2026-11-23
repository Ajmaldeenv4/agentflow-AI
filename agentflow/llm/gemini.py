"""Gemini client (google-genai SDK), used as the claim judge in the validation loop."""

import time
from collections.abc import Sequence
from typing import Any

from google import genai
from google.genai import errors, types

from agentflow.llm.base import LLMError, LLMResponse, Message


class GeminiClient:
    def __init__(self, api_key: str | None, model: str, *, client: Any | None = None) -> None:
        if client is None and not api_key:
            raise LLMError("GEMINI_API_KEY is not set")
        self.model = model
        self._client = client or genai.Client(api_key=api_key)

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        stop: Sequence[str] | None = None,
    ) -> LLMResponse:
        system = "\n\n".join(m.content for m in messages if m.role == "system") or None
        contents = [
            types.Content(
                role="model" if m.role == "assistant" else "user",
                parts=[types.Part(text=m.content)],
            )
            for m in messages
            if m.role != "system"
        ]
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            response_mime_type="application/json" if json_mode else None,
            stop_sequences=list(stop) if stop else None,
        )

        started = time.perf_counter()
        try:
            response = await self._client.aio.models.generate_content(
                model=self.model, contents=contents, config=config
            )
        except errors.APIError as exc:
            raise LLMError(f"Gemini API error {exc.code}: {exc.message}") from exc

        usage = response.usage_metadata
        tokens_in = (usage.prompt_token_count or 0) if usage else 0
        # Thinking tokens are billed as output, so they count towards tokens_out.
        tokens_out = (
            (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0) if usage else 0
        )
        return LLMResponse(
            text=response.text or "",
            model=self.model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
