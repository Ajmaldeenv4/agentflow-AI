"""Gemini client (google-genai SDK), used as the claim judge in the validation loop."""

import asyncio
import time
from collections.abc import Sequence
from typing import Any

from google import genai
from google.genai import errors, types

from agentflow.llm.base import LLMError, LLMResponse, Message

# Rate limits (429) and temporary overload (500/503/504) are worth waiting out; anything else
# (a bad key, a bad request) fails at once.
RETRYABLE_CODES = frozenset({429, 500, 503, 504})
DEFAULT_RETRY_DELAYS = (2.0, 5.0, 15.0, 30.0)
# When Gemini says to come back later than this (a used-up daily quota says "retry in 16h"),
# waiting is pointless, so the call fails at once.
MAX_SERVER_RETRY_WAIT_S = 60.0


def server_retry_delay(exc: errors.APIError) -> float | None:
    """The wait Gemini asks for in its RetryInfo detail, in seconds, if it gives one."""
    body = exc.details if isinstance(exc.details, dict) else {}
    error = body.get("error", body)
    for item in error.get("details", []) if isinstance(error, dict) else []:
        if isinstance(item, dict) and str(item.get("@type", "")).endswith("RetryInfo"):
            try:
                return float(str(item.get("retryDelay", "")).removesuffix("s"))
            except ValueError:
                return None
    return None


class GeminiClient:
    def __init__(
        self,
        api_key: str | None,
        model: str,
        *,
        client: Any | None = None,
        retry_delays: Sequence[float] = DEFAULT_RETRY_DELAYS,
    ) -> None:
        if client is None and not api_key:
            raise LLMError("GEMINI_API_KEY is not set")
        self.model = model
        self._client = client or genai.Client(api_key=api_key)
        self._retry_delays = tuple(retry_delays)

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
        response = await self._generate(contents, config)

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

    async def _generate(
        self, contents: list[types.Content], config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        delays = iter(self._retry_delays)
        while True:
            try:
                return await self._client.aio.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
            except errors.APIError as exc:
                delay = next(delays, None) if exc.code in RETRYABLE_CODES else None
                asked = server_retry_delay(exc)
                if asked is not None and asked > MAX_SERVER_RETRY_WAIT_S:
                    delay = None
                if delay is None:
                    raise LLMError(f"Gemini API error {exc.code}: {exc.message}") from exc
                await asyncio.sleep(max(delay, asked or 0.0))
