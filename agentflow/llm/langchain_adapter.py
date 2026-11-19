"""A LangChain chat model over our LLMClient, so LangChain parsers can call Mistral or Gemini."""

from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict

from agentflow.llm.base import LLMClient, Message, Role

_ROLES: dict[str, Role] = {"system": "system", "human": "user", "ai": "assistant"}


def to_messages(messages: Sequence[BaseMessage]) -> list[Message]:
    return [
        Message(
            role=_ROLES.get(message.type, "user"),
            content=message.content if isinstance(message.content, str) else str(message.content),
        )
        for message in messages
    ]


class LangChainChatAdapter(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: Any

    @property
    def _llm_type(self) -> str:
        return "agentflow"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("LangChainChatAdapter is async only; use ainvoke / aparse")

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        client: LLMClient = self.client
        response = await client.complete(to_messages(messages), stop=stop)
        message = AIMessage(
            content=response.text,
            usage_metadata={
                "input_tokens": response.tokens_in,
                "output_tokens": response.tokens_out,
                "total_tokens": response.tokens_in + response.tokens_out,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])
