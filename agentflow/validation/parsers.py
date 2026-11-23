"""Parse the Analyzer's draft with LangChain's PydanticOutputParser (spec §4.4).

A draft that doesn't parse gets exactly one OutputFixingParser attempt, then fails clearly.
"""

from langchain_classic.output_parsers import OutputFixingParser
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser

from agentflow.agents.schemas import Draft, extract_json_block
from agentflow.llm.base import LLMClient
from agentflow.llm.langchain_adapter import LangChainChatAdapter


class DraftParseError(ValueError):
    """The draft is not valid Draft JSON, even after one fixing attempt."""


class DraftParser:
    def __init__(self, fixer_llm: LLMClient | None = None) -> None:
        self._parser = PydanticOutputParser(pydantic_object=Draft)
        self._fixer = (
            OutputFixingParser.from_llm(
                llm=LangChainChatAdapter(client=fixer_llm), parser=self._parser, max_retries=1
            )
            if fixer_llm is not None
            else None
        )
        self.fix_attempts = 0

    def format_instructions(self) -> str:
        return self._parser.get_format_instructions()

    async def parse(self, text: str) -> Draft:
        try:
            # Small models often wrap the JSON in prose; hand the parser just the JSON.
            return self._parser.parse(extract_json_block(text) or text)
        except OutputParserException as exc:
            first_error = exc
        if self._fixer is None:
            raise DraftParseError(f"Draft is not valid JSON for the Draft schema: {first_error}")

        self.fix_attempts += 1
        try:
            return await self._fixer.aparse(text)
        except OutputParserException as exc:
            raise DraftParseError(
                "Draft is not valid JSON for the Draft schema, even after one "
                f"OutputFixingParser attempt: {exc}"
            ) from exc
