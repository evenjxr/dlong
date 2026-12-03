from typing import Iterable
from .base import ChatMessage, LLMResponse
from typing import Any

class ScriptedProvider:
    """Deterministic provider useful for examples and tests."""

    def __init__(self, responses: Iterable[LLMResponse | ChatMessage]) -> None:
        self._responses = iter(responses)

    def complete(
        self, messages: list[ChatMessage], tools: list[dict[str, Any]] | None = None
    ) -> LLMResponse:
        response = next(self._responses)
        return response if isinstance(response, LLMResponse) else LLMResponse(response)
