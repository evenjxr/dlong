"""提供顺序回放预设响应的模型替身。"""
from typing import Iterable
from .base import ChatMessage, LLMResponse
from typing import Any

class ScriptedProvider:
    """为示例和测试提供确定性的预设模型响应。"""

    def __init__(self, responses: Iterable[LLMResponse | ChatMessage]) -> None:
        """保存预设响应的迭代器。"""
        self._responses = iter(responses)

    def complete(
        self, messages: list[ChatMessage], tools: list[dict[str, Any]] | None = None
    ) -> LLMResponse:
        """取出下一条预设响应，并将聊天消息包装为模型响应。"""
        response = next(self._responses)
        return response if isinstance(response, LLMResponse) else LLMResponse(response)
