from __future__ import annotations
from ..model import ChatMessage
from ..errors import AgentError


class ContextManager:
    """Drop complete user turns, never split tool call/result groups.

    This is a message-count budget, not a token budget.
    """
    def __init__(self, max_messages: int = 100) -> None:
        if max_messages < 2:
            raise ValueError("max_messages must be at least 2")
        self.max_messages = max_messages

    def prepare(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        if len(messages) <= self.max_messages:
            return list(messages)
        for index in range(1, len(messages)):
            if messages[index].role == "user" and 1 + len(messages) - index <= self.max_messages:
                return [messages[0], *messages[index:]]
        raise AgentError("当前任务上下文超过消息预算；未裁断工具调用，请增加 max_context_messages。")
