from __future__ import annotations
from ..model import ChatMessage

class ConversationMemory:
    """Orchestration-owned message history; providers never persist memory."""
    def __init__(self, system_prompt: str) -> None:
        self._messages = [ChatMessage("system", system_prompt)]

    def append(self, message: ChatMessage) -> None:
        self._messages.append(message)

    def snapshot(self) -> list[ChatMessage]:
        return list(self._messages)

    def restore(self, messages: list[ChatMessage]) -> None:
        self._messages = list(messages)
