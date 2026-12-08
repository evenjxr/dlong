"""定义统一聊天消息、模型响应及提供方协议。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol



@dataclass
class ChatMessage:
    """保存聊天内容、工具调用及提供方专用的历史条目。"""
    role: str
    content: str | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None

    provider_items: list[dict[str, Any]] | None = None

    def as_dict(self) -> dict[str, Any]:
        """导出通用聊天字段，不包含提供方专用历史条目。"""
        data: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            data["content"] = self.content
        if self.name:
            data["name"] = self.name
        if self.tool_call_id:
            data["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            data["tool_calls"] = self.tool_calls
        return data


@dataclass
class LLMResponse:
    """保存统一助手消息及模型原始响应。"""
    message: ChatMessage
    raw: dict[str, Any] = field(default_factory=dict)


class StructuredLLMProvider(Protocol):
    """声明可选的无工具、模式约束补全能力。"""
    def complete_structured(
        self, messages: list[ChatMessage], *, schema: dict[str, Any], name: str
    ) -> LLMResponse:
        """按指定名称和模式请求无工具的结构化响应。"""
        ...


class LLMProvider(Protocol):
    """声明接收聊天历史及可选工具定义的模型补全协议。"""
    def complete(
        self, messages: list[ChatMessage], tools: list[dict[str, Any]] | None = None
    ) -> LLMResponse:
        """根据聊天历史和可选工具定义返回统一模型响应。"""
        ...


