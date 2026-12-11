"""全局工具权限：模型请求与工具执行之间的唯一检查关口。"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..tool import Tool


class ToolPolicy:
    """许可名单与逐次审批名单；人工批准不能放行全局拒绝。"""

    def __init__(
        self,
        allowed_tools: set[str] | None = None,
        *,
        ask_tools: set[str] | None = None,
    ) -> None:
        self.allowed_tools = None if allowed_tools is None else frozenset(allowed_tools)
        self.ask_tools = frozenset({"shell", "write_file"} if ask_tools is None else ask_tools)

    def decision(self, tool: "Tool") -> str:
        """返回 allow、ask 或 deny。"""
        if self.allowed_tools is not None and tool.name not in self.allowed_tools:
            return "deny"
        if tool.name in self.ask_tools:
            return "ask"
        return "allow"

    def check(self, tool: "Tool") -> None:
        """拒绝不在许可名单内的工具；ask 属于许可范围。"""
        if self.decision(tool) == "deny":
            raise PermissionError(f"tool is not allowed by policy: {tool.name}")

    def filter_definitions(self, definitions: list[dict]) -> list[dict]:
        """仅保留许可名单内的工具定义。"""
        if self.allowed_tools is None:
            return definitions
        return [
            definition for definition in definitions
            if definition.get("function", {}).get("name") in self.allowed_tools
        ]


__all__ = ["ToolPolicy"]
