"""定义全局工具权限及各意图对工具集的进一步限制。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from ...tool import Tool


class ToolPolicy:
    """提供编排层在模型请求与工具执行之间的权限检查关口。"""

    def __init__(self, allowed_tools: set[str] | None = None, *, ask_tools: set[str] | None = None) -> None:
        """保存许可名单与需要逐次人工批准的工具名单。"""
        self.allowed_tools = None if allowed_tools is None else frozenset(allowed_tools)
        self.ask_tools = frozenset({"shell", "write_file"} if ask_tools is None else ask_tools)

    def decision(self, tool: Tool) -> str:
        """返回 allow、ask 或 deny；审批不能绕过全局拒绝。"""
        if self.allowed_tools is not None and tool.name not in self.allowed_tools:
            return "deny"
        if tool.name in self.ask_tools:
            return "ask"
        return "allow"

    def filter_definitions(self, definitions: list[dict]) -> list[dict]:
        """仅保留许可名单内的工具定义，不受限制时原样返回。"""
        if self.allowed_tools is None:
            return definitions
        return [
            definition for definition in definitions
            if definition.get("function", {}).get("name") in self.allowed_tools
        ]

    def check(self, tool: Tool) -> None:
        """拒绝不在许可名单内的工具；ask 仍属于许可范围。"""
        if self.decision(tool) == "deny":
            raise PermissionError(f"tool is not allowed by policy: {tool.name}")

@dataclass(frozen=True)
class ToolsetPolicy:
    """描述意图级许可名单、环境调用预算及全面禁用工具的选项。"""
    allowed_tools: frozenset[str] | None = None
    max_environment_calls: int | None = None
    forbid_tool_calls: bool = False
    ask_tools: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        """冻结工具许可名单并校验环境调用预算非负。"""
        if self.allowed_tools is not None:
            object.__setattr__(self, "allowed_tools", frozenset(self.allowed_tools))
        if self.max_environment_calls is not None and self.max_environment_calls < 0:
            raise ValueError("max_environment_calls must be nonnegative")

    def resolve(self, global_policy: ToolPolicy) -> "EffectiveToolset":
        """将意图限制与全局权限取交集，生成不会扩大权限的有效工具集。"""
        allowed = global_policy.allowed_tools
        if self.allowed_tools is not None:
            allowed = self.allowed_tools if allowed is None else allowed & self.allowed_tools
        if self.forbid_tool_calls:
            allowed = frozenset()
        return EffectiveToolset(
            policy=ToolPolicy(None if allowed is None else set(allowed), ask_tools=set(self.ask_tools | global_policy.ask_tools)),
            max_environment_calls=self.max_environment_calls,
            forbid_tool_calls=self.forbid_tool_calls,
        )

@dataclass(frozen=True)
class EffectiveToolset:
    """保存已解析的有效工具权限及调用预算限制。"""
    policy: ToolPolicy
    max_environment_calls: int | None
    forbid_tool_calls: bool

    def definitions(self, definitions: list[dict], environment_calls: int) -> list[dict]:
        """预算允许时深拷贝已过滤的工具定义，否则返回空工具集。"""
        if self.forbid_tool_calls or (
            self.max_environment_calls is not None
            and environment_calls >= self.max_environment_calls
        ):
            return []
        return deepcopy(self.policy.filter_definitions(definitions))
