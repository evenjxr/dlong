"""工具组合视图：不可变裁剪、合并与能力聚合，供组合根安全装配。"""
from __future__ import annotations

from typing import Iterable

from .builtin import Tool, ToolRegistry


class ToolBundle:
    """共享工具实例的不可变组合单位。

    `only` / `without` / `merge` 都是快照语义：产出新 bundle，
    不复制 Tool 实例；未知工具名与 ID 冲突在组合期失败。
    """

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: tuple[Tool, ...] = tuple(tools)
        names = [tool.name for tool in self._tools]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate tool names: {duplicates}")

    @classmethod
    def from_registry(cls, registry: ToolRegistry) -> "ToolBundle":
        """按注册顺序包装现有注册表中的工具。"""
        names = [definition["function"]["name"] for definition in registry.definitions()]
        return cls(registry.get(name) for name in names)

    def only(self, *names: str) -> "ToolBundle":
        """只保留指定工具；未知名称立即报错，不静默得到空集。"""
        known = {tool.name: tool for tool in self._tools}
        missing = [name for name in names if name not in known]
        if missing:
            raise KeyError(f"unknown tools: {missing}")
        return ToolBundle(known[name] for name in names)

    def without(self, *names: str) -> "ToolBundle":
        """剔除指定工具，其余保持原顺序。"""
        return ToolBundle(tool for tool in self._tools if tool.name not in names)

    def merge(self, other: "ToolBundle") -> "ToolBundle":
        """合并两个 bundle；同名冲突视为组合错误。"""
        return ToolBundle(self._tools + other._tools)

    def names(self) -> tuple[str, ...]:
        """返回工具名元组，保持组合顺序。"""
        return tuple(tool.name for tool in self._tools)

    def capabilities(self) -> frozenset[str]:
        """聚合全部工具声明的能力。"""
        return frozenset().union(*(tool.capabilities for tool in self._tools))

    def definitions(self) -> list[dict]:
        """按组合顺序生成模型工具定义。"""
        return [tool.definition() for tool in self._tools]

    def registry(self) -> ToolRegistry:
        """导出为注册表，供 Agent(tools=...) 消费；不复制工具实例。"""
        registry = ToolRegistry()
        for tool in self._tools:
            registry.register(tool)
        return registry

    def __iter__(self):
        return iter(self._tools)

    def __len__(self) -> int:
        return len(self._tools)


__all__ = ["ToolBundle"]
