from __future__ import annotations
from ..tool import Tool

class ToolPolicy:
    """Orchestration-owned permission gate between model requests and tools."""
    def __init__(self, allowed_tools: set[str] | None = None) -> None:
        self.allowed_tools = None if allowed_tools is None else frozenset(allowed_tools)

    def filter_definitions(self, definitions: list[dict]) -> list[dict]:
        if self.allowed_tools is None:
            return definitions
        return [d for d in definitions if d.get("function", {}).get("name") in self.allowed_tools]

    def check(self, tool: Tool) -> None:
        if self.allowed_tools is not None and tool.name not in self.allowed_tools:
            raise PermissionError(f"tool is not allowed by policy: {tool.name}")
