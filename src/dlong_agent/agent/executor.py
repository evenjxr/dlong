"""唯一的工具执行关口：权限检查、参数校验与结果封装。"""
from __future__ import annotations

from ..utils.logging import get_logger

logger = get_logger("agent.executor")

import json
from dataclasses import dataclass
from typing import Any

from ..utils.errors import ToolOperationError
from ..tool import ToolContext, ToolRegistry
from .permissions import ToolPolicy


def object_arguments(raw: Any) -> dict[str, Any]:
    """解析工具参数并要求结果为 JSON 对象。"""
    arguments = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be a JSON object")
    return arguments


@dataclass(frozen=True)
class ToolResult:
    """封装工具调用的成功标记和序列化结果文本。"""

    ok: bool
    content: str


class ToolExecutor:
    """集中检查权限、解析参数并封装执行结果，自身不重试。"""

    def __init__(self, tools: ToolRegistry, context: ToolContext, policy: ToolPolicy) -> None:
        self.tools = tools
        self.context = context
        self.policy = policy

    def execute(self, name: str, raw_arguments: Any) -> ToolResult:
        """经权限检查后执行一次工具调用，异常封装为失败结果。"""
        try:
            self.policy.check(self.tools.get(name))
            arguments = object_arguments(raw_arguments)
            result = self.tools.invoke(name, self.context, arguments)
            return ToolResult(True, json.dumps({"ok": True, "result": result}, ensure_ascii=False))
        except ToolOperationError as exc:
            return ToolResult(
                False,
                json.dumps(
                    {"ok": False, "error": str(exc), "result": exc.result}, ensure_ascii=False
                ),
            )
        except Exception as exc:
            logger.warning("tool %s failed: %s", name, exc)
            return ToolResult(False, json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))


__all__ = ["ToolExecutor", "ToolResult", "object_arguments"]
