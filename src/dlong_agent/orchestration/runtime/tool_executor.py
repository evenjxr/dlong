"""提供唯一的环境工具分派关口，自身不重试或并行调度副作用。"""
import json
from dataclasses import dataclass
from ...errors import ToolOperationError
from ...tool import ToolContext, ToolRegistry
from .permissions import ToolPolicy


def object_arguments(raw) -> dict:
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
    """集中检查工具权限、解析参数并封装执行结果。"""
    def __init__(
        self, tools: ToolRegistry, context: ToolContext, policy: ToolPolicy
    ) -> None:
        """绑定工具注册表、工作区上下文和权限策略。"""
        self.tools, self.context, self.policy = tools, context, policy

    def execute(self, name: str, raw_arguments) -> ToolResult:
        """经权限检查后执行一次工具调用，将操作错误或其他异常封装为失败结果。"""
        try:
            self.policy.check(self.tools.get(name))
            arguments = object_arguments(raw_arguments)
            result = self.tools.invoke(name, self.context, arguments)
            return ToolResult(True, json.dumps({"ok": True, "result": result}, ensure_ascii=False))
        except ToolOperationError as exc:
            return ToolResult(False, json.dumps({"ok": False, "error": str(exc), "result": exc.result}, ensure_ascii=False))
        except Exception as exc:
            return ToolResult(False, json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
