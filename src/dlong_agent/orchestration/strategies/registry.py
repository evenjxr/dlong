"""注册四类意图策略，由处理器承担工作流并保持执行循环通用。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ...errors import AgentError
from ..runtime.agent_loop import AgentLoop
from .chat import handle_chat, handle_clarify
from .tool_task import handle_tool_task
from .planning import handle_planned_task
from ..context.builder import ContextView
from ..routing.router import RouteDecision, RouteTarget
from ..runtime.run_context import RunContext
from ..runtime.permissions import ToolsetPolicy


class IntentHandler(Protocol):
    """约定接收运行上下文与路由结果的意图处理接口。"""
    def __call__(
        self, runtime: RunContext, user_input: str, decision: RouteDecision | None
    ) -> str: 
        """处理用户输入并返回该意图的最终文本。"""
        ...


def handle_default_task(
    runtime: RunContext, user_input: str, decision: RouteDecision | None
) -> str:
    """使用通用智能体循环执行未指定专用策略的任务。"""
    return AgentLoop().run(runtime, None)


@dataclass(frozen=True)
class IntentStrategy:
    """组合上下文、工具权限、处理器及输出和执行预算配置。"""
    context: ContextView = field(default_factory=ContextView)
    toolset: ToolsetPolicy = field(default_factory=ToolsetPolicy)
    handler: IntentHandler = handle_default_task
    stream_output: bool = False
    response_temperature: float | None = 0
    deliver_on_exhaustion: bool = False
    turn_limit: int | None = None

    def __post_init__(self) -> None:
        """校验可选的策略轮次上限为正数。"""
        if self.turn_limit is not None and self.turn_limit < 1:
            raise ValueError("turn_limit must be positive")


class StrategyRegistry:
    """维护路由名称到意图策略的注册映射。"""
    def __init__(self) -> None:
        """初始化空的意图策略注册表。"""
        self._strategies: dict[str, IntentStrategy] = {}

    def register(
        self, route: str, strategy: IntentStrategy, *, replace: bool = False
    ) -> None:
        """注册意图策略，仅在显式允许时替换已有路由。"""
        if not route or (route in self._strategies and not replace):
            raise ValueError(f"invalid or already registered route: {route}")
        self._strategies[route] = strategy

    def get(self, route: str) -> IntentStrategy:
        """取得指定路由的策略，未注册时报告编排错误。"""
        try:
            return self._strategies[route]
        except KeyError as exc:
            raise AgentError(f"unregistered intent: {route}") from exc

    @classmethod
    def defaults(cls) -> StrategyRegistry:
        """构建默认执行、直接对话、澄清、单批工具及复杂规划策略。"""
        registry = cls()
        registry.register("default", IntentStrategy())
        registry.register(
            RouteTarget.DIRECT_CHAT,
            IntentStrategy(
                context=ContextView(
                    "No tools are permitted. Answer conversationally without tools.",
                    history="text",
                ),
                toolset=ToolsetPolicy(forbid_tool_calls=True),
                handler=handle_chat,
                stream_output=True,
                response_temperature=0.7,
                deliver_on_exhaustion=True,
                turn_limit=3,
            ),
        )
        registry.register(
            RouteTarget.CLARIFY,
            IntentStrategy(
                context=ContextView(
                    "No tools are permitted. Ask a clarification question; do not act on the task.",
                    history="text",
                ),
                toolset=ToolsetPolicy(forbid_tool_calls=True),
                handler=handle_clarify,
                stream_output=False,
                turn_limit=3,
            ),
        )
        registry.register(
            RouteTarget.SINGLE_TOOL,
            IntentStrategy(
                context=ContextView(
                    "Make one decision using selected tools, then synthesize without tools."
                ),
                handler=handle_tool_task,
                deliver_on_exhaustion=True,
                turn_limit=3,
            ),
        )
        registry.register(
            RouteTarget.COMPLEX_PLAN,
            IntentStrategy(
                context=ContextView("Execute using a structured ordered plan."),
                handler=handle_planned_task,
                deliver_on_exhaustion=True,
                turn_limit=15,
            ),
        )
        return registry
