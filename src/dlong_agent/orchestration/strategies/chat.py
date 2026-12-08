"""提供不调用工具的对话与澄清处理器。"""
from ..runtime.agent_loop import AgentLoop
from ..routing.router import RouteDecision
from ..runtime.run_context import RunContext


def handle_chat(
    runtime: RunContext, user_input: str, decision: RouteDecision | None
) -> str:
    """通过通用循环执行对话或澄清，工具禁用由所绑定的策略负责。"""
    return AgentLoop().run(runtime, None)


def handle_clarify(
    runtime: RunContext, user_input: str, decision: RouteDecision | None,
) -> str:
    """先生成无工具问题，再停在明确的 clarify 边界；回复由 Agent 重新路由。"""
    workflow = runtime.continuation.setdefault("clarify", {})
    if "question" not in workflow:
        workflow["question"] = AgentLoop().run(runtime, None)
    runtime.pause("clarify", workflow["question"])
    raise AssertionError("pause must suspend the run")
