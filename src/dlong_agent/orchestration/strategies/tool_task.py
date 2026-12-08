"""执行一次工具决策和一个调用批次，再进行无工具综合回答。"""
from __future__ import annotations

import re

from ...errors import AgentError
from ..runtime.agent_loop import AgentLoop
from ..routing.router import RouteDecision
from ..runtime.run_context import RunContext
from ..runtime.permissions import ToolsetPolicy


def lexical_selector(request: str, definitions: list[dict]) -> list[str]:
    """以确定性的词项匹配选择至多五个工具，应用也可注入语义选择器。"""
    words = set(re.findall(r"\w+", request.lower()))

    def score(definition: dict) -> int:
        """以请求和工具名称及描述的重合词项数生成升序排序分值。"""
        function = definition["function"]
        text = function["name"] + " " + function.get("description", "")
        return -len(words & set(re.findall(r"\w+", text.lower())))

    return [item["function"]["name"] for item in sorted(definitions, key=score)[:5]]


def handle_tool_task(
    runtime: RunContext, user_input: str, decision: RouteDecision | None
) -> str:
    """在有效权限内缩小工具集，执行一次决策批次后综合结果。"""
    workflow = runtime.continuation.setdefault("single_tool", {"phase": "select"})
    if workflow["phase"] == "select":
        candidates = runtime.toolset.policy.filter_definitions(runtime.tools.definitions())
        selector = runtime.tool_selector or lexical_selector
        names = set(selector(user_input, candidates))
        available = {item["function"]["name"] for item in candidates}
        if not names:
            names = set(lexical_selector(user_input, candidates))
        if not names <= available or len(names) > 5:
            raise AgentError("tool selector must return at most five globally permitted tool names")
        workflow.update(names=sorted(names), phase="model")
    runtime.toolset = ToolsetPolicy(
        allowed_tools=frozenset(workflow["names"]),
        max_environment_calls=runtime.toolset.max_environment_calls,
        forbid_tool_calls=runtime.toolset.forbid_tool_calls,
    ).resolve(runtime.toolset.policy)
    loop = AgentLoop()
    if workflow["phase"] == "model":
        runtime.reserve_turn()
        assistant = loop.completion(runtime, temperature=0)
        if not assistant.tool_calls:
            workflow.update(phase="done", output=assistant.content or "")
        else:
            workflow.update(phase="tools", calls=assistant.tool_calls)
        runtime.save()
    if workflow["phase"] == "tools":
        loop.tools_loop.run(runtime, workflow["calls"])
        workflow["phase"] = "finalize"
        runtime.save()
    if workflow["phase"] == "done":
        return workflow["output"]
    return loop.finalize(runtime, partial=runtime.partial or runtime.state.turns >= runtime.max_turns)
