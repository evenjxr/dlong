"""模型与工具执行循环：预算、审批暂停与崩溃安全的副作用标记。"""
from __future__ import annotations

import json
from inspect import Parameter, signature
from typing import Any

from ..utils.errors import AgentError, ModelRequestError
from ..model import ChatMessage, LLMResponse
from .executor import ToolResult
from .permissions import ToolPolicy
from .retry import RetryPolicy
from .diagnostics import RunJournal
from .run_state import AgentEvent, HumanRequest, RunPaused, RunState


def _complete(provider, messages: list[ChatMessage], tools: list[dict], **options) -> LLMResponse:
    """按提供方实际签名筛选可选参数并调用补全接口。"""
    target = getattr(provider, "_mock_wraps", None) or provider
    parameters = signature(target.complete).parameters
    if not any(p.kind == Parameter.VAR_KEYWORD for p in parameters.values()):
        options = {key: value for key, value in options.items() if key in parameters}
    return provider.complete(messages, tools, **options)


def _identity(call: dict[str, Any]) -> str:
    """将工具名与参数编码为不可混用的审批身份。"""
    return json.dumps(
        call.get("function", {}), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )


class AgentLoop:
    """驱动一次运行的模型轮次与工具批次；人工边界以 RunPaused 挂起。"""

    def __init__(
        self,
        model,
        session,
        context,
        executor,
        policy: ToolPolicy,
        *,
        retry: RetryPolicy | None = None,
    ) -> None:
        self.model = model
        self.session = session
        self.context = context
        self.executor = executor
        self.policy = policy
        self.retry = retry or RetryPolicy()
        self.journal: RunJournal | None = None

    def _emit(self, run_state: RunState, kind: str, **fields) -> None:
        output = self.session.output
        if output is None:
            return
        try:
            output.observe(
                AgentEvent(
                    kind=kind,
                    run_id=run_state.run_id,
                    turn=run_state.turns,
                    tool_calls=run_state.tool_calls,
                    **fields,
                )
            )
        except Exception:
            pass

    def _check_cancel(self) -> None:
        cancelled = getattr(self.session, "cancelled", None)
        if cancelled and cancelled():
            raise AgentError("task cancelled (already executed effects are not undone)")

    def completion(self, run_state: RunState, *, tools: list[dict] | None = None) -> ChatMessage:
        """构建上下文、调用模型并归档助手消息；流式后失败不重试。"""
        self._check_cancel()
        messages = self.context.build(tools=tools or [])
        emitted = False

        def on_delta(text: str) -> None:
            nonlocal emitted
            if text:
                emitted = True
                output = self.session.output
                if output is not None:
                    output.on_delta(text)

        def call_once() -> LLMResponse:
            self._check_cancel()
            try:
                return _complete(
                    self.model, messages, tools or [],
                    on_delta=on_delta if self.session.output is not None else None,
                )
            except ModelRequestError as exc:
                if emitted:
                    exc.retryable = False
                raise

        attempt = 0

        def request() -> LLMResponse:
            nonlocal attempt
            self._check_cancel()
            self._emit(run_state, "model")
            attempt += 1
            if self.journal is not None:
                return self.journal.request(
                    call_once, stage="model", provider=self.model,
                    messages=messages, attempt=attempt,
                )
            return call_once()

        response = self.retry.call(request)
        self._check_cancel()
        run_state.turns += 1
        self.session.append(response.message)
        return response.message
    def _tool_records(self) -> tuple[set[str], set[str]]:
        """返回 (已发起 tool_started 的调用, 已有结果消息的调用)。"""
        started: set[str] = set()
        finished: set[str] = set()
        for record in self.session.records():
            if record["kind"] == "tool_started":
                started.add(record["payload"]["call_id"])
            elif record["kind"] == "message":
                message = record["payload"]
                if message.get("role") == "tool" and message.get("tool_call_id"):
                    finished.add(message["tool_call_id"])
        return started, finished

    def execute_batch(self, run_state: RunState, calls: list[dict[str, Any]]) -> None:
        """先整批预检权限与审批，再逐个执行；未知结果绝不自动重放。"""
        self._check_cancel()

        requests: list[HumanRequest] = []
        started, finished = self._tool_records()
        for call in calls:
            call_id = call.get("id", "")
            if not call_id or call_id in run_state.executed_calls:
                continue
            name = call.get("function", {}).get("name", "")
            if call_id in started and call_id not in finished:
                requests.append(
                    HumanRequest(
                        f"verify:{call_id}",
                        "review",
                        f"工具 {name} 在中断时执行过，结果未知；请核实实际影响。该调用不会自动重放。",
                        {"call_id": call_id, "result_unknown": True},
                    )
                )
                continue
            try:
                tool = self.executor.tools.get(name)
                mode = self.policy.decision(tool)
            except Exception:
                continue
            if mode == "ask" and call_id not in run_state.approvals:
                requests.append(
                    HumanRequest(
                        call_id,
                        "approve",
                        f"是否允许执行工具 {name}？",
                        {
                            "tool": name,
                            "arguments": call.get("function", {}).get("arguments", {}),
                            "identity": _identity(call),
                        },
                    )
                )
        if requests:
            run_state.pending_requests = requests
            raise RunPaused(run_state.run_id, requests)
        run_state.pending_requests = []
        for call in calls:
            self._execute_one(run_state, call)

    def _execute_one(self, run_state: RunState, call: dict[str, Any]) -> None:
        """执行单个调用：先落 tool_started，再执行并归档结果。"""
        call_id = call.get("id", "")
        if not call_id or call_id in run_state.executed_calls:
            return
        function = call.get("function", {})
        name = function.get("name", "")
        self._emit(run_state, "tool_start", tool_name=name, ok=True)
        run_state.tool_calls += 1
        self.session.append_event(
            "tool_started",
            {"call_id": call_id, "tool": name, "arguments": function.get("arguments")},
        )
        self.session.save()
        approval = run_state.approvals.get(call_id)
        if approval is not None and approval.get("approved") is False:
            result = ToolResult(
                False,
                json.dumps({"ok": False, "error": "user denied tool call"}, ensure_ascii=False),
            )
        else:
            result = self.executor.execute(name, function.get("arguments", {}))
        run_state.executed_calls.add(call_id)
        self.session.append(
            ChatMessage("tool", result.content, tool_call_id=call_id, name=name)
        )
        self.session.save()
        self._emit(run_state, "tool_end", tool_name=name, ok=result.ok)

    def run(self, run_state: RunState, *, max_turns: int, max_tool_calls: int) -> str:
        """交替执行模型与工具轮次，直到最终回答或预算耗尽。"""
        while run_state.turns < max_turns:
            if run_state.tool_calls >= max_tool_calls:
                return self.finalize(run_state, partial=True)
            tools = self.policy.filter_definitions(self.executor.tools.definitions())
            assistant = self.completion(run_state, tools=tools)
            if not assistant.tool_calls:
                return assistant.content or ""
            run_state.pending_calls = assistant.tool_calls
            self.session.save()
            self.execute_batch(run_state, assistant.tool_calls)
            run_state.pending_calls = []
        return self.finalize(run_state, partial=True)

    def finalize(self, run_state: RunState, *, partial: bool = False) -> str:
        """预算耗尽后的唯一一次无工具交付机会。"""
        run_state.phase = "finalize"
        instruction = (
            "Execution budget reached. Deliver an honest PARTIAL result now: completed "
            "work, remaining work and limitations. Do not claim unfinished work succeeded."
            if partial
            else "Synthesize the final answer from the available results. No further tools."
        )
        assistant = self.completion(run_state, tools=[])

        if assistant.tool_calls:
            raise AgentError("tool-free synthesis attempted tool calls")
        return assistant.content or ""


__all__ = ["AgentLoop"]
