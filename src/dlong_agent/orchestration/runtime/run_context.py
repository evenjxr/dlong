"""共享单次运行的依赖、实时状态、预算、事件和取消信号，不拥有执行循环。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable
import sqlite3

from ...errors import AgentError
from ...model import LLMProvider
from ...tool import ToolRegistry
from ..context import ConversationContext, ContextView
from .tool_executor import ToolExecutor
from .permissions import EffectiveToolset, ToolPolicy, ToolsetPolicy
from .retry import RetryPolicy
from .task_state import AgentEvent, EventKind, PlanStep, TaskPlan, TaskState
from .diagnostics import RunJournal
from .human import HumanReply, HumanRequest, RunPaused
from .storage import SessionStore


@dataclass
class RunContext:
    """汇集执行所需服务和可变任务状态，供处理器与循环共同使用。"""
    provider: LLMProvider
    tools: ToolRegistry
    executor: ToolExecutor
    context: ConversationContext
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    toolset: EffectiveToolset = field(default_factory=lambda: ToolsetPolicy().resolve(ToolPolicy()))
    view: ContextView = field(default_factory=ContextView)
    continuation: dict = field(default_factory=dict)
    loop_state: dict = field(default_factory=dict)
    pending_requests: list[HumanRequest] = field(default_factory=list)
    session_store: SessionStore | None = None
    review_before_completion: bool = False
    max_maintenance_calls: int = 2
    maintenance_calls: int = 0
    _root: Any = field(default=None, repr=False)
    state: TaskState = field(default_factory=TaskState)
    plan: TaskPlan = field(default_factory=TaskPlan)
    max_turns: int = 12
    max_tool_calls: int = 100
    max_plan_repairs: int = 1
    route: str = "default"
    environment_calls: int = 0
    tool_selector: Callable | None = None
    on_delta: Callable[[str], None] | None = None
    stop_after_failures: int | None = None
    partial: bool = False
    stream_output: bool = False
    stream_final: bool = True
    response_temperature: float | None = 0
    deliver_on_exhaustion: bool = False
    observer: Callable[[AgentEvent], None] | None = None
    cancelled: Callable[[], bool] | None = None
    journal: RunJournal | None = None

    def __post_init__(self) -> None:
        """校验模型轮次、工具调用及计划修复预算。"""
        if self.continuation is None:
            self.continuation = {}
        if self.loop_state is None:
            self.loop_state = {}
        if (self.max_turns < 1 or self.max_tool_calls < 0
                or type(self.max_plan_repairs) is not int or self.max_plan_repairs < 0):
            raise ValueError("invalid runtime budgets")

    def emit(self, kind: EventKind, *, name: str | None = None, ok: bool | None = None) -> None:
        """记录生命周期事件并通知观察者，忽略观察者异常。"""
        if self.journal:
            self.journal.record(kind, stage="lifecycle", turn=self.state.turns,
                                tool_calls=self.state.tool_calls, tool=name, ok=ok,
                                route=self.route if kind == "route_selected" else None)
        if self.observer is None:
            return
        try:
            self.observer(
                AgentEvent(
                    kind=kind,
                    route=self.route if kind == "route_selected" else None,
                    task_id=self.state.task_id,
                    turn=self.state.turns,
                    tool_calls=self.state.tool_calls,
                    tool_name=name,
                    ok=ok,
                )
            )
        except Exception:
            pass

    def reserve_turn(self) -> None:
        """检查取消状态与轮次预算后占用一个模型执行轮次。"""
        self.check_cancel()
        if self.state.turns >= self.max_turns:
            raise AgentError(f"agent exceeded max_turns={self.max_turns}")
        self.state.turns += 1

    def check_tool_budget(self, *, allow_partial: bool = False) -> bool:
        """检查意图级和全局工具预算，不预留也不执行调用。"""
        limit = self.toolset.max_environment_calls
        if limit is not None and self.environment_calls >= limit:
            error = f"{self.route} route exceeded {limit} environment tool call budget"
        elif self.state.tool_calls >= self.max_tool_calls:
            error = f"agent exceeded max_tool_calls={self.max_tool_calls}"
        else:
            return True
        if not allow_partial:
            raise AgentError(error)
        self.partial = True
        return False

    def pause(self, kind: str, prompt: str, details: dict | None = None, *, request_id: str | None = None) -> None:
        """记录人工请求并以显式异常结束当前执行边界。"""
        import uuid
        request = HumanRequest(request_id or uuid.uuid4().hex, kind, prompt, details or {})
        self.pending_requests.append(request)
        self.context.append_record("human_request", {"id": request.id, "kind": kind, "prompt": prompt, "details": request.details})
        self.state.status = "waiting_input"
        self.loop_state["awaiting_human"] = True
        self.save()
        raise RunPaused(self.state.task_id, self.pending_requests)

    def apply_replies(self, replies: list[HumanReply] | tuple[HumanReply, ...]) -> None:
        """整批校验并应用人工回复；任何无效回复都不会部分消费。"""
        if not replies or len({reply.request_id for reply in replies}) != len(replies):
            raise ValueError("replies must be nonempty and contain unique request IDs")
        by_id = {request.id: request for request in self.pending_requests}
        if any(reply.request_id not in by_id for reply in replies):
            raise ValueError("unknown or already answered human request")
        for reply in replies:
            request = by_id[reply.request_id]
            if request.kind == "approve" and reply.approved is None:
                raise ValueError("approval reply requires approved")
            if request.kind != "approve" and reply.approved is None and reply.text is None:
                raise ValueError("reply requires approved or text")
        for reply in replies:
            request = by_id[reply.request_id]
            decision = {"approved": reply.approved, "text": reply.text, "details": request.details, "identity": request.details.get("identity")}
            self.continuation.setdefault("approval_decisions", {})[request.id] = decision
            self.loop_state.setdefault("decisions", {})[request.id] = decision
            self.context.append_record("human_reply", {"request_id": request.id, "approved": reply.approved, "text": reply.text})
            if request.kind != "approve" and not request.details.get("result_unknown") and reply.text is not None:
                from ...model import ChatMessage
                self.context.append(ChatMessage("user", reply.text), kind="human_reply")
            self.pending_requests.remove(request)
        if not self.pending_requests:
            self.state.status = "running"
            self.loop_state.pop("awaiting_human", None)
        self.save()

    def snapshot(self) -> dict:
        """导出不含模型客户端、工具连接和凭据的可恢复快照。"""
        context_snapshot = self.context.snapshot()
        plan_steps = [{"id": step.id, "title": step.title, "status": step.status, "evidence": step.evidence} for step in self.plan.steps]
        return {"version": 1, "state": {"task_id": self.state.task_id, "status": self.state.status, "phase": getattr(self.state, "phase", "running"), "turns": self.state.turns, "finalizations": self.state.finalizations, "tool_calls": self.state.tool_calls, "plan": self.state.plan, "failure_type": self.state.failure_type, "continuation": self.state.continuation}, "continuation": self.continuation, "loop_state": self.loop_state, "pending_requests": [{"id": r.id, "kind": r.kind, "prompt": r.prompt, "details": r.details} for r in self.pending_requests], "context": context_snapshot, "route": self.route, "environment_calls": self.environment_calls, "partial": self.partial, "maintenance_calls": self.maintenance_calls, "plan_steps": plan_steps, "budgets": {"max_turns": self.max_turns, "max_tool_calls": self.max_tool_calls, "max_plan_repairs": self.max_plan_repairs}, "view": asdict(self.view), "toolset": {"allowed_tools": sorted(self.toolset.policy.allowed_tools) if self.toolset.policy.allowed_tools is not None else None, "ask_tools": sorted(self.toolset.policy.ask_tools), "max_environment_calls": self.toolset.max_environment_calls, "forbid_tool_calls": self.toolset.forbid_tool_calls}, "settings": {"stop_after_failures": self.stop_after_failures, "deliver_on_exhaustion": self.deliver_on_exhaustion, "response_temperature": self.response_temperature}}

    def restore(self, snapshot: dict) -> None:
        """restore_snapshot 的简短别名，供 Agent 恢复检查点。"""
        self.restore_snapshot(snapshot)

    def restore_snapshot(self, snapshot: dict) -> None:
        """恢复可变状态；依赖对象由当前 Agent 重新注入。"""
        raw = snapshot.get("state", snapshot)
        for name in ("task_id", "status", "turns", "finalizations", "tool_calls", "plan", "failure_type", "phase"):
            if name in raw:
                setattr(self.state, name, raw[name])
        self.continuation = dict(snapshot.get("continuation", raw.get("continuation", {})))
        self.loop_state = dict(snapshot.get("loop_state", {}))
        self.pending_requests = [HumanRequest(**item) for item in snapshot.get("pending_requests", [])]
        self.environment_calls = int(snapshot.get("environment_calls", self.environment_calls))
        self.partial = bool(snapshot.get("partial", self.partial))
        self.maintenance_calls = int(snapshot.get("maintenance_calls", 0))
        self.route = snapshot.get("route", self.route)
        budgets = snapshot.get("budgets", {})
        for name in ("max_turns", "max_tool_calls", "max_plan_repairs"):
            if name in budgets:
                setattr(self, name, budgets[name])
        self.plan.steps = [PlanStep(**item) for item in snapshot.get("plan_steps", [])]
        if "view" in snapshot:
            self.view = ContextView(**snapshot["view"])
        saved = snapshot.get("toolset")
        if saved:
            self.toolset = ToolsetPolicy(allowed_tools=saved.get("allowed_tools"), ask_tools=frozenset(saved.get("ask_tools", [])), max_environment_calls=saved.get("max_environment_calls"), forbid_tool_calls=saved.get("forbid_tool_calls", False)).resolve(self.executor.policy)
        for name, value in snapshot.get("settings", {}).items():
            setattr(self, name, value)
        if snapshot.get("context") is not None:
            self.context.restore(snapshot["context"])

    @property
    def workflow(self) -> dict:
        """提供策略流程状态的可读别名。"""
        return self.continuation

    @workflow.setter
    def workflow(self, value: dict) -> None:
        """替换策略继续位置。"""
        self.continuation = value

    def fork_step(self, context: ConversationContext, allowed_tools: set[str], *, loop_state: dict | None = None) -> RunContext:
        """隔离步骤消息并共享任务状态、计划和最终交付额度；处理器即使失败也回写环境调用数，步骤权限只能收窄父意图权限。"""
        child = replace(
            self,
            context=context,
            _root=self._root or self,
            loop_state=loop_state if loop_state is not None else {},
            on_delta=None,
            stream_output=False,
            stream_final=False,
            stop_after_failures=2,
            view=ContextView(history_turns=0),
            partial=False,
            toolset=ToolsetPolicy(
                allowed_tools=frozenset(allowed_tools),
                max_environment_calls=self.toolset.max_environment_calls,
                forbid_tool_calls=self.toolset.forbid_tool_calls,
            ).resolve(self.toolset.policy),
        )
        return child

    def reserve_tool(self, name: str) -> None:
        """检查取消状态与预算，占用一次工具调用并持久化和发出开始事件。"""
        self.check_cancel()
        self.check_tool_budget()
        self.state.tool_calls += 1
        self.environment_calls += 1
        self.save()
        self.emit("tool_start", name=name)
        if self.journal:
            self.journal.record("tool_begin", stage="tool", tool=name, turn=self.state.turns)

    def reserve_finalization(self) -> None:
        """检查取消状态并预留至多一次的无工具最终交付机会。"""
        self.check_cancel()
        if self.state.finalizations >= 1:
            raise AgentError("reserved final delivery already used")
        self.state.finalizations += 1

    def check_cancel(self) -> None:
        """在收到取消信号时中止任务，但不撤销已执行的副作用。"""
        if self.cancelled and self.cancelled():
            raise AgentError("task cancelled (already executed effects are not undone)")

    def save(self) -> None:
        """提取计划状态元数据并按需保存任务快照，不保存交付物正文。"""
        self.state.plan = [
            {"id": step.id, "title": step.title, "status": step.status, "evidence": step.evidence}
            for step in self.plan.steps
        ]
        if self._root is not None:
            self._root.environment_calls = self.environment_calls
            self._root.maintenance_calls = self.maintenance_calls
            self._root.save()
            return
        if self.session_store:
            try:
                snap = self.snapshot()
                records = snap.get("context", {}).get("records", []) if isinstance(snap.get("context"), dict) else []
                self.session_store.save(self.state.task_id, snap, records)
            except (OSError, ValueError, sqlite3.Error) as exc:
                raise AgentError("cannot persist session checkpoint") from exc
