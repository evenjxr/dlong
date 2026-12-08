"""组装依赖，管理会话与可以暂停、恢复的任务生命周期。"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
import time
import uuid
import threading

from ..errors import AgentError
from ..model import ChatMessage, LLMProvider
from ..tool import ToolContext, ToolRegistry
from .context import ContextView, ConversationContext, validate_workspace
from .runtime.permissions import ToolsetPolicy, ToolPolicy
from .runtime.tool_executor import ToolExecutor
from .strategies.registry import IntentStrategy, StrategyRegistry
from .runtime.task_state import TaskPlan, AgentEvent, TaskState
from .runtime.retry import RetryPolicy
from .routing.router import RouteTarget, StructuredRouter
from .runtime.run_context import RunContext
from .runtime.agent_loop import AgentLoop
from .runtime.diagnostics import RunJournal
from .runtime.human import HumanReply, RunPaused, RunResult
from .runtime.storage import SessionStore

DEFAULT_PROMPT = """You are a helpful coding agent. Use tools when they improve accuracy.
For greetings and simple document reading/writing, work directly without a plan.
For complex multi-step work, use the structured planner and sequential executor.
Never claim checks/tests were run unless tool results support that claim. Plan evidence is your note, not independent verification.
Finish all planned steps (or explicitly skip with reason) before giving a final answer."""


@dataclass
class AgentConfig:
    """配置工作区、权限、执行预算以及状态、会话与日志存储。"""
    system_prompt: str = DEFAULT_PROMPT
    max_turns: int = 15
    workspace: Path = Path(".")
    shell_enabled: bool = True
    max_context_messages: int = 100
    allowed_tools: set[str] | None = None
    model_retries: int = 2
    max_tool_calls: int = 100
    max_plan_repairs: int = 1
    compact_tool_output_chars: int | None = None
    input_token_budget: int | None = None
    approval_required_tools: set[str] | None = None
    review_before_completion: bool = False
    session_db: Path | None = None
    log_dir: Path | None = None
    log_content: bool = False


class Agent:
    """一个工作区固定的会话；运行到人工边界即返回，不隐式读取用户输入。"""

    def __init__(
        self, provider: LLMProvider, tools: ToolRegistry,
        config: AgentConfig | None = None, *,
        observer: Callable[[AgentEvent], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
        router: StructuredRouter | None = None,
        strategies: StrategyRegistry | None = None,
        tool_selector: Callable | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> None:
        self.provider, self.tools = provider, tools
        self.router = router
        self.tool_selector, self.on_delta = tool_selector, on_delta
        self.strategies = strategies if strategies is not None else StrategyRegistry.defaults()
        self.config = config or AgentConfig()
        if self.config.max_turns < 1 or self.config.max_tool_calls < 0:
            raise ValueError("max_turns must be positive and max_tool_calls nonnegative")
        if type(self.config.max_plan_repairs) is not int or self.config.max_plan_repairs < 0:
            raise ValueError("max_plan_repairs must be a nonnegative integer")
        workspace = validate_workspace(self.config.workspace)
        self.context = ConversationContext(
            self.config.system_prompt, workspace,
            max_messages=self.config.max_context_messages,
            compact_tool_output_chars=self.config.compact_tool_output_chars,
            input_token_budget=self.config.input_token_budget,
        )
        self.tool_context = ToolContext(workspace)
        allowed = self.config.allowed_tools
        if not self.config.shell_enabled:
            names = {d["function"]["name"] for d in tools.definitions()}
            allowed = (names if allowed is None else allowed) - {"shell"}
        self.policy = ToolPolicy(allowed, ask_tools=self.config.approval_required_tools)
        self.executor = ToolExecutor(tools, self.tool_context, self.policy)
        self.retry = RetryPolicy(self.config.model_retries)
        self.observer, self.cancelled = observer, cancelled
        if self.config.session_db is not None:
            path = Path(self.config.session_db)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.session_store = SessionStore(path)
        else:
            self.session_store = None
        self.state: TaskState | None = None
        self.plan = TaskPlan()
        self._runs: dict[str, RunContext] = {}
        self._lock = threading.RLock()
        self._lock = threading.RLock()

    def _new_runtime(self) -> RunContext:
        runtime = RunContext(
            provider=self.provider, tools=self.tools, executor=self.executor,
            context=self.context, view=ContextView(), retry=self.retry,
            toolset=ToolsetPolicy().resolve(self.policy),
            observer=self.observer, cancelled=self.cancelled,
            session_store=self.session_store,
            max_turns=self.config.max_turns, max_tool_calls=self.config.max_tool_calls,
            max_plan_repairs=self.config.max_plan_repairs,
            tool_selector=self.tool_selector, on_delta=self.on_delta,
        )
        self.state, self.plan = runtime.state, runtime.plan
        return runtime

    def _apply_strategy(self, runtime: RunContext, strategy: IntentStrategy) -> None:
        runtime.toolset = strategy.toolset.resolve(self.policy)
        runtime.view = strategy.context
        runtime.max_turns = min(self.config.max_turns, strategy.turn_limit or self.config.max_turns)
        runtime.stream_output = strategy.stream_output
        runtime.response_temperature = strategy.response_temperature
        runtime.deliver_on_exhaustion = strategy.deliver_on_exhaustion

    def run(self, user_input: str) -> str:
        """同步便利入口；等待人工输入时抛出 RunPaused，而不是假报任务完成。"""
        result = self.start(user_input)
        if result.status == "waiting_input":
            raise RunPaused(result.run_id, result.requests)
        return result.output or ""

    def start(self, user_input: str) -> RunResult:
        """创建一个新运行；同一会话有未决请求时必须先 resume。"""
        with self._lock:
            return self._start_locked(user_input)

    def _start_locked(self, user_input: str) -> RunResult:
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("user_input must be a nonempty string")
        if any(run.state.status == "waiting_input" for run in self._runs.values()):
            raise AgentError("a run is waiting for input; resume it before starting another task")
        runtime = self._new_runtime()
        checkpoint = self.context.snapshot()
        checkpoint.pop("records", None)
        runtime.continuation["_agent"] = {
            "task": user_input, "checkpoint": checkpoint, "routed": False,
            "review_required": self.config.review_before_completion,
        }
        self.context.bind_run(runtime.state.task_id)
        self.context.append(ChatMessage("user", user_input))
        self._runs[runtime.state.task_id] = runtime
        claimed = False
        if self.session_store is not None:
            runtime.save()
            claimed = self.session_store.claim(runtime.state.task_id)
            if not claimed:
                raise AgentError("run is already active")
        try:
            return self._advance(runtime)
        finally:
            if claimed:
                self.session_store.release(runtime.state.task_id)

    def resume(self, run_id: str, replies: Sequence[HumanReply]) -> RunResult:
        """在原任务检查点继续；空回复只读取待决请求，不执行模型或工具。"""
        with self._lock:
            return self._resume_locked(run_id, replies)

    def _resume_locked(self, run_id: str, replies: Sequence[HumanReply]) -> RunResult:
        runtime = self._runs.get(run_id)
        loaded_version = None
        if runtime is None or self.session_store is not None:
            saved = self.session_store.load(run_id) if self.session_store else None
            if saved is None:
                raise AgentError("unknown run_id")
            loaded_version = saved["_store_version"]
            context = ConversationContext.from_snapshot(saved["context"])
            if context.workspace.resolve() != self.tool_context.workspace.resolve():
                raise AgentError("saved run belongs to a different workspace")
            self.context = context
            runtime = self._new_runtime()
            runtime.restore_snapshot(saved)
            self.context.bind_run(run_id)
            self._runs[run_id] = runtime
        self.context = runtime.context
        self.state, self.plan = runtime.state, runtime.plan
        recovering = runtime.state.status == "running"
        if runtime.state.status not in {"waiting_input", "running"}:
            raise AgentError("run is not waiting for input or interrupted")
        if not replies and not recovering:
            return self._result(runtime)
        if recovering and replies:
            raise ValueError("recover the interrupted run before replying to new requests")
        claimed = False
        if self.session_store is not None:
            # 必须占有实际加载的版本，不能用二次读取的新版本替旧检查点背书。
            claimed = self.session_store.claim(run_id, loaded_version)
            if not claimed:
                raise AgentError("run is already being resumed or its checkpoint changed")
        try:
            if recovering:
                return self._advance(runtime)
            runtime.apply_replies(list(replies))
            metadata = runtime.continuation.get("_agent", {})
            decisions = runtime.loop_state.get("decisions", {})
            review_id = metadata.get("review_request_id")
            clarify_id = metadata.get("clarify_request_id")
            if review_id and review_id in decisions:
                metadata.pop("review_request_id", None)
                decision = decisions[review_id]
                if decision.get("approved") is True:
                    metadata["reviewed"] = True
                elif (decision.get("approved") is False and not (decision.get("text") or "").strip()) or (decision.get("text") or "").strip().lower() in {"stop", "cancel", "reject"}:
                    runtime.state.status = "failed"
                    runtime.state.failure_type = "review_rejected"
                    runtime.save()
                    return self._result(runtime)
                else:
                    metadata.pop("output", None)
                    metadata["review_revision"] = decision.get("text") or "Revise the draft."
                    metadata["reviewed"] = False
            if clarify_id and clarify_id in decisions:
                metadata.pop("clarify_request_id", None)
                metadata["routed"] = False
                metadata["route_input"] = decisions[clarify_id].get("text") or metadata["task"]
                runtime.route = "default"
                runtime.continuation = {"_agent": metadata}
                runtime.loop_state = {}
            if runtime.pending_requests:
                return self._result(runtime)
            return self._advance(runtime)
        finally:
            if claimed:
                self.session_store.release(run_id)

    def _result(self, runtime: RunContext, output: str | None = None) -> RunResult:
        return RunResult(runtime.state.task_id, runtime.state.status, output,
                         list(runtime.pending_requests))

    def _advance(self, runtime: RunContext) -> RunResult:
        """恢复已选工作流；RunPaused 不回滚记录，失败仅回滚工作历史。"""
        metadata = runtime.continuation["_agent"]
        delivered = False

        def deliver(delta: str) -> None:
            nonlocal delivered
            if delta:
                delivered = True
                self.on_delta(delta)

        # 审阅前的内容通过 HumanRequest 展示为草案，批准后才交付最终文本。
        review_required = metadata.get("review_required", False)
        runtime.on_delta = deliver if self.on_delta is not None and not review_required else None
        if self.config.log_dir is not None:
            runtime.journal = RunJournal(
                self.config.log_dir, runtime.state.task_id, content=self.config.log_content,
                providers=(self.provider, getattr(self.router, "provider", None)),
            )
        bind_journal = getattr(self.router, "bind_journal", None)
        if callable(bind_journal):
            bind_journal(runtime.journal)
        try:
            runtime.check_cancel()
            if runtime.journal:
                runtime.journal.record("task_resume" if metadata.get("started") else "task_start",
                                       route=runtime.route, model=getattr(self.provider, "model", None),
                                       provider=type(self.provider).__name__)
            metadata["started"] = True
            if not metadata["routed"]:
                runtime.emit("start")
                runtime.save()
                bind_context = getattr(self.router, "bind_context", None)
                if callable(bind_context):
                    bind_context(self.context)
                if isinstance(self.router, StructuredRouter):
                    decision = self.router.decide(
                        metadata.get("route_input", metadata["task"]), self.context,
                        tools=self.policy.filter_definitions(self.tools.definitions()),
                    )
                else:
                    decision = self.router.decide(metadata.get("route_input", metadata["task"]), self.context) if self.router else None
                route = decision.route if decision else "default"
                runtime.route = route.value if isinstance(route, RouteTarget) else route
                self._apply_strategy(runtime, self.strategies.get(runtime.route))
                metadata["routed"] = True
                runtime.emit("route_selected")
            else:
                decision = None
            if "output" not in metadata:
                if metadata.get("review_revision"):
                    original = runtime.view
                    from dataclasses import replace
                    runtime.view = replace(original, instructions=original.instructions + "\nRevise the draft using the latest human review. No tools are available.")
                    try:
                        runtime.reserve_turn()
                        assistant = AgentLoop().completion(runtime, tools=[], stream=False)
                        if assistant.tool_calls:
                            raise AgentError("review revision attempted tool calls")
                        output = assistant.content or ""
                    finally:
                        runtime.view = original
                    metadata.pop("review_revision", None)
                else:
                    strategy = self.strategies.get(runtime.route)
                    output = strategy.handler(runtime, metadata["task"], decision)
                runtime.check_cancel()
                metadata["output"] = output
            output = metadata["output"]
            if review_required and not metadata.get("reviewed"):
                request_id = uuid.uuid4().hex
                metadata["review_request_id"] = request_id
                runtime.pause("review", "Review the proposed final answer before completion.", {"output": output}, request_id=request_id)
            if not delivered and output and self.on_delta is not None:
                self.on_delta(output)
            self.context.append_record("final_output", {"partial": runtime.partial, "assistant_record_id": next((record["record_id"] for record in reversed(self.context.records()) if record.get("payload", {}).get("role") == "assistant"), None)})
            runtime.state.status = "partial" if runtime.partial else "completed"
            runtime.save()
            runtime.emit("completion", ok=True)
            if runtime.journal:
                runtime.journal.record("task_end", status=runtime.state.status, turns=runtime.state.turns,
                                       tool_calls=runtime.state.tool_calls,
                                       duration_seconds=time.monotonic() - runtime.journal.started)
            return self._result(runtime, output)
        except RunPaused:
            for request in runtime.pending_requests:
                if request.kind == "clarify":
                    metadata["clarify_request_id"] = request.id
            runtime.state.status = "waiting_input"
            runtime.save()
            return self._result(runtime)
        except BaseException as exc:
            if runtime.journal:
                runtime.journal.failure("task_failure", exc, status="failed",
                                        turns=runtime.state.turns, tool_calls=runtime.state.tool_calls)
            self.context.restore(metadata["checkpoint"])
            runtime.state.status = "failed"
            runtime.state.failure_type = type(exc).__name__
            try:
                runtime.save()
            except AgentError:
                pass
            runtime.emit("failure", ok=False)
            raise
        finally:
            if callable(bind_journal):
                bind_journal(None)
            if runtime.journal:
                runtime.journal.close()
                runtime.journal = None
