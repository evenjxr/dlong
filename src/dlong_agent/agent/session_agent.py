"""SessionAgent：绑定一个会话与一个模型的执行门面。

 用法（对应设计草图）：
     session = Session(...) 或 Session.load(config, session_id)
     agent = SessionAgent(model, session)
     terminal(agent)
 Agent 内部根据 session 记录投影上下文、路由一次、调整执行形态、
 驱动模型与工具循环；上下文从不持久化。
"""
from __future__ import annotations

from ..utils.logging import get_logger

logger = get_logger("agent.session_agent")

from dataclasses import dataclass
import json
from typing import Sequence
import uuid

from .context import Context
from .diagnostics import RunJournal
from .executor import ToolExecutor
from .loop import AgentLoop
from .permissions import ToolPolicy
from .retry import RetryPolicy
from .session import Session
from .run_state import AgentEvent, HumanReply, HumanRequest, RunPaused, RunResult, RunState
from ..utils.errors import AgentError
from ..model import ChatMessage, LLMProvider
from ..tool import ToolContext, ToolRegistry, builtin_tools

@dataclass(frozen=True)
class AgentConfig:
    """执行能力与权限；不持有工作区、会话或存储路径。"""

    max_turns: int = 15
    max_tool_calls: int = 100
    max_plan_repairs: int = 1
    model_retries: int = 2
    allowed_tools: set[str] | None = None
    approval_required_tools: set[str] | None = None
    review_before_completion: bool = False


class SessionAgent:
    """一次绑定 (model, session) 的执行门面；内核组件在构造时组装。"""

    def __init__(
        self,
        model: LLMProvider,
        session: Session,
        config: AgentConfig | None = None,
        *,
        tools: ToolRegistry | None = None,

    ) -> None:
        self.model = model
        self.session = session
        self.config = config or AgentConfig()
        self.tools = tools if tools is not None else builtin_tools()
        self.retry = RetryPolicy(self.config.model_retries)

        self.policy = ToolPolicy(
            self.config.allowed_tools, ask_tools=self.config.approval_required_tools
        )
        self.context = Context(self.session)
        self.executor = ToolExecutor(
            self.tools, ToolContext(self.session.workspace), self.policy
        )
        self.loop = AgentLoop(
            self.model, self.session, self.context, self.executor, self.policy,
            retry=self.retry,
        )
        self._journal: RunJournal | None = None

    def _open_journal(self, run_id: str) -> RunJournal | None:
        """按运行打开诊断日志；未配置日志目录时返回 None。"""
        if self.session.config.log_dir is None:
            return None
        return RunJournal(
            self.session.config.log_dir,
            run_id,
            content=self.session.config.log_content,
            providers=(self.model,),
        )

    # ---- 对外入口 ----

    def run(self, prompt: str) -> str:
        """同步便利入口；等待人工输入时抛出 RunPaused。"""
        result = self.start(prompt)
        if result.status == "waiting_input":
            raise RunPaused(result.run_id, result.requests)
        return result.output or ""

    # ---- 终端协作门面：session 内部状态只从这里以只读形式暴露 ----

    def bind_output(self, output) -> None:
        """绑定输出端口；终端负责传入，内核经会话端口消费。"""
        self.session.output = output

    @property
    def session_id(self) -> str:
        """当前会话标识（只读）。"""
        return self.session.session_id

    @property
    def current_run_id(self) -> str | None:
        """当前或最近一次运行的标识（只读）。"""
        run_state = self.session.run_state
        return run_state.run_id if run_state is not None else None

    @property
    def log_dir(self):
        """诊断日志目录（只读）。"""
        return self.session.config.log_dir

    def start(self, prompt: str) -> RunResult:
        """创建新运行：归档输入、按需压缩、路由并执行。"""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty string")
        if self.session.run_state is not None and self.session.run_state.status in {
            "waiting_input", "running"
        }:
            raise AgentError("a run is pending; resume it before starting another task")
        if not self.session.claim():
            raise AgentError("session is already active or its checkpoint changed")
        run_state = RunState(prompt=prompt)
        self._journal = self._open_journal(run_state.run_id)
        self.loop.journal = self._journal
        try:
            self.session.run_state = run_state
            self.session.append(ChatMessage("user", prompt))
            self.session.save()
            return self._advance(run_state)
        finally:
            self.session.release()
            if self._journal is not None:
                self._journal.close()
                self._journal = None
            self.loop.journal = None

    def resume(self, run_id: str, replies: Sequence[HumanReply]) -> RunResult:
        """应用人工回复并继续原运行；空回复查看待决请求。"""
        run_state = self.session.run_state
        if run_state is None or run_state.run_id != run_id:
            raise AgentError("unknown run_id for this session")
        if run_state.status not in {"waiting_input", "running"}:
            raise AgentError("run is not waiting for input or interrupted")
        if not self.session.claim():
            raise AgentError("session is already active or its checkpoint changed")
        self._journal = self._open_journal(run_id)
        self.loop.journal = self._journal
        try:
            if replies:
                self._apply_replies(run_state, list(replies))
            if not replies and run_state.status == "waiting_input":
                return self._result(
                    run_state, "waiting_input", requests=list(run_state.pending_requests)
                )
            return self._advance(run_state)
        finally:
            self.session.release()
            if self._journal is not None:
                self._journal.close()
                self._journal = None
            self.loop.journal = None

    # ---- 执行流水线 ----

    def _advance(self, run_state: RunState) -> RunResult:
        """编排入口：压缩 → 循环 → 完成。"""
        logger.info("run started: %s", run_state.run_id)
        try:
            self._emit(run_state, "start")
            # 超阈值时压缩上下文（工具结果压 "-"，旧轮摘要）
            if self.context.over_threshold():
                self.context.compact(self.model)
            # 执行循环：模型 ↔ 工具，直到产出最终文本
            output = self.loop.run(
                run_state,
                max_turns=self.config.max_turns,
                max_tool_calls=self.config.max_tool_calls,
            )
            run_state.output = output
            run_state.status = "completed"
            self.session.save()
            logger.info("run completed: %s (turns=%d, tool_calls=%d)",
                        run_state.run_id, run_state.turns, run_state.tool_calls)
            self._emit(run_state, "completion", ok=True)
            # 任务完成后刷新摘要，为下一个任务准备
            self.context.compact(self.model)
            return self._result(run_state, "completed", output)
        except RunPaused:
            run_state.status = "waiting_input"
            self.session.save()
            return self._result(run_state, "waiting_input",
                                requests=list(run_state.pending_requests))
        except BaseException as exc:
            logger.warning("run failed: %s (%s: %s)",
                           run_state.run_id, type(exc).__name__, exc)
            run_state.status = "failed"
            self.session.save()
            self._emit(run_state, "failure", ok=False)
            raise

    def _result(
        self, run_state: RunState, status: str, output: str | None = None, *, requests=None
    ) -> RunResult:
        """构造带会话元数据的运行结果；终端据此展示，不触碰 session。"""
        return RunResult(
            run_state.run_id, status, output, requests or [],
            session_id=self.session.session_id,
            log_dir=self.session.config.log_dir,
        )
    def _pause(self, run_state: RunState, kind: str, prompt: str, details: dict) -> None:
        """记录人工请求并以显式异常挂起当前执行。"""
        request_id = uuid.uuid4().hex
        request = HumanRequest(request_id, kind, prompt, details)
        run_state.pending_requests = [request]
        self.session.append_event(
            "human_request",
            {"id": request_id, "kind": kind, "prompt": prompt, "details": details},
        )
        raise RunPaused(run_state.run_id, [request])

    def _apply_replies(self, run_state: RunState, replies: list[HumanReply]) -> None:
        """整批应用回复：审批绑定身份、澄清重路由、审阅定稿或修订。"""
        if not replies or len({r.request_id for r in replies}) != len(replies):
            raise ValueError("replies must be nonempty and contain unique request IDs")
        by_id = {r.id: r for r in run_state.pending_requests}
        for reply in replies:
            request = by_id.get(reply.request_id)
            if request is None:
                raise ValueError("unknown or already answered human request")
            self.session.append_event(
                "human_reply",
                {"id": reply.request_id, "approved": reply.approved, "text": reply.text},
            )
            if request.kind == "approve":
                if reply.approved is None:
                    raise ValueError("approval reply requires approved")
                run_state.approvals[request.id] = {
                    "approved": reply.approved,
                    "identity": request.details.get("identity"),
                }
            elif request.kind == "clarify":
                if not (reply.text or "").strip():
                    raise ValueError("clarify reply requires text")
                self.session.append(ChatMessage("user", reply.text))
                run_state.phase = "route"
                run_state.route = None
            elif request.kind == "review":
                self._apply_review(run_state, request, reply)
            else:
                raise ValueError(f"unknown request kind: {request.kind}")
            run_state.pending_requests.remove(request)
        if not run_state.pending_requests:
            run_state.status = "running"

    def _apply_review(self, run_state: RunState, request, reply: HumanReply) -> None:
        """处理成果审阅与中断后的结果核实。"""
        if request.details.get("result_unknown"):
            call_id = request.details["call_id"]
            note = (reply.text or "").strip() or "no result supplied"
            self.session.append(
                ChatMessage(
                    "tool",
                    json.dumps(
                        {"ok": False, "error": f"result unknown; human verification: {note}"},
                        ensure_ascii=False,
                    ),
                    tool_call_id=call_id,
                    name=request.details.get("tool", ""),
                )
            )
            run_state.executed_calls.add(call_id)
            run_state.phase = "tools"
            return
        text = (reply.text or "").strip()
        if reply.approved is True:
            run_state.phase = "done"
        elif reply.approved is False and not text or text.lower() in {"stop", "cancel", "reject"}:
            run_state.status = "failed"
            run_state.phase = "failed"
        else:
            run_state.review_note = text or "Revise the draft."
            run_state.phase = "revise"

    def _emit(self, run_state: RunState, kind: str, **fields) -> None:
        if self.session.output is None:
            return
        try:
            self.session.output.observe(
                AgentEvent(
                    kind=kind, run_id=run_state.run_id, turn=run_state.turns,
                    tool_calls=run_state.tool_calls, **fields,
                )
            )
        except Exception:
            pass


__all__ = ["SessionAgent", "AgentConfig"]
