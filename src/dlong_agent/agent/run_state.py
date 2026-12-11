"""运行状态、生命周期事件与人工交互协议。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import uuid


@dataclass(frozen=True)
class AgentEvent:
    """携带任务生命周期事件的最小元数据。"""

    kind: str
    run_id: str
    turn: int
    tool_calls: int
    tool_name: str | None = None
    ok: bool | None = None
    route: str | None = None


@dataclass(frozen=True)
class HumanRequest:
    """一次需要用户决定的澄清、审批或审阅请求。"""

    id: str
    kind: str
    prompt: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HumanReply:
    """绑定到请求的用户回复；审批使用 approved，其余使用 text。"""

    request_id: str
    approved: bool | None = None
    text: str | None = None


@dataclass
class RunResult:
    """一次运行对外可见的结果；等待输入不伪装为完成。

    session_id 与 log_dir 是展示所需的元数据，由 SessionAgent 填充；
    终端只消费结果对象，不接触会话内部。
    """

    run_id: str
    status: str
    output: str | None = None
    requests: list[HumanRequest] = field(default_factory=list)
    session_id: str | None = None
    log_dir: Path | None = None


class RunPaused(Exception):
    """运行在明确人工边界暂停。"""

    def __init__(self, run_id: str, requests: list[HumanRequest]):
        self.run_id = run_id
        self.requests = list(requests)
        super().__init__(f"run {run_id} paused for human input")


@dataclass
class RunState:
    """单次运行的执行状态；可序列化，用于暂停与崩溃恢复。"""

    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = "running"
    route: str | None = None
    turns: int = 0
    tool_calls: int = 0
    phase: str = "route"          # route | loop | tools | finalize
    prompt: str = ""
    output: str | None = None
    review_note: str | None = None
    plan: list[dict[str, Any]] = field(default_factory=list)
    pending_calls: list[dict[str, Any]] = field(default_factory=list)
    pending_requests: list[HumanRequest] = field(default_factory=list)
    approvals: dict[str, dict[str, Any]] = field(default_factory=dict)
    executed_calls: set[str] = field(default_factory=set)

    def snapshot(self) -> dict[str, Any]:
        """导出纯数据快照；executed_calls 转为列表以便 JSON 序列化。"""
        data = asdict(self)
        data["executed_calls"] = sorted(self.executed_calls)
        return data

    @classmethod
    def restore(cls, raw: dict[str, Any]) -> "RunState":
        """从快照恢复运行状态；未知字段忽略，缺失字段取默认值。"""
        state = cls()
        for key, value in raw.items():
            if key == "executed_calls":
                state.executed_calls = set(value)
            elif hasattr(state, key):
                setattr(state, key, value)
        state.pending_requests = [
            HumanRequest(**item) for item in raw.get("pending_requests", [])
        ]
        return state


__all__ = [
    "AgentEvent", "HumanRequest", "HumanReply", "RunResult", "RunPaused", "RunState",
]
