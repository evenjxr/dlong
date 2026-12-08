"""维护实时任务和计划状态及可选的脱敏元数据快照，不作为重放日志。"""
from dataclasses import asdict, dataclass, field
from typing import Literal
import uuid

EventKind = Literal[
    "start", "route_selected", "model", "planner", "tool_start", "tool_end", "plan",
    "step_start", "step_end", "replan", "completion", "failure",
]


@dataclass(frozen=True)
class AgentEvent:
    """携带任务生命周期事件的最小状态与工具元数据。"""
    kind: EventKind
    task_id: str
    turn: int
    tool_calls: int
    tool_name: str | None = None
    ok: bool | None = None
    route: str | None = None


@dataclass
class TaskState:
    """记录单次任务的状态、预算使用量和可恢复流程元数据。"""
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = "running"
    phase: str = "running"
    turns: int = 0
    finalizations: int = 0  # At most one reserved tool-free delivery, separate from execution rounds.
    tool_calls: int = 0
    plan: list[dict] = field(default_factory=list)
    failure_type: str | None = None
    continuation: dict = field(default_factory=dict)



@dataclass(frozen=True)
class PlanStep:
    """保存单个计划步骤的标识、标题、状态和证据说明。"""
    id: str
    title: str
    status: str
    evidence: str = ""


class TaskPlan:
    """持有当前任务的有序计划步骤。"""
    def __init__(self) -> None:
        """初始化空的计划步骤列表。"""
        self.steps: list[PlanStep] = []

    @property
    def complete(self) -> bool:
        """仅在计划非空且所有步骤均已完成或跳过时返回真。"""
        return bool(self.steps) and all(s.status in {"done", "skipped"} for s in self.steps)
