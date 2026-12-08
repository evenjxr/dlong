"""人工交互协议：请求、回复、暂停与运行结果。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class HumanRequest:
    """描述一次需要用户决定的澄清、审批或审阅请求。"""
    id: str
    kind: str
    prompt: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HumanReply:
    """绑定到请求的用户回复；审批使用 approved，澄清/审阅使用 text。"""
    request_id: str
    approved: bool | None = None
    text: str | None = None


@dataclass
class RunResult:
    """一次运行对外可见的结果，不将等待输入伪装成完成。"""
    run_id: str
    status: str
    output: str | None = None
    requests: list[HumanRequest] = field(default_factory=list)


class RunPaused(Exception):
    """运行在明确人工边界暂停，供同步便利入口转换或直接捕获。"""

    def __init__(self, run_id: str, requests: list[HumanRequest]):
        self.run_id = run_id
        self.requests = list(requests)
        super().__init__(f"run {run_id} paused for human input")
