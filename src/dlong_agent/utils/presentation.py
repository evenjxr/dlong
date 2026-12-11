"""无副作用的终端展示格式化函数；调用处直接 import，不当参数传递。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..agent.run_state import AgentEvent, HumanRequest


def format_event(event: "AgentEvent") -> str:
    """把生命周期事件格式化为单行 stderr 文本。"""
    parts = [f"[{event.kind}]", f"turn={event.turn}", f"calls={event.tool_calls}", f"ok={event.ok}"]
    if event.route:
        parts.append(f"route={event.route}")
    return " ".join(parts)


def format_error(error: BaseException) -> str:
    """把异常格式化为用户可读的单行错误。"""
    return f"错误：{error}"


def format_log_path(directory: Path | None, run_id: str | None) -> str | None:
    """返回诊断日志路径文本；目录或 run 缺失时返回 None。"""
    if directory is None or not run_id:
        return None
    return f"诊断日志：{directory}/{run_id}.jsonl"


def format_result(streamed: str, result: str | None) -> str:
    """对比已流式输出内容与最终结果，返回仍需打印的文本。"""
    if result is None:
        return "\n[最终结果]\n" if streamed else ""
    if not streamed:
        return result
    if result == streamed:
        return ""
    return f"\n[最终结果]\n{result}"


def format_human_request(request: "HumanRequest", *, as_json: bool = False) -> str:
    """格式化人工请求；默认人读文本，as_json 供非交互环境展示。"""
    if as_json:
        return json.dumps(
            {
                "id": request.id,
                "kind": request.kind,
                "prompt": request.prompt,
                "details": request.details,
            },
            ensure_ascii=False,
            indent=2,
        )
    text = f"\n[{request.kind}] {request.prompt}"
    if request.details:
        text += "\n" + json.dumps(request.details, ensure_ascii=False, indent=2)
    return text


__all__ = [
    "format_event", "format_error", "format_log_path",
    "format_result", "format_human_request",
]
