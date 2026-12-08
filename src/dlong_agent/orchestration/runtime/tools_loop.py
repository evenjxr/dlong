"""按完整批次预检权限、等待审批并恢复未完成的工具调用。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json

from ...errors import AgentError
from ...model import ChatMessage
from .human import HumanRequest, RunPaused
from .tool_executor import ToolResult
from .run_context import RunContext


def _identity(call: dict) -> str:
    """将真实工具名称和参数编码为不可混用的审批身份。"""
    return json.dumps(call.get("function", {}), sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _failure(error: str) -> ToolResult:
    """生成合法、明确未执行的工具失败结果。"""
    return ToolResult(False, json.dumps({"ok": False, "error": error}, ensure_ascii=False))


class ToolsLoop:
    """先预检整个批次，所有人工决定齐全后才预留预算和执行。"""

    def run(self, runtime: RunContext, calls: list[dict]) -> list[ToolResult]:
        """恢复批次状态，不重放已完成或结果不确定的调用。"""
        if runtime.toolset.forbid_tool_calls and calls:
            raise AgentError(f"route {runtime.route} forbids all tool calls")
        ids = [call.get("id") for call in calls]
        if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            raise AgentError("tool calls require unique nonempty ids")
        batch = runtime.loop_state.setdefault("tool_batch", {})
        if batch and batch.get("calls") != calls:
            if not batch.get("finished"):
                raise AgentError("cannot replace unfinished tool batch")
            batch.clear()
        batch.setdefault("calls", deepcopy(calls))
        states = batch.setdefault("states", {})
        decisions = runtime.continuation.setdefault("approval_decisions", {})
        requests: list[HumanRequest] = []
        preflight: dict[str, ToolResult] = {}
        invalid_calls: set[str] = set()

        def decision(call: dict) -> str:
            """执行前重新检查有效权限与执行器权限，人工批准不扩大权限。"""
            if runtime.toolset.forbid_tool_calls:
                return "deny"
            tool = runtime.tools.get(call.get("function", {}).get("name", ""))
            runtime.toolset.policy.check(tool)
            runtime.executor.policy.check(tool)
            values = [runtime.toolset.policy.decision(tool), runtime.executor.policy.decision(tool)]
            return "deny" if "deny" in values else "ask" if "ask" in values else "allow"

        for call in calls:
            call_id = call["id"]
            item = states.setdefault(call_id, {"status": "pending"})
            if item["status"] == "done":
                continue
            # 持久化的 executing 表示可能已经产生副作用，绝不自动重放。
            if item["status"] == "executing":
                request_id = "verify:" + call_id
                verified = decisions.get(request_id)
                if verified is None:
                    requests.append(HumanRequest(request_id, "review", "Tool result is unknown after interruption. Verify actual effects; this call will not be replayed.", {"call_id": call_id, "call": deepcopy(call), "result_unknown": True}))
                else:
                    preflight[call_id] = _failure("tool result unknown; not replayed. Human verification: " + str(verified.get("text") or "no result supplied"))
                continue
            try:
                mode = decision(call)
            except Exception as exc:
                preflight[call_id] = _failure(str(exc) + "; not executed")
                try:
                    runtime.tools.get(call.get("function", {}).get("name", ""))
                except Exception:
                    invalid_calls.add(call_id)
                continue
            if mode == "deny":
                preflight[call_id] = _failure("tool denied by current policy; not executed")
                continue
            approval = decisions.get(call_id)
            if mode == "ask":
                if approval is None or approval.get("identity") != _identity(call):
                    requests.append(HumanRequest(call_id, "approve", f"Approve tool {call.get('function', {}).get('name', '')}?", {"call_id": call_id, "tool": call.get("function", {}).get("name", ""), "arguments": deepcopy(call.get("function", {}).get("arguments", {})), "identity": _identity(call)}))
                elif not approval.get("approved"):
                    preflight[call_id] = _failure("user denied tool call; not executed")

        if requests:
            existing = {request.id for request in runtime.pending_requests}
            for request in requests:
                if request.id not in existing:
                    runtime.pending_requests.append(request)
                    runtime.context.append_record("human_request", {"id": request.id, "kind": request.kind, "prompt": request.prompt, "details": request.details})
            runtime.state.status = "waiting_input"
            runtime.save()
            raise RunPaused(runtime.state.task_id, runtime.pending_requests)
        if runtime.pending_requests:
            raise RunPaused(runtime.state.task_id, runtime.pending_requests)

        def execute(call: dict) -> ToolResult:
            """最后一次权限检查后调用执行器，不在此处重试。"""
            try:
                decision(call)
                function = call.get("function", {})
                return runtime.executor.execute(function.get("name", ""), function.get("arguments", {}))
            except Exception as exc:
                return _failure(str(exc) + "; not executed")

        def finish(call: dict, outcome: ToolResult) -> None:
            """保存实际结果与合法工具消息，然后持久化完成标记。"""
            item = states[call["id"]]
            if item.get("status") == "done":
                return
            item.update(status="done", ok=outcome.ok, content=outcome.content)
            name = call.get("function", {}).get("name", "")
            runtime.context.append(ChatMessage("tool", outcome.content, tool_call_id=call["id"], name=name))
            runtime.save()
            runtime.emit("tool_end", name=name, ok=outcome.ok)
            if runtime.journal:
                metadata = {}
                try:
                    result = json.loads(outcome.content).get("result", {})
                    if isinstance(result, dict):
                        if type(result.get("returncode")) is int:
                            metadata["returncode"] = result["returncode"]
                        if type(result.get("truncated")) is bool:
                            metadata["output_truncated"] = result["truncated"]
                except (ValueError, AttributeError):
                    pass
                runtime.journal.record("tool_end", stage="tool", tool=name, call_id=call["id"], ok=outcome.ok, status="returned" if outcome.ok else "error", output_chars=len(outcome.content), payload=outcome.content, **metadata)

        index = 0
        while index < len(calls):
            runtime.check_cancel()
            call = calls[index]
            if states[call["id"]]["status"] == "done":
                index += 1
                continue
            if call["id"] in preflight:
                if call["id"] in invalid_calls and not states[call["id"]].get("attempt_reserved"):
                    runtime.reserve_tool(call.get("function", {}).get("name", ""))
                    states[call["id"]]["attempt_reserved"] = True
                finish(call, preflight[call["id"]])
                index += 1
                continue
            group = [call]
            try:
                safe = runtime.tools.get(call.get("function", {}).get("name", "")).parallel_safe
            except Exception:
                safe = False
            end = index + 1
            if safe:
                while end < len(calls):
                    next_call = calls[end]
                    if states[next_call["id"]]["status"] != "pending" or next_call["id"] in preflight:
                        break
                    try:
                        if not runtime.tools.get(next_call.get("function", {}).get("name", "")).parallel_safe:
                            break
                    except Exception:
                        break
                    group.append(next_call)
                    end += 1
            runnable = []
            for entry in group:
                if not runtime.check_tool_budget(allow_partial=runtime.deliver_on_exhaustion):
                    finish(entry, _failure("tool budget exhausted; not executed"))
                    continue
                runtime.reserve_tool(entry.get("function", {}).get("name", ""))
                states[entry["id"]]["status"] = "executing"
                runtime.save()
                runnable.append(entry)
            if len(runnable) > 1:
                with ThreadPoolExecutor(max_workers=min(5, len(runnable))) as pool:
                    futures = [(entry, pool.submit(execute, entry)) for entry in runnable]
                    for entry, future in futures:
                        finish(entry, future.result())
            else:
                for entry in runnable:
                    finish(entry, execute(entry))
            index = end
        batch["finished"] = True
        runtime.save()
        return [ToolResult(bool(states[call["id"]]["ok"]), states[call["id"]]["content"]) for call in calls]
