"""终端层：输出端口实现与输入输出驱动；不接触会话内部状态。"""
from __future__ import annotations

from pathlib import Path
import sys

from .agent.run_state import AgentEvent
from .agent.run_state import HumanReply, HumanRequest, RunResult
from .utils.presentation import (
    format_error, format_event, format_human_request, format_log_path, format_result,
)


class _ConsoleOutput:
    """终端私有输出实现：持有终端流与流式去重状态。

    回答走 stdout，其余走 stderr；只在 Terminal 内部构造和使用，
    外界通过终端构造参数（stdout / stderr / verbose）间接配置。
    """

    def __init__(self, *, stdout=None, stderr=None, verbose: bool = False) -> None:
        self._stdout = stdout if stdout is not None else sys.stdout
        self._stderr = stderr if stderr is not None else sys.stderr
        self.verbose = verbose
        self._streamed = ""

    def observe(self, event: AgentEvent) -> None:
        """verbose 模式把生命周期事件格式化到 stderr。"""
        if self.verbose:
            self._stderr.write(format_event(event) + "\n")

    def on_delta(self, text: str) -> None:
        """写出流式片段并记录去重状态。"""
        if text:
            self._streamed += text
            self._stdout.write(text)
            self._stdout.flush()

    def begin(self) -> None:
        """新任务开始：清除上一轮流式去重状态。"""
        self._streamed = ""

    def end_stream(self) -> None:
        """结束流式行；幂等且清除去重状态。"""
        if self._streamed:
            self._stdout.write("\n")
            self._streamed = ""

    def show_result(self, result: str | None) -> None:
        """打印最终结果；与已流式输出一致时只补换行。"""
        text = format_result(self._streamed, result)
        if text or self._streamed:
            self._stdout.write(text + "\n")

    def show_text(self, text: str) -> None:
        """向 stdout 打印一般文本（人工请求等）。"""
        self._stdout.write(text + "\n")

    def show_error(self, error: BaseException) -> None:
        """把错误格式化到 stderr。"""
        self._stderr.write(format_error(error) + "\n")

    def show_hint(self, text: str) -> None:
        """把非错误提示写到 stderr。"""
        self._stderr.write(text + "\n")

    def show_log_path(self, directory: Path | None, run_id: str | None) -> None:
        """提示诊断日志位置；无日志时静默。"""
        line = format_log_path(directory, run_id)
        if line:
            self._stderr.write(line + "\n")


class Terminal:
    """纯终端 I/O：喂输入、展示输出、收集人工回复。

    会话是 SessionAgent 的内部实现；本类只通过 agent 的公开入口
    （start / resume / bind_output / 只读属性）传参，不持有 session。
    """

    def __init__(self, agent, *, verbose: bool = False, stdout=None, stderr=None, reload=None) -> None:
        """只接收展示参数；_ConsoleOutput 是本模块私有实现，外界不可构造。"""
        self.agent = agent
        self._output = _ConsoleOutput(stdout=stdout, stderr=stderr, verbose=verbose)
        self.agent.bind_output(self._output)
        self._reload = reload

    def run(self, prompt: str) -> None:
        """执行一次输入；/resume <run_id> 恢复挂起运行，/reload 热加载配置。"""
        if prompt == "/reload":
            if self._reload is None:
                self._output.show_text("当前终端未配置 reload 回调。")
                return
            self.agent = self._reload()
            self._output.show_text("已重新加载配置，新配置对下一个任务生效。")
            return
        self._output.begin()
        before = self.agent.current_run_id
        try:
            if prompt.startswith("/resume"):
                run_id = prompt.split()[1]
                result = self.agent.resume(run_id, [])
            else:
                result = self.agent.start(prompt)
            if result.status == "waiting_input":
                self.finish(result)
            else:
                self._output.show_result(result.output)
                self._output.show_log_path(result.log_dir, result.run_id)
        except BaseException as exc:
            self._output.end_stream()
            current = self.agent.current_run_id
            if current is not None and current != before:
                self._output.show_log_path(self.agent.log_dir, current)
            raise

    def finish(self, result: RunResult) -> None:
        """展示待决请求；交互环境收集回复并恢复，非交互只给提示。"""
        self._output.end_stream()
        interactive = sys.stdin.isatty()
        for request in result.requests:
            self._output.show_text(format_human_request(request, as_json=not interactive))
        if not interactive:
            self._output.show_hint(
                f"dlong-agent --session_id {result.session_id} '/resume {result.run_id}'"
            )
            return
        replies = [self.collect_reply(request) for request in result.requests]
        try:
            final = self.agent.resume(result.run_id, replies)
        except (EOFError, KeyboardInterrupt):
            self._output.show_text("已保留待决任务，可稍后用 /resume <run_id> 继续。")
            return
        if final.status == "waiting_input":
            self.finish(final)
            return
        self._output.show_result(final.output)
        self._output.show_log_path(final.log_dir, final.run_id)

    def collect_reply(self, request: HumanRequest) -> HumanReply:
        """按请求类型收集一次用户回复。"""
        if request.kind == "review" and not request.details.get("result_unknown"):
            return self._collect_review(request)
        if request.kind == "approve":
            return self._collect_approval(request)
        text = input(f"{request.prompt} ").strip()
        return HumanReply(request.id, text=text or None)

    def _collect_review(self, request: HumanRequest) -> HumanReply:
        """成果审阅：y/n；拒绝时补充修改意见。"""
        while True:
            answer = input(f"{request.prompt} [y/n] ").strip().lower()
            if answer in {"y", "yes"}:
                return HumanReply(request.id, approved=True)
            if answer in {"n", "no"}:
                feedback = input("请补充修改意见：").strip()
                return HumanReply(request.id, approved=False, text=feedback or None)
            self._output.show_text("请输入 y 或 n")

    def _collect_approval(self, request: HumanRequest) -> HumanReply:
        """工具审批：y/n。"""
        while True:
            answer = input(f"{request.prompt} [y/n] ").strip().lower()
            if answer in {"y", "yes"}:
                return HumanReply(request.id, approved=True)
            if answer in {"n", "no"}:
                return HumanReply(request.id, approved=False)
            self._output.show_text("请输入 y 或 n")

    def interact(self) -> None:
        """交互循环：错误不断会话，EOF 退出。"""
        self._output.show_text("dlong-agent interactive mode; Ctrl-D 退出。")
        while True:
            try:
                prompt = input("> ").strip()
            except EOFError:
                break
            if not prompt:
                continue
            try:
                self.run(prompt)
            except Exception as exc:
                self._output.show_error(exc)

__all__ = ["Terminal"]
