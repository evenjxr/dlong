"""启动 Agent，并用同一套暂停协议处理终端澄清、审批与成果审阅。"""
from __future__ import annotations

import argparse
import json
import sys

from .config import load_config
from .errors import AgentError
from .model import ProviderFactory
from .orchestration import Agent, StructuredRouter
from .orchestration.runtime.human import HumanReply
from .tool import builtin_tools


def collect_reply(request):
    """展示真实待决内容；空输入不代表批准，拒绝时允许附带修改意见。"""
    print(f"\n[{request.kind}] {request.prompt}")
    if request.details:
        print(json.dumps(request.details, ensure_ascii=False, indent=2))
    if request.kind == "clarify":
        while True:
            text = input("补充说明：").strip()
            if text:
                return HumanReply(request.id, text=text)
            print("请输入补充说明；Ctrl-D 可以保留任务稍后继续。")
    while True:
        choice = input("同意 / 接受？[y/N]：").strip().lower()
        if choice in {"y", "yes"}:
            return HumanReply(request.id, approved=True)
        if choice in {"", "n", "no"}:
            text = input("拒绝原因或修改意见（可留空）：").strip()
            return HumanReply(request.id, approved=False, text=text or None)
        print("请输入 y 或 n。")


def main() -> None:
    """读取文件配置，运行任务；交互模式下可用 /resume 继续持久化任务。"""
    parser = argparse.ArgumentParser(
        description="Run a dlong agent (settings: ./dlong.toml or DLONG_CONFIG)",
    )
    parser.add_argument("prompt", nargs="?", help="user request; omit for interactive mode")
    args = parser.parse_args()
    try:
        config = load_config()
        provider = ProviderFactory().create(config.provider, **config.provider_options)
    except AgentError as exc:
        parser.exit(1, f"错误：{exc}\n")

    def observe(event):
        """把执行阶段和预算变化写到标准错误。"""
        print(
            f"[{event.kind}] turn={event.turn} calls={event.tool_calls} ok={event.ok}"
            + (f" route={event.route}" if event.route is not None else ""),
            file=sys.stderr,
        )

    streamed = []

    def on_delta(text):
        """实时显示回答片段，完整消息由 Context 统一归档。"""
        streamed.append(text)
        print(text, end="", flush=True)

    agent = Agent(provider, builtin_tools(shell_enabled=config.agent.shell_enabled),
                  config.agent, observer=observe if config.verbose else None,
                  router=StructuredRouter(provider), on_delta=on_delta)

    def finish(result):
        """驱动所有人工接入点；输入结束时保留等待状态，不默认批准。"""
        while result.status == "waiting_input":
            if streamed:
                print()
                streamed.clear()
            print(f"任务等待输入：{result.run_id}", file=sys.stderr)
            if not sys.stdin.isatty():
                for request in result.requests:
                    print(json.dumps({"id": request.id, "kind": request.kind,
                                      "prompt": request.prompt, "details": request.details},
                                     ensure_ascii=False, indent=2))
                print(f"请在交互模式输入 /resume {result.run_id} 继续。", file=sys.stderr)
                return
            try:
                replies = [collect_reply(request) for request in result.requests]
            except (EOFError, KeyboardInterrupt):
                print(f"\n已保留待决任务，可用 /resume {result.run_id} 继续。")
                return
            result = agent.resume(result.run_id, replies)
        output = result.output or ""
        if not streamed:
            print(output)
        elif "".join(streamed) == output:
            print()
        else:
            print("\n[最终结果]\n" + output)

    def run_and_print(prompt):
        """启动新任务或恢复旧任务，并报告错误和诊断日志位置。"""
        streamed.clear()
        try:
            if prompt.startswith("/resume "):
                run_id = prompt.removeprefix("/resume ").strip()
                # 空回复先读取待决任务，不消费请求；随后由 finish 收集人工决定。
                finish(agent.resume(run_id, []))
            else:
                finish(agent.start(prompt))
        except BaseException:
            if streamed:
                print()
            raise
        finally:
            if agent.config.log_dir is not None and agent.state is not None:
                print(f"诊断日志：{agent.config.log_dir / (agent.state.task_id + '.jsonl')}",
                      file=sys.stderr)

    if args.prompt:
        try:
            run_and_print(args.prompt)
        except (AgentError, ValueError) as exc:
            parser.exit(1, f"错误：{exc}\n")
        return
    print("dlong-agent interactive mode (Ctrl-D to exit; /resume <run_id> to continue)")
    while True:
        try:
            prompt = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.strip():
            try:
                run_and_print(prompt)
            except (AgentError, ValueError) as exc:
                print(f"错误：{exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
