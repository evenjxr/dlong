from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .orchestration import Agent, AgentConfig
from .model import OpenAICompatibleProvider
from .tool import builtin_tools
from .errors import AgentError


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a dlong tool-calling agent")
    parser.add_argument("prompt", nargs="?", help="user request; omit for interactive mode")
    parser.add_argument("--model", default=os.getenv("DLONG_MODEL", "gpt-4o-mini"))
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", os.getenv("DLONG_BASE_URL", "https://api.openai.com/v1")))
    parser.add_argument("--api", choices=["responses", "chat-completions"], default=os.getenv("DLONG_API", "responses"))
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--no-shell", action="store_true")
    args = parser.parse_args()
    print(args)
    try:
        provider = OpenAICompatibleProvider(model=args.model, base_url=args.base_url, api=args.api)
    except AgentError as exc:
        parser.exit(1, f"错误：{exc}\n")
    agent = Agent(provider, builtin_tools(shell_enabled=not args.no_shell), AgentConfig(workspace=args.workspace))
    if args.prompt:
        try:
            print(agent.run(args.prompt))
        except AgentError as exc:
            parser.exit(1, f"错误：{exc}\n")
        return
    print("dlong-agent interactive mode (Ctrl-D to exit)")
    while True:
        try:
            prompt = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.strip():
            try:
                print(agent.run(prompt))
            except AgentError as exc:
                print(f"错误：{exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
