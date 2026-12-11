"""命令行入口：读配置、组装 SessionAgent 与终端会话。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agent import AgentConfig, Session, SessionAgent
from .config import load_config
from .utils.errors import AgentError
from .model import ProviderFactory
from .terminal import Terminal
from .utils.presentation import format_error
from .utils.logging import format_for_log, get_logger, setup_logging

logger = get_logger("cli")


def main() -> None:
    """组装模型、会话与终端，运行单次任务或交互会话。"""
    parser = argparse.ArgumentParser(
        description="Run a dlong agent (settings: ./dlong.toml or DLONG_CONFIG)",
    )
    parser.add_argument("prompt", nargs="?", help="user request; omit for interactive mode")
    parser.add_argument("--session_id", metavar="session_id", help="load an existing session")
    parser.add_argument("--workspace", help="override workspace from config")
    parser.add_argument("--model", help="override model from config")
    args = parser.parse_args()
    try:
        config = load_config(workspace=args.workspace, model=args.model)
        setup_logging(config.log_level)
        session = (
            Session.load(config.session, args.session_id)
            if args.session_id
            else Session(config.session)
        )

        def build_agent():
            """热重载入口：重新读取配置并重建内核，保留会话与记录。"""
            new_config = load_config(workspace=args.workspace, model=args.model)
            provider = ProviderFactory(new_config.provider).create()
            return SessionAgent(provider, session, new_config.agent)

        session_agent = build_agent()
        terminal = Terminal(session_agent, verbose=config.verbose, reload=build_agent)
        if args.prompt:
            terminal.run(args.prompt)
        else:
            terminal.interact()
    except (AgentError, ValueError) as exc:
        parser.exit(1, format_error(exc) + "\n")


if __name__ == "__main__":
    main()
