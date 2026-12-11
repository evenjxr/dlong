"""读取 dlong.toml，按 _FIELDS 合并配置节；不做格式校验。

配置以该文件为准；启动参数只允许覆盖 workspace 和 model。
provider 节原样合并为字典，由 ProviderFactory 拆给构造器（空值回退默认）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import tomllib
from typing import Any

from .agent.session import SessionConfig
from .agent.session_agent import AgentConfig
from .utils.errors import ConfigurationError


# 自身配置的字段清单（节 → 键 → 类型）；dlong.toml 中同名值参与合并。
_FIELDS = {
    "provider": {"company": str, "model": str, "api_key": str, "base_url": str,
                 "api": str, "max_output_tokens": int, "no_temperature": bool,
                 "context_window": int},
    "agent": {"max_turns": int, "max_tool_calls": int,
              "max_plan_repairs": int, "model_retries": int,
              "allowed_tools": list, "approval_required_tools": list,
              "review_before_completion": bool},
    "session": {"workspace": str,
                "compact_tool_output_chars": int,
                "session_db": str},
    "logging": {"enabled": bool, "content": bool, "directory": str,
                "verbose": bool, "level": str},
}


@dataclass(frozen=True)
class AppConfig:
    """合并后的启动配置；provider 为 [provider] 节的字典。"""

    provider: dict[str, Any] = field(default_factory=dict)
    agent: AgentConfig = field(default_factory=AgentConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    verbose: bool = False
    log_level: str = "WARNING"


def load_config(path=None, *, workspace=None, model=None) -> AppConfig:
    """默认读取启动目录 dlong.toml（DLONG_CONFIG 可指向其他文件）。"""
    source = Path(path if path is not None else os.environ.get("DLONG_CONFIG", "dlong.toml"))
    source = source.expanduser().resolve()
    try:
        with source.open("rb") as stream:
            data = tomllib.load(stream)
    except FileNotFoundError as exc:
        raise ConfigurationError("找不到配置文件；请创建 dlong.toml 或设置 DLONG_CONFIG") from exc
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigurationError("配置文件格式无效（需要合法 TOML）") from exc

    def merge(section: str) -> dict[str, Any]:
        """只取 _FIELDS 声明的键；None/空字符串视为省略（交由默认值或环境变量）。"""
        values = data.get(section)
        if not isinstance(values, dict):
            return {}
        return {
            key: value
            for key, value in values.items()
            if key in _FIELDS[section]
            and value is not None
            and not (isinstance(value, str) and not value.strip())
        }

    def as_path(value: str, default: Path) -> Path:
        target = Path(str(value)).expanduser() if value else default
        return (source.parent / target).resolve() if not target.is_absolute() else target.resolve()

    session_values = merge("session")
    workspace = workspace if workspace is not None else session_values.get("workspace", "")
    workspace_path = as_path(str(workspace), Path.cwd())
    session_db = as_path(str(session_values.get("session_db", "")), workspace_path / ".dlong" / "sessions.sqlite3")
    log_enabled = bool(merge("logging").get("enabled", True))
    log_dir = as_path(str(merge("logging").get("directory", "")), workspace_path / ".dlong" / "logs") if log_enabled else None

    agent_values = merge("agent")
    allowed_tools = agent_values.get("allowed_tools")
    approval_required_tools = agent_values.get("approval_required_tools")
    agent = AgentConfig(
        max_turns=int(agent_values.get("max_turns", 15)),
        max_tool_calls=int(agent_values.get("max_tool_calls", 100)),
        max_plan_repairs=int(agent_values.get("max_plan_repairs", 1)),
        model_retries=int(agent_values.get("model_retries", 2)),
        allowed_tools=set(allowed_tools) if allowed_tools else None,
        approval_required_tools=set(approval_required_tools) if approval_required_tools else None,
        review_before_completion=bool(agent_values.get("review_before_completion", False)),
    )
    session = SessionConfig(
        workspace=workspace_path,
        session_db=session_db,
        log_dir=log_dir,
        log_content=bool(merge("logging").get("content", False)),
    )
    return AppConfig(
        provider=merge("provider"),
        agent=agent,
        session=session,
        verbose=bool(merge("logging").get("verbose", False)),
        log_level=str(merge("logging").get("level", "WARNING")),
    )


__all__ = ["AppConfig", "load_config"]
