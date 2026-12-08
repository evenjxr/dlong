"""严格读取文件式启动配置，凭据仍从环境变量获取。"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tomllib
from typing import Any, Mapping

from .errors import ConfigurationError
from .orchestration import AgentConfig
from .orchestration.context.workspace import validate_workspace


@dataclass(frozen=True)
class AppConfig:
    """保存模型提供方、智能体和详细日志的启动配置。"""
    provider: str
    provider_options: dict[str, Any]
    agent: AgentConfig
    verbose: bool = False


_FIELDS = {
    "model": {"provider": str, "model": str, "base_url": str, "api": str,
              "max_output_tokens": int, "no_temperature": bool},
    "agent": {"workspace": str, "shell_enabled": bool, "max_turns": int,
              "max_tool_calls": int, "max_plan_repairs": int,
              "max_context_messages": int, "compact_tool_output_chars": int,
              "input_token_budget": int, "approval_required_tools": list,
              "review_before_completion": bool, "session_db": str},
    "logging": {"enabled": bool, "content": bool, "directory": str,
                "verbose": bool},
}


def load_config(path: Path | None = None, *, environ: Mapping[str, str] | None = None) -> AppConfig:
    """校验 TOML 配置并结合环境变量构造启动配置。"""
    env = os.environ if environ is None else environ
    try:
        source = Path(path if path is not None else env.get("DLONG_CONFIG", "dlong.toml")).expanduser().resolve()
        with source.open("rb") as stream:
            data = tomllib.load(stream)
    except FileNotFoundError as exc:
        raise ConfigurationError("找不到配置文件；请在启动目录创建 dlong.toml（参照仓库模板），或设置 DLONG_CONFIG 指向配置文件") from exc
    except (OSError, RuntimeError, ValueError) as exc:
        # Do not echo TOML text: it may contain accidentally pasted credentials.
        raise ConfigurationError("无法读取配置文件或 TOML 格式无效；请检查 dlong.toml / DLONG_CONFIG") from exc
    for section, values in data.items():
        if section not in _FIELDS:
            raise ConfigurationError(f"未知配置节：{section}")
        if not isinstance(values, dict):
            raise ConfigurationError(f"{section} 必须是 TOML 表")
        for key, value in values.items():
            expected = _FIELDS[section].get(key)
            if expected is None:
                raise ConfigurationError(f"未知配置项：{section}.{key}")
            if type(value) is not expected or (expected is str and not value.strip()):
                raise ConfigurationError(f"{section}.{key} 类型无效或字符串为空（需要 {expected.__name__}）")
    model, agent, logs = (data.get(section, {}) for section in ("model", "agent", "logging"))
    if "approval_required_tools" in agent and any(
        not isinstance(name, str) or not name.strip() for name in agent["approval_required_tools"]
    ):
        raise ConfigurationError("agent.approval_required_tools 必须是非空工具名称组成的数组")
    for key, minimum in {"max_turns": 1, "max_tool_calls": 0, "max_plan_repairs": 0,
                         "max_context_messages": 2, "compact_tool_output_chars": 100,
                         "input_token_budget": 256}.items():
        if key in agent and agent[key] < minimum:
            raise ConfigurationError(f"agent.{key} 必须至少为 {minimum}")
    provider = model.get("provider", "openai")
    if provider not in ("openai", "anthropic"):
        raise ConfigurationError("model.provider 必须是 openai 或 anthropic")
    if "api" in model and (provider != "openai" or model["api"] not in ("responses", "chat-completions")):
        raise ConfigurationError("model.api 仅适用于 openai，且必须是 responses 或 chat-completions")
    if "max_output_tokens" in model and (provider != "anthropic" or model["max_output_tokens"] < 1):
        raise ConfigurationError("model.max_output_tokens 必须为正整数且仅适用于 anthropic")
    prefix = "ANTHROPIC" if provider == "anthropic" else "OPENAI"
    options = {
        "model": model.get("model") or env.get("DLONG_MODEL") or ("claude-sonnet-4-5" if provider == "anthropic" else "gpt-5.5"),
        "base_url": model.get("base_url") or env.get(prefix + "_BASE_URL") or env.get("DLONG_BASE_URL") or ("https://api.anthropic.com" if provider == "anthropic" else "https://api.openai.com/v1"),
        "supports_temperature": not model.get("no_temperature", False),
    }
    if provider == "openai":
        options["api"] = model.get("api", "responses")
    else:
        options["max_tokens"] = model.get("max_output_tokens", 4096)

    def resolve(value: str) -> Path:
        """以配置文件目录为基准解析路径，并统一包装路径错误。"""
        try:
            target = Path(value).expanduser()
            return (source.parent / target).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ConfigurationError("无法解析配置中的路径") from exc

    workspace = validate_workspace(resolve(agent["workspace"]) if "workspace" in agent else Path.cwd())
    agent_options = {key: value for key, value in agent.items() if key not in {"workspace", "session_db"}}
    if "approval_required_tools" in agent_options:
        agent_options["approval_required_tools"] = set(agent_options["approval_required_tools"])
    config = AgentConfig(
        **agent_options, workspace=workspace,
        session_db=resolve(agent["session_db"]) if "session_db" in agent else workspace / ".dlong" / "sessions.sqlite3",
        log_dir=(resolve(logs["directory"]) if "directory" in logs else workspace / ".dlong" / "logs") if logs.get("enabled", True) else None,
        log_content=logs.get("content", False),
    )
    return AppConfig(provider, options, config, logs.get("verbose", False))
