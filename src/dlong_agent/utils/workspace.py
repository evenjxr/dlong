"""工作区校验与描述：纯函数，不维护宿主状态。"""
from __future__ import annotations

import json
from pathlib import Path

from .errors import ConfigurationError


def validate_workspace(path: Path) -> Path:
    """解析并校验工作区为长度受限的现有目录。"""
    try:
        root = Path(path).expanduser().resolve()
        if not root.is_dir():
            raise ConfigurationError("workspace must be an existing directory")
        if len(str(root)) > 4096:
            raise ConfigurationError("workspace path exceeds 4096 characters")
        return root
    except (OSError, RuntimeError, ValueError) as exc:
        raise ConfigurationError("cannot resolve workspace directory") from exc


def workspace_description(path: Path) -> str:
    """生成工作区资料块内容；事实由 Session 启动时校验一次。"""
    return json.dumps({"path": str(path), "exists": True, "is_directory": True}, ensure_ascii=False)


__all__ = ["validate_workspace", "workspace_description"]
