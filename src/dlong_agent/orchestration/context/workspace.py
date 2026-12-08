"""工作区校验及可注入的轻量说明；不维护复杂宿主事实。"""
from __future__ import annotations

import json
from pathlib import Path

from ...errors import ConfigurationError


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
    """返回不包含文件内容的简短工作区说明。"""
    root = validate_workspace(path)
    return json.dumps({"path": str(root), "exists": True, "is_directory": True}, ensure_ascii=False)


__all__ = ["validate_workspace", "workspace_description"]
