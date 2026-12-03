from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..errors import ToolExecutionError


@dataclass
class ToolContext:
    workspace: Path
    metadata: dict[str, Any] = field(default_factory=dict)

    def safe_path(self, user_path: str, *, must_exist: bool = False) -> Path:
        candidate = (self.workspace / user_path).resolve()
        root = self.workspace.resolve()
        if candidate != root and root not in candidate.parents:
            raise ToolExecutionError(f"path escapes workspace: {user_path}")
        if must_exist and not candidate.exists():
            raise ToolExecutionError(f"path does not exist: {user_path}")
        return candidate


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[ToolContext, dict[str, Any]], Any]

    def definition(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def invoke(self, context: ToolContext, arguments: dict[str, Any]) -> Any:
        if not isinstance(arguments, dict):
            raise ToolExecutionError("tool arguments must be a JSON object")
        return self.handler(context, arguments)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool, *, replace: bool = False) -> None:
        if tool.name in self._tools and not replace:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolExecutionError(f"unknown tool: {name}") from exc

    def definitions(self) -> list[dict[str, Any]]:
        return [tool.definition() for tool in self._tools.values()]

    def invoke(self, name: str, context: ToolContext, arguments: dict[str, Any]) -> Any:
        return self.get(name).invoke(context, arguments)


def builtin_tools(*, shell_enabled: bool = True) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Tool(
        name="read_file",
        description="Read a UTF-8 text file inside the workspace.",
        parameters={"type": "object", "properties": {"path": {"type": "string"}, "max_chars": {"type": "integer", "minimum": 1, "maximum": 200000}}, "required": ["path"]},
        handler=_read_file,
    ))
    registry.register(Tool(
        name="write_file",
        description="Write UTF-8 text to a file inside the workspace. Creates parent directories.",
        parameters={"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "overwrite": {"type": "boolean"}}, "required": ["path", "content"]},
        handler=_write_file,
    ))
    registry.register(Tool(
        name="search_files",
        description="Search text with a regular expression in workspace files.",
        parameters={"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}, "max_results": {"type": "integer", "minimum": 1, "maximum": 200}}, "required": ["pattern"]},
        handler=_search_files,
    ))
    if shell_enabled:
        registry.register(Tool(
            name="shell",
            description="Run a local shell command in the workspace (use only when necessary).",
            parameters={"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number", "minimum": 0.1, "maximum": 30}}, "required": ["command"]},
            handler=_shell,
        ))
    return registry


def _read_file(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    path = ctx.safe_path(str(args["path"]), must_exist=True)
    if not path.is_file():
        raise ToolExecutionError(f"not a file: {args['path']}")
    limit = min(int(args.get("max_chars", 100_000)), 200_000)
    text = path.read_text(encoding="utf-8", errors="replace")
    return {"path": str(path.relative_to(ctx.workspace)), "content": text[:limit], "truncated": len(text) > limit}


def _write_file(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    path = ctx.safe_path(str(args["path"]))
    if path.exists() and not bool(args.get("overwrite", False)):
        raise ToolExecutionError("file exists; set overwrite=true to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(args["content"]), encoding="utf-8")
    return {"path": str(path.relative_to(ctx.workspace)), "bytes": path.stat().st_size}


def _search_files(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    pattern = re.compile(str(args["pattern"]))
    root = ctx.safe_path(str(args.get("path", ".")), must_exist=True)
    max_results = min(int(args.get("max_results", 50)), 200)
    matches: list[dict[str, Any]] = []
    files = [root] if root.is_file() else (p for p in root.rglob("*") if p.is_file())
    for path in files:
        try:
            for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if pattern.search(line):
                    matches.append({"path": str(path.relative_to(ctx.workspace)), "line": line_no, "text": line[:500]})
                    if len(matches) >= max_results:
                        return {"matches": matches, "truncated": True}
        except (OSError, UnicodeError):
            continue
    return {"matches": matches, "truncated": False}


def _shell(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    command = str(args["command"])
    timeout = min(float(args.get("timeout", 15)), 30)
    if not command.strip():
        raise ToolExecutionError("command cannot be empty")
    env = {"PATH": os.environ.get("PATH", ""), "LANG": "C.UTF-8"}
    try:
        completed = subprocess.run(command, shell=True, cwd=ctx.workspace, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ToolExecutionError(f"command timed out after {timeout}s") from exc
    return {"returncode": completed.returncode, "stdout": completed.stdout[-20_000:], "stderr": completed.stderr[-20_000:]}
