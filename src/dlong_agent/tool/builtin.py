"""定义工具注册、参数校验及本地文件和命令操作。"""
from __future__ import annotations

import os
import math
import re
import subprocess
import selectors
import signal
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from referencing import Registry

from ..utils.errors import ToolExecutionError, ToolOperationError


# 工具能力标签：权限与组合校验的数据依据，不是沙箱保证。
CAP_FS_READ = "fs.read"
CAP_FS_WRITE = "fs.write"
CAP_SHELL = "shell"
CAP_NETWORK = "network"


@dataclass
class ToolContext:
    """保存工具工作目录及调用元数据。"""
    workspace: Path
    metadata: dict[str, Any] = field(default_factory=dict)

    def safe_path(self, user_path: str, *, must_exist: bool = False) -> Path:
        """解析路径并拒绝越出工作目录，按需检查目标存在。"""
        candidate = (self.workspace / user_path).resolve()
        root = self.workspace.resolve()
        if candidate != root and root not in candidate.parents:
            raise ToolExecutionError(f"path escapes workspace: {user_path}")
        if must_exist and not candidate.exists():
            raise ToolExecutionError(f"path does not exist: {user_path}")
        return candidate


def _check_schema(schema: dict[str, Any]) -> None:
    """校验工具模式并仅允许文档内片段引用，不获取外部模式资源。"""
    Draft202012Validator.check_schema(schema)
    # Only document-local references are supported. Never fetch schema resources.
    def visit(node):
        """递归检查模式节点，拒绝非本地片段引用。"""
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("$ref", "$dynamicRef") and not value.startswith("#"):
                    raise ValueError("tool schemas support only local fragment references")
                visit(value)
        elif isinstance(node, list):
            for item in node:
                visit(item)
    visit(schema)


@dataclass
class Tool:
    """保存工具定义、执行处理器、能力与并行安全声明。"""
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[ToolContext, dict[str, Any]], Any]
    parallel_safe: bool = False
    capabilities: frozenset[str] = frozenset()

    @property
    def side_effect(self) -> bool:
        """除只读能力外还声明了其他能力的工具视为有副作用。"""
        return bool(self.capabilities - {CAP_FS_READ})

    def definition(self) -> dict[str, Any]:
        """生成供模型使用的函数工具定义。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def invoke(self, context: ToolContext, arguments: dict[str, Any]) -> Any:
        """校验对象参数及本地引用模式后调用工具处理器。"""
        if not isinstance(arguments, dict):
            raise ToolExecutionError("tool arguments must be a JSON object")
        _check_schema(self.parameters)
        try:
            Draft202012Validator(self.parameters, registry=Registry()).validate(arguments)
        except ValidationError as exc:
            raise ToolExecutionError(f"invalid tool arguments: {exc.message}") from exc
        return self.handler(context, arguments)


class ToolRegistry:
    """按名称管理、查询和调用已注册工具。"""
    def __init__(self) -> None:
        """创建空工具注册表。"""
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool, *, replace: bool = False) -> None:
        """校验模式后注册工具，默认拒绝覆盖同名工具。"""
        if tool.name in self._tools and not replace:
            raise ValueError(f"tool already registered: {tool.name}")
        _check_schema(tool.parameters)
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        """移除指定工具，名称不存在时不作处理。"""
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool:
        """获取已注册工具，未知名称抛出工具执行异常。"""
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolExecutionError(f"unknown tool: {name}") from exc

    def definitions(self) -> list[dict[str, Any]]:
        """按注册顺序返回全部模型工具定义。"""
        return [tool.definition() for tool in self._tools.values()]

    def invoke(self, name: str, context: ToolContext, arguments: dict[str, Any]) -> Any:
        """查找工具并在指定上下文中校验参数后执行。"""
        return self.get(name).invoke(context, arguments)


def builtin_tools() -> ToolRegistry:
    """注册完整的内置文件和本地命令工具。"""
    registry = ToolRegistry()
    registry.register(Tool(
        name="list_directory",
        description="List immediate entries of a workspace directory without following symlinks; bounded and non-recursive.",
        parameters={"type": "object", "additionalProperties": False, "properties": {"path": {"type": "string"}, "max_entries": {"type": "integer", "minimum": 1, "maximum": 1000}}},
        handler=_list_directory,
        parallel_safe=True,
        capabilities=frozenset({CAP_FS_READ}),
    ))
    registry.register(Tool(
        name="read_file",
        description="Read a UTF-8 text file inside the workspace.",
        parameters={"type": "object", "additionalProperties": False, "properties": {"path": {"type": "string"}, "max_chars": {"type": "integer", "minimum": 1, "maximum": 200000}}, "required": ["path"]},
        handler=_read_file,
        parallel_safe=True,
        capabilities=frozenset({CAP_FS_READ}),
    ))
    registry.register(Tool(
        name="write_file",
        description="Write UTF-8 text to a file inside the workspace. Creates parent directories.",
        parameters={"type": "object", "additionalProperties": False, "properties": {"path": {"type": "string"}, "content": {"type": "string", "maxLength": 200000}, "overwrite": {"type": "boolean"}}, "required": ["path", "content"]},
        handler=_write_file,
        capabilities=frozenset({CAP_FS_WRITE}),
    ))
    registry.register(Tool(
        name="search_files",
        description="Search text with a regular expression in workspace files.",
        parameters={"type": "object", "additionalProperties": False, "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}, "max_results": {"type": "integer", "minimum": 1, "maximum": 200}}, "required": ["pattern"]},
        handler=_search_files,
        parallel_safe=True,
        capabilities=frozenset({CAP_FS_READ}),
    ))
    registry.register(Tool(
        name="shell",
        description="Run a local shell command in the workspace (use only when necessary).",
        parameters={"type": "object", "additionalProperties": False, "properties": {"command": {"type": "string"}, "timeout": {"type": "number", "minimum": 0.1, "maximum": 30}}, "required": ["command"]},
        handler=_shell,
        capabilities=frozenset({CAP_SHELL}),
    ))
    return registry


def _list_directory(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """限量列出目录直接子项并按名称排序，不遍历子目录或披露符号链接目标。"""
    path = ctx.safe_path(str(args.get("path", ".")), must_exist=True)
    if not path.is_dir():
        raise ToolExecutionError("not a directory")
    limit = args.get("max_entries", 200)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
        raise ToolExecutionError("max_entries must be an integer from 1 to 1000")
    entries = []
    truncated = False
    # Stop enumeration at the bound; never traverse children or disclose link targets.
    with os.scandir(path) as children:
        for entry in children:
            if len(entries) >= limit:
                truncated = True
                break
            kind = ("symlink" if entry.is_symlink() else
                    "directory" if entry.is_dir(follow_symlinks=False) else
                    "file" if entry.is_file(follow_symlinks=False) else "other")
            entries.append({"name": entry.name, "type": kind})
    return {"path": str(path.relative_to(ctx.workspace)),
            "entries": sorted(entries, key=lambda item: item["name"]), "truncated": truncated}


def _read_file(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """限量读取工作目录内的 UTF-8 文件，以替换字符处理解码错误。"""
    path = ctx.safe_path(str(args["path"]), must_exist=True)
    if not path.is_file():
        raise ToolExecutionError(f"not a file: {args['path']}")
    limit = min(int(args.get("max_chars", 100_000)), 200_000)
    with path.open(encoding="utf-8", errors="replace") as stream:
        text = stream.read(limit + 1)
    return {"path": str(path.relative_to(ctx.workspace)), "content": text[:limit], "truncated": len(text) > limit}


def _write_file(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """通过临时文件原子发布文本并按选项防止覆盖，但不构成抵御并发目录替换的文件系统沙箱。"""
    path = ctx.safe_path(args["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic publication prevents partial writes and no-clobber races. This is not
    # a filesystem sandbox against an adversary concurrently swapping directories.
    fd, temporary = tempfile.mkstemp(prefix=".dlong-write-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(args["content"])
        size = os.stat(temporary).st_size
        if args.get("overwrite", False):
            os.replace(temporary, path)
        else:
            try:
                os.link(temporary, path)
            except FileExistsError as exc:
                raise ToolExecutionError("file exists; set overwrite=true to replace it") from exc
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return {"path": str(path.relative_to(ctx.workspace.resolve())), "bytes": size}


def _search_files(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """在遍历和读取额度内搜索正则匹配，跳过排除目录并限制返回结果。"""
    pattern = re.compile(args["pattern"])
    root = ctx.safe_path(args.get("path", "."), must_exist=True)
    workspace = ctx.workspace.resolve()
    max_results = args.get("max_results", 50)
    # Bound both traversal and I/O, including enormous files and directories.
    limits = {"max_entries": 10000, "max_files": 1000,
              "max_file_bytes": 200000, "max_total_bytes": 2000000, "max_depth": 64}
    matches: list[dict[str, Any]] = []
    scanned = total = entries = 0
    truncated = False
    excluded = {".git", ".venv", ".dlong"}

    def files(path, depth=0):
        """在深度和条目额度内递归生成文件路径，跳过子项中的符号链接及排除名称。"""
        nonlocal entries, truncated
        if depth > limits["max_depth"]:
            truncated = True
            return
        if path.is_file():
            yield path
            return
        with os.scandir(path) as children:
            for child in children:
                entries += 1
                if entries > limits["max_entries"]:
                    truncated = True
                    return
                if child.name in excluded or child.is_symlink():
                    continue
                if child.is_dir(follow_symlinks=False):
                    yield from files(Path(child.path), depth + 1)
                elif child.is_file(follow_symlinks=False):
                    yield Path(child.path)
                if entries > limits["max_entries"]:
                    return

    for path in files(root):
        if scanned >= limits["max_files"] or total >= limits["max_total_bytes"]:
            truncated = True
            break
        try:
            resolved = path.resolve()
            if not resolved.is_relative_to(workspace) or excluded.intersection(resolved.relative_to(workspace).parts):
                continue
            scanned += 1
            cap = min(limits["max_file_bytes"], limits["max_total_bytes"] - total)
            with resolved.open("rb") as stream:
                data = stream.read(cap + 1)
            total += min(len(data), cap)
            truncated |= len(data) > cap
            for line_no, line in enumerate(data[:cap].decode("utf-8", errors="replace").splitlines(), 1):
                if pattern.search(line):
                    matches.append({"path": str(path.relative_to(workspace)), "line": line_no, "text": line[:500]})
                    if len(matches) >= max_results:
                        truncated = True
                        break
            if len(matches) >= max_results:
                break
        except (OSError, UnicodeError):
            continue
    return {"matches": matches, "truncated": truncated, "scanned_files": scanned,
            "scanned_bytes": total, "limits": limits}


def _shell(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """以工作目录为当前目录执行本地命令，限制输出并清理超时进程组，但不提供命令沙箱。"""
    command = args["command"]
    timeout = float(args.get("timeout", 15))
    if not math.isfinite(timeout):
        raise ToolExecutionError("timeout must be finite")
    if not command.strip():
        raise ToolExecutionError("command cannot be empty")
    env = {"PATH": os.environ.get("PATH", ""), "LANG": "C.UTF-8"}
    process = subprocess.Popen(command, shell=True, cwd=ctx.workspace, env=env,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, start_new_session=True)
    buffers = {"stdout": bytearray(), "stderr": bytearray()}
    truncated = False
    timed_out = False
    deadline = time.monotonic() + timeout
    with selectors.DefaultSelector() as selector:
        for name, pipe in (("stdout", process.stdout), ("stderr", process.stderr)):
            os.set_blocking(pipe.fileno(), False)
            selector.register(pipe, selectors.EVENT_READ, name)
        try:
            while selector.get_map() or process.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                for key, _ in selector.select(min(remaining, 0.05)):
                    chunk = os.read(key.fd, 8192)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    buffer = buffers[key.data]
                    room = 20000 - len(buffer)
                    buffer.extend(chunk[:room])
                    truncated |= len(chunk) > room
        finally:
            if timed_out or process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()
            process.stdout.close()
            process.stderr.close()
    result = {"returncode": process.returncode,
              **{key: bytes(value).decode("utf-8", errors="replace") for key, value in buffers.items()},
              "truncated": truncated, "timed_out": timed_out}
    if timed_out:
        raise ToolOperationError(f"command timed out after {timeout}s", result)
    if process.returncode:
        raise ToolOperationError(f"command exited with status {process.returncode}", result)
    return result
