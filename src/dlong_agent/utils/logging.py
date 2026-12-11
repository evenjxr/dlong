"""开发者调试日志：标准 logging，级别由 [logging].level 控制。"""
from __future__ import annotations

import dataclasses
import json
import logging
from typing import Any
import os
import sys

_VALID_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}

# 按级别着色的 ANSI 前缀；不支持颜色的终端自动退化为无色。
_LEVEL_COLORS = {
    "DEBUG": "\x1b[90m",     # 亮灰
    "INFO": "\x1b[32m",      # 绿
    "WARNING": "\x1b[33m",   # 黄
    "ERROR": "\x1b[31m",     # 红
    "CRITICAL": "\x1b[1;31m",  # 加粗红
}
_RESET = "\x1b[0m"


def _supports_color(stream) -> bool:
    """FORCE_COLOR 强制开启，NO_COLOR 显式关闭，否则仅在实际终端着色。"""
    if os.getenv("FORCE_COLOR"):
        return True
    if os.getenv("NO_COLOR"):
        return False
    return hasattr(stream, "isatty") and stream.isatty()


class LevelColorFormatter(logging.Formatter):
    """按级别给整行日志着色的 Formatter。"""
    def __init__(self, fmt: str, datefmt: str, *, use_color: bool) -> None:
        super().__init__(fmt, datefmt)
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        if not self.use_color:
            return text
        color = _LEVEL_COLORS.get(record.levelname, "")
        return f"{color}{text}{_RESET}" if color else text


def setup_logging(level: str = "WARNING") -> None:
    """配置 dlong_agent 命名空间的日志级别与 stderr 输出；幂等。"""
    logger = logging.getLogger("dlong_agent")
    logger.setLevel(getattr(logging, level.upper(), logging.WARNING))
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(LevelColorFormatter(
            "%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S",
            use_color=_supports_color(handler.stream),
        ))
        logger.addHandler(handler)
    logger.propagate = False


def get_logger(name: str = "") -> logging.Logger:
    """各模块取同名子 logger：get_logger("store")。"""
    return logging.getLogger(f"dlong_agent.{name}".rstrip("."))


def is_valid_level(level: str) -> bool:
    """配置校验用。"""
    return isinstance(level, str) and level.upper() in _VALID_LEVELS


def format_for_log(value: Any) -> str:
    """按类型选择可读日志格式：dataclass/容器 → 缩进 JSON，其他 → str。"""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        payload = dataclasses.asdict(value)
    elif isinstance(value, (dict, list, tuple)):
        payload = value
    else:
        return str(value)
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str)


__all__ = ["setup_logging", "get_logger", "is_valid_level", "format_for_log"]
