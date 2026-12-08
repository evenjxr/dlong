"""按注册名称构造模型提供方。"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..errors import ConfigurationError
from .base import LLMProvider
from .openai import OpenAICompatibleProvider
from .anthropic import AnthropicProvider


class ProviderFactory:
    """维护可扩展的提供方注册表，使应用无需修改智能体即可添加提供方。"""

    def __init__(self) -> None:
        """注册内置 OpenAI 和 Anthropic 提供方构造器。"""
        self._builders: dict[str, Callable[..., LLMProvider]] = {
            "openai": OpenAICompatibleProvider,
            "anthropic": AnthropicProvider,
        }

    def register(self, name: str, builder: Callable[..., LLMProvider], *, replace: bool = False) -> None:
        """注册提供方构造器，默认拒绝覆盖已有名称。"""
        if name in self._builders and not replace:
            raise ValueError(f"provider already registered: {name}")
        self._builders[name] = builder

    def create(self, name: str, **kwargs: Any) -> LLMProvider:
        """调用指定构造器，并将键缺失错误包装为配置错误。"""
        try:
            return self._builders[name](**kwargs)
        except KeyError as exc:
            raise ConfigurationError(f"unknown provider: {name}") from exc
