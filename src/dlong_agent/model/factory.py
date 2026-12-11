"""按注册名称构造模型提供方。"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..utils.errors import ConfigurationError
from .base import LLMProvider
from .openai import OpenAICompatibleProvider
from .anthropic import AnthropicProvider


class ProviderFactory:
    """维护可扩展的提供方注册表，使应用无需修改智能体即可添加提供方。"""

    def __init__(self, provider: dict[str, Any]) -> None:
        """保存配置节并注册内置 OpenAI 和 Anthropic 提供方构造器。"""
        if not isinstance(provider, dict) or not provider.get("company"):
            raise ConfigurationError("provider config requires a 'company' key")
        self.provider = provider
        self.name = provider["company"]
        self._builders: dict[str, Callable[..., LLMProvider]] = {
            "openai": OpenAICompatibleProvider,
            "anthropic": AnthropicProvider,
        }

    def register(self, builder: Callable[..., LLMProvider], *, replace: bool = False) -> None:
        """注册提供方构造器，默认拒绝覆盖已有名称。"""
        if self.name in self._builders and not replace:
            raise ValueError(f"provider already registered: {self.name}")
        self._builders[self.name] = builder

    def create(self) -> LLMProvider:
        """把 [provider] 配置节拆成关键字参数传给构造器；空值回退默认。"""
        company = self.provider.get("company")
        if not company:
            raise ConfigurationError("provider config requires a 'company' key")
        kwargs = {
            "company": company,
            "model": self.provider.get("model") or (
                "claude-sonnet-4-5" if company == "anthropic" else "gpt-5.5"
            ),
            "base_url": self.provider.get("base_url") or (
                "https://api.anthropic.com" if company == "anthropic" else "https://api.openai.com/v1"
            ),
            "no_temperature": bool(self.provider.get("no_temperature", False)),
        }
        if company == "openai":
            kwargs["api"] = self.provider.get("api") or "responses"
        else:
            kwargs["max_tokens"] = self.provider.get("max_output_tokens") or 4096
        return self._builders[company](**kwargs)
