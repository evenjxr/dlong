from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..errors import ConfigurationError
from .base import LLMProvider
from .openai import OpenAICompatibleProvider


class ProviderFactory:
    """Small registry so applications can add providers without changing Agent."""

    def __init__(self) -> None:
        self._builders: dict[str, Callable[..., LLMProvider]] = {
            "openai": OpenAICompatibleProvider,
            "openai-compatible": OpenAICompatibleProvider,
        }

    def register(self, name: str, builder: Callable[..., LLMProvider], *, replace: bool = False) -> None:
        if name in self._builders and not replace:
            raise ValueError(f"provider already registered: {name}")
        self._builders[name] = builder

    def create(self, name: str, **kwargs: Any) -> LLMProvider:
        try:
            return self._builders[name](**kwargs)
        except KeyError as exc:
            raise ConfigurationError(f"unknown provider: {name}") from exc
