"""适配原生 Anthropic Messages 接口，而非 OpenAI 兼容网关。"""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from copy import deepcopy
from typing import Any

from ..utils.errors import ConfigurationError, ModelRequestError
from .base import ChatMessage, LLMResponse


class AnthropicProvider:
    """转换 Anthropic 消息、工具和结构化输出请求。"""
    def __init__(
        self, *, model: str, api_key: str | None = None,
        base_url: str | None = None, max_tokens: int = 4096,
        timeout: float = 60.0, extra_headers: dict[str, str] | None = None,
        client: Any = None, no_temperature: bool = True,
        company: str = "",
    ) -> None:
        """校验模型、输出上限和基础地址，并复用或创建禁用 SDK 重试的客户端。"""
        if not model:
            raise ConfigurationError("model is required")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ConfigurationError("max_tokens must be a positive integer")
        self.model = model
        self.max_tokens = max_tokens
        self.supports_temperature = not no_temperature
        self.base_url = (base_url or os.getenv("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
        # SDK adds /v1/messages. Accept the common /v1 gateway spelling too.
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3]
        if self.base_url.endswith("/messages"):
            raise ConfigurationError("Anthropic base_url must be a base URL, not a messages endpoint")
        if client is None:
            from anthropic import Anthropic, AnthropicError
            key = api_key or os.getenv("ANTHROPIC_API_KEY")
            if not key:
                raise ConfigurationError("ANTHROPIC_API_KEY is required")
            try:
                client = Anthropic(api_key=key, base_url=self.base_url, timeout=timeout,
                                   default_headers=extra_headers, max_retries=0)
            except AnthropicError as exc:
                raise ConfigurationError("Unable to initialize Anthropic SDK; check ANTHROPIC_API_KEY") from exc
        self.client = client

    def complete(
        self, messages: list[ChatMessage], tools: list[dict[str, Any]] | None = None,
        *, stream: bool = False, temperature: float | None = None,
        tool_choice: str | None = None, on_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        """转发普通补全请求及工具、采样和流式输出选项。"""
        return self._complete(messages, tools, stream=stream, temperature=temperature,
                              tool_choice=tool_choice, on_delta=on_delta)

    def complete_structured(
        self, messages: list[ChatMessage], *, schema: dict[str, Any], name: str,
    ) -> LLMResponse:
        # The SDK translates unsupported constraints into descriptions. The API
        # still enforces the resulting schema; router/planner validate full bounds.
        """转换模式后请求结构化输出；SDK 会将不支持的约束移入描述，完整边界仍由路由器和规划器校验。"""
        from anthropic import transform_schema
        return self._complete(messages, schema=transform_schema(deepcopy(schema)))

    @staticmethod
    def _messages(messages: list[ChatMessage]) -> tuple[list[dict], list[dict]]:
        """提取系统消息、转换工具历史并合并相邻同角色消息。"""
        system, result = [], []
        for message in messages:
            if message.role in {"system", "developer"}:
                if message.content:
                    system.append({"type": "text", "text": message.content})
                continue
            if message.role == "tool":
                if not message.tool_call_id:
                    raise ConfigurationError("Anthropic tool result requires tool_call_id")
                blocks = [{"type": "tool_result", "tool_use_id": message.tool_call_id,
                           "content": message.content or ""}]
                role = "user"
            elif message.role in {"assistant", "user"}:
                role = message.role
                if message.provider_items is not None and role == "assistant":
                    blocks = deepcopy(message.provider_items)
                else:
                    blocks = [{"type": "text", "text": message.content}] if message.content else []
                    for call in message.tool_calls or []:
                        try:
                            inputs = json.loads(call["function"]["arguments"])
                            if not isinstance(inputs, dict):
                                raise ValueError("tool input must be an object")
                            blocks.append({"type": "tool_use", "id": call["id"],
                                           "name": call["function"]["name"], "input": inputs})
                        except (KeyError, ValueError, TypeError) as exc:
                            raise ConfigurationError("Invalid Anthropic tool call history") from exc
            else:
                raise ConfigurationError("Unsupported Anthropic message role")
            if not blocks:
                continue
            if result and result[-1]["role"] == role:
                result[-1]["content"].extend(blocks)
            else:
                result.append({"role": role, "content": blocks})
        if not result:
            raise ConfigurationError("Anthropic requires a nonempty conversation")
        return system, result

    def _complete(self, messages, tools=None, *, schema=None, stream=False,
                  temperature=None, tool_choice=None, on_delta=None):
        """执行原生补全、转发文本增量并校验结果，错误仅暴露状态且按输出状态标注可重试性。"""
        from anthropic import APIError
        system, translated = self._messages(messages)
        payload = {"model": self.model, "max_tokens": self.max_tokens, "messages": translated}
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = [{"name": t["function"]["name"],
                                 "description": t["function"].get("description", ""),
                                 "input_schema": t["function"]["parameters"]} for t in tools]
        if temperature is not None and self.supports_temperature:
            payload["temperature"] = temperature
        if tool_choice is not None:
            if tool_choice not in {"auto", "required", "none"}:
                raise ConfigurationError("Unsupported Anthropic tool_choice")
            if tools:
                payload["tool_choice"] = {"type": "any" if tool_choice == "required" else tool_choice}
            elif tool_choice == "required":
                raise ConfigurationError("tool_choice required needs tools")
        if schema is not None:
            payload["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
        emitted = False
        try:
            if stream:
                with self.client.messages.stream(**payload) as events:
                    for event in events:
                        if event.type == "content_block_delta" and event.delta.type == "text_delta":
                            text = event.delta.text
                            if text:
                                emitted = True
                                if on_delta is not None:
                                    try:
                                        on_delta(text)
                                    except Exception as exc:
                                        raise ConfigurationError("stream output callback failed") from exc
                    result = events.get_final_message()
            else:
                result = self.client.messages.create(**payload)
        except APIError as exc:
            status = getattr(exc, "status_code", None)
            # Never echo server bodies: they can contain credentials or user input.
            raise ModelRequestError(
                f"Anthropic Messages request failed (HTTP {status or 'connection error'})",
                retryable=not emitted and (status is None or status in {408, 409, 429} or status >= 500),
            ) from exc
        body = result.model_dump(exclude_none=True)
        stop = body.get("stop_reason")
        if stop not in {"end_turn", "tool_use", "stop_sequence"}:
            raise ConfigurationError("Anthropic response refused, incomplete, or unsupported stop reason")
        blocks = body.get("content", [])
        calls, texts = [], []
        for block in blocks:
            if block.get("type") == "text":
                texts.append(block["text"])
            elif block.get("type") == "tool_use":
                calls.append({"id": block["id"], "type": "function", "function": {
                    "name": block["name"], "arguments": json.dumps(block["input"], ensure_ascii=False)}})
            elif block.get("type") == "refusal":
                raise ConfigurationError("Anthropic response refused")
        text = "".join(texts)
        if schema is not None and (calls or stop != "end_turn"):
            raise ConfigurationError("Anthropic structured response incomplete or contained tools")
        if not text and not calls:
            raise ConfigurationError("Anthropic returned no text or tool calls")
        return LLMResponse(ChatMessage("assistant", text or None, tool_calls=calls or None,
                                       provider_items=blocks), body)
