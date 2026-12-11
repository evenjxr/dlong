"""使用官方 OpenAI SDK 适配托管接口与兼容网关。"""
from __future__ import annotations

import os
import re
from typing import Any
from collections.abc import Callable

from ..utils.errors import ConfigurationError, ModelRequestError
from .base import ChatMessage, LLMResponse


class OpenAICompatibleProvider:
    """适配 OpenAI Responses 与 Chat Completions 接口的消息和响应。"""
    def __init__(
        self, *, model: str, api_key: str | None = None,
        base_url: str | None = None, api: str = "responses",
        timeout: float = 60.0, extra_headers: dict[str, str] | None = None,
        client: Any = None,
        no_temperature: bool = True,
        reasoning_effort: str | None = None,
        company: str = "",
    ) -> None:
        """校验模型和接口配置，复用客户端或创建禁用 SDK 重试的客户端。"""
        if not model:
            raise ConfigurationError("model is required")
        if api not in {"responses", "chat-completions"}:
            raise ConfigurationError("api must be responses or chat-completions")
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.supports_temperature = not no_temperature
        self.reasoning_effort = reasoning_effort
        self.model = model
        self.api = api
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        if client is None:
            from openai import OpenAI, OpenAIError
            try:
                client = OpenAI(
                    api_key=api_key or os.getenv("OPENAI_API_KEY"),
                    base_url=self.base_url, timeout=timeout,
                    default_headers=extra_headers, max_retries=0,
                )
            except OpenAIError as exc:
                raise ConfigurationError("无法初始化 OpenAI SDK，请检查 OPENAI_API_KEY。") from exc
        self.client = client

    def complete(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        *,
        stream: bool = False,
        temperature: float | None = None,
        tool_choice: str | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        """转发普通补全请求及工具、采样和流式输出选项。"""
        return self._complete(
            messages, tools, stream=stream, temperature=temperature,
            tool_choice=tool_choice, on_delta=on_delta,
        )

    def complete_structured(self, messages: list[ChatMessage], *, schema: dict[str, Any], name: str) -> LLMResponse:
        """请求严格 JSON 模式约束，绝不降级为普通 JSON 模式；兼容后端可能忽略约束，调用方仍须本地校验领域模式，拒绝响应不属于结构化数据。"""
        return self._complete(messages, None, {"name": name, "schema": schema, "strict": True})

    def _complete(self, messages, tools, structured=None, *, stream=False,
                  temperature=None, tool_choice=None, on_delta=None) -> LLMResponse:
        """分派接口请求，并根据错误状态和是否已输出文本标注可重试性。"""
        from openai import APIError
        emitted = False

        def emit(delta):
            """转发非空文本增量，记录输出状态并包装回调异常。"""
            nonlocal emitted
            if not delta:
                return
            emitted = True
            if on_delta is not None:
                try:
                    on_delta(delta)
                except Exception as exc:
                    raise ConfigurationError("stream output callback failed") from exc

        options = {}
        if temperature is not None and self.supports_temperature:
            options["temperature"] = temperature
        if tool_choice is not None:
            options["tool_choice"] = tool_choice
        try:
            if self.api == "responses":
                return self._responses(messages, tools, structured, stream=stream, options=options, on_delta=emit)
            return self._chat_completions(messages, tools, structured, stream=stream, options=options, on_delta=emit)
        except APIError as exc:
            status = getattr(exc, "status_code", None)
            endpoint = "responses" if self.api == "responses" else "chat/completions"
            detail = self._error_detail(exc)
            raise ModelRequestError(
                f"LLM 请求失败（HTTP {status or '连接错误'}），接口类型={endpoint}，"
                f"服务端详情：{detail}",
                retryable=not emitted and (status is None or status in {408, 409, 429} or status >= 500),
            ) from exc

    def _error_detail(self, exc: Exception) -> str:
        # Do not dump request headers, prompts, or the entire response object.
        """提取有限错误字段，遮蔽已知密钥与常见令牌格式，并限制详情长度。"""
        body = getattr(exc, "body", None)
        error = body.get("error", body) if isinstance(body, dict) else body
        if isinstance(error, dict):
            parts = [f"{key}={error[key]}" for key in ("message", "code", "param", "type")
                     if isinstance(error.get(key), (str, int))]
            detail = "; ".join(parts) or "未提供结构化错误原因"
        elif isinstance(error, str):
            detail = error
        else:
            detail = "服务端未提供错误详情"
        for secret in (self._api_key, getattr(self.client, "api_key", None)):
            if isinstance(secret, str) and secret:
                detail = detail.replace(secret, "[REDACTED]")
        detail = re.sub(r"(?i)Bearer\s+[^\s,;]+", "Bearer [REDACTED]", detail)
        detail = re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", detail)
        return " ".join(detail.split())[:1500]

    def _chat_completions(self, messages: list[ChatMessage], tools: list[dict[str, Any]] | None, structured=None, *, stream=False, options=None, on_delta=None) -> LLMResponse:
        """构造聊天补全请求并处理流式结果，拒绝无内容或不完整的响应。"""
        payload: dict[str, Any] = {
            "model": self.model, "messages": [m.as_dict() for m in messages],
        }
        if tools:
            payload["tools"] = tools
        if structured is not None:
            payload["response_format"] = {"type": "json_schema", "json_schema": structured}
        payload.update(options or {})
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if stream:
            with self.client.chat.completions.stream(**payload) as events:
                for event in events:
                    if event.type == "content.delta":
                        on_delta(event.delta)
                result = events.get_final_completion()
        else:
            result = self.client.chat.completions.create(**payload)
        body = result.model_dump()
        if not body.get("choices"):
            raise ConfigurationError("Chat Completions 返回空 choices")
        choice = body["choices"][0]
        message = choice["message"]
        if choice.get("finish_reason") not in {None, "stop", "tool_calls"}:
            raise ConfigurationError("Chat Completions response incomplete or filtered")
        if structured is not None and (message.get("refusal") or message.get("tool_calls")
                                       or choice.get("finish_reason") not in {None, "stop"}):
            raise ConfigurationError("structured completion refused, incomplete or contained tool calls")
        text = message.get("content") or message.get("refusal")
        calls = message.get("tool_calls")
        if not text and not calls:
            raise ConfigurationError("模型没有返回文本或工具调用")
        return LLMResponse(ChatMessage("assistant", text, tool_calls=calls), body)

    def _responses(self, messages: list[ChatMessage], tools: list[dict[str, Any]] | None, structured=None, *, stream=False, options=None, on_delta=None) -> LLMResponse:
        """转换 Responses 请求与结果，回放完整历史输出条目并校验响应完成状态。"""
        items: list[dict[str, Any]] = []
        for message in messages:
            # Replay complete output items, including reasoning items, on later turns.
            if message.provider_items is not None:
                items.extend(message.provider_items)
                continue
            if message.role == "tool":
                items.append({"type": "function_call_output", "call_id": message.tool_call_id, "output": message.content or ""})
                continue
            if message.content is not None:
                items.append({"role": message.role, "content": message.content})
            for call in message.tool_calls or []:
                items.append({"type": "function_call", "call_id": call["id"], "name": call["function"]["name"], "arguments": call["function"]["arguments"]})
        payload: dict[str, Any] = {"model": self.model, "input": items, "store": False}
        if tools:
            payload["tools"] = [{"type": "function", **tool["function"], "strict": False} for tool in tools]
        if structured is not None:
            payload["text"] = {"format": {"type": "json_schema", **structured}}
        payload.update(options or {})
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        if stream:
            with self.client.responses.stream(**payload) as events:
                for event in events:
                    if event.type == "response.output_text.delta":
                        on_delta(event.delta)
                    elif event.type in {"error", "response.failed"}:
                        raise ConfigurationError("Responses stream failed")
                result = events.get_final_response()
        else:
            result = self.client.responses.create(**payload)
        body = result.model_dump(exclude_none=True)
        if body.get("status") in {"failed", "incomplete", "cancelled", "queued", "in_progress"}:
            raise ConfigurationError(f"Responses 未完成：{body['status']}")
        output = body.get("output", [])
        if structured is not None and any(
            item.get("type") == "function_call" or any(part.get("type") == "refusal"
                for part in item.get("content", [])) for item in output
        ):
            raise ConfigurationError("structured completion refused or contained tool calls")
        calls = []
        text = []
        for item in output:
            if item["type"] == "function_call":
                calls.append({"id": item["call_id"], "type": "function", "function": {"name": item["name"], "arguments": item["arguments"]}})
            elif item["type"] == "message":
                for part in item.get("content", []):
                    if part["type"] == "output_text":
                        text.append(part["text"])
                    elif part["type"] == "refusal":
                        text.append(part["refusal"])
        if not text and not calls:
            raise ConfigurationError("Responses 没有返回文本或工具调用")
        return LLMResponse(ChatMessage("assistant", "\n".join(text) or None, tool_calls=calls or None, provider_items=output), body)
