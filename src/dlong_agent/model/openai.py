"""Official OpenAI SDK adapter for hosted and compatible gateway APIs."""
from __future__ import annotations

import os
from typing import Any

from ..errors import ConfigurationError, ModelRequestError
from .base import ChatMessage, LLMResponse


class OpenAICompatibleProvider:
    def __init__(
        self, *, model: str, api_key: str | None = None,
        base_url: str | None = None, api: str = "responses",
        timeout: float = 60.0, extra_headers: dict[str, str] | None = None,
        client: Any = None,
    ) -> None:
        if not model:
            raise ConfigurationError("model is required")
        if api not in {"responses", "chat-completions"}:
            raise ConfigurationError("api must be responses or chat-completions")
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

    def complete(self, messages: list[ChatMessage], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
        from openai import APIError
        try:
            if self.api == "responses":
                return self._responses(messages, tools)
            payload: dict[str, Any] = {
                "model": self.model, "messages": [m.as_dict() for m in messages],
            }
            if tools:
                payload["tools"] = tools
            result = self.client.chat.completions.create(**payload)
            body = result.model_dump()
            if not body.get("choices"):
                raise ConfigurationError("Chat Completions 返回空 choices")
            message = body["choices"][0]["message"]
            text = message.get("content") or message.get("refusal")
            calls = message.get("tool_calls")
            if not text and not calls:
                raise ConfigurationError("模型没有返回文本或工具调用")
            return LLMResponse(ChatMessage("assistant", text, tool_calls=calls), body)
        except APIError as exc:
            status = getattr(exc, "status_code", None)
            endpoint = "responses" if self.api == "responses" else "chat/completions"
            raise ModelRequestError(
                f"LLM 请求失败（HTTP {status or '连接错误'}），接口类型={endpoint}，"
                "请检查 base URL、模型名称和密钥权限。",
                retryable=status is None or status in {408, 429} or status >= 500,
            ) from exc

    def _responses(self, messages: list[ChatMessage], tools: list[dict[str, Any]] | None) -> LLMResponse:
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
        result = self.client.responses.create(**payload)
        body = result.model_dump(exclude_none=True)
        if body.get("status") in {"failed", "incomplete", "cancelled", "queued", "in_progress"}:
            raise ConfigurationError(f"Responses 未完成：{body['status']}")
        output = body.get("output", [])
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
