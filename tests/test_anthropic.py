"""测试 Anthropic 提供商的消息转换、工具往返、流式响应、错误处理和工厂配置。"""
from config_support import cli_config
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, MagicMock, patch

import anthropic
import httpx

from dlong_agent.model import AnthropicProvider, ChatMessage, ProviderFactory
from dlong_agent import AgentConfig, Session
from dlong_agent.agent.run_state import RunResult
from dlong_agent.utils.errors import ConfigurationError, ModelRequestError
PLAN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["steps"],
    "properties": {
        "steps": {"type": "array", "minItems": 1, "maxItems": 12, "items": {"type": "object"}},
    },
}


def response(content=None, stop="end_turn"):
    """辅助构造或执行response所需的测试输入。"""
    result = Mock()
    result.model_dump.return_value = {"content": content if content is not None else [{"type": "text", "text": "ok"}], "stop_reason": stop}
    return result


class AnthropicTests(unittest.TestCase):
    """测试类：覆盖AnthropicTests相关行为。"""
    def test_tool_roundtrip_and_native_blocks(self):
        """验证工具、往返、并、原生、块：断言返回值、状态和关键调用参数符合预期。"""
        client = Mock()
        native = [{"type": "thinking", "thinking": "private", "signature": "signature"},
                  {"type": "tool_use", "id": "a", "name": "echo", "input": {"text": "你好"}},
                  {"type": "tool_use", "id": "b", "name": "echo", "input": {}}]
        client.messages.create.side_effect = [response(native, "tool_use"), response()]
        p = AnthropicProvider(model="test", client=client)
        history = [ChatMessage("system", "system"), ChatMessage("user", "hi"), ChatMessage("assistant", "")]
        tools = [{"type": "function", "function": {"name": "echo", "description": "Echo", "parameters": {"type": "object"}, "strict": False}}]
        first = p.complete(history, tools, tool_choice="required")
        self.assertEqual(json.loads(first.message.tool_calls[0]["function"]["arguments"]), {"text": "你好"})
        p.complete(history + [first.message, ChatMessage("tool", "one", name="echo", tool_call_id="a"), ChatMessage("tool", "two", name="echo", tool_call_id="b")])
        first_payload, second = [c.kwargs for c in client.messages.create.call_args_list]
        self.assertEqual(first_payload["system"], [{"type": "text", "text": "system"}])
        self.assertEqual(first_payload["tool_choice"], {"type": "any"})
        self.assertEqual(first_payload["tools"][0]["input_schema"], {"type": "object"})
        self.assertNotIn("strict", first_payload["tools"][0])
        self.assertEqual(second["messages"][-2]["content"], native)
        self.assertEqual([b["tool_use_id"] for b in second["messages"][-1]["content"]], ["a", "b"])
        self.assertNotIn("name", second["messages"][-1])
        self.assertEqual(len(second["messages"]), 3)

    def test_rebuild_generic_history(self):
        """验证重建、通用、历史：断言返回值、状态和关键调用参数符合预期。"""
        client = Mock()
        client.messages.create.return_value = response()
        p = AnthropicProvider(model="test", client=client)
        p.complete([ChatMessage("user", "go"), ChatMessage("assistant", tool_calls=[{"id": "c", "function": {"name": "echo", "arguments": "{}"}}]), ChatMessage("tool", "", tool_call_id="c")])
        self.assertEqual(client.messages.create.call_args.kwargs["messages"][1]["content"][0]["input"], {})

    def test_structured_schema_and_temperature(self):
        """验证结构化、模式、并、温度：断言返回值、状态和关键调用参数符合预期。"""
        client = Mock()
        client.messages.create.return_value = response()
        p = AnthropicProvider(model="test", client=client, supports_temperature=False)
        p.complete_structured([ChatMessage("user", "plan")], schema=PLAN_SCHEMA, name="plan")
        payload = client.messages.create.call_args.kwargs
        fmt = payload["output_config"]["format"]
        self.assertEqual(fmt["type"], "json_schema")
        self.assertFalse(fmt["schema"]["additionalProperties"])
        self.assertNotIn("maxItems", fmt["schema"]["properties"]["steps"])
        self.assertIn("maxItems", fmt["schema"]["properties"]["steps"]["description"])
        self.assertEqual(PLAN_SCHEMA["properties"]["steps"]["maxItems"], 12)
        self.assertNotIn("tools", payload)
        p.complete([ChatMessage("user", "hi")], temperature=0)
        self.assertNotIn("temperature", client.messages.create.call_args.kwargs)

    def test_invalid_responses(self):
        """验证无效、响应：断言返回值、状态和关键调用参数符合预期。"""
        for stop, content in [("max_tokens", [{"type": "text", "text": "partial"}]), ("refusal", []), ("pause_turn", []), ("end_turn", [])]:
            with self.subTest(stop=stop):
                client = Mock()
                client.messages.create.return_value = response(content, stop)
                with self.assertRaises(ConfigurationError):
                    AnthropicProvider(model="test", client=client).complete([ChatMessage("user", "hi")])

    def test_stream_and_partial_failure(self):
        """验证流式、并、部分、失败：断言返回值、状态和关键调用参数符合预期。"""
        client = Mock()
        stream = MagicMock()
        client.messages.stream.return_value.__enter__ = Mock(return_value=stream)
        client.messages.stream.return_value.__exit__ = Mock(return_value=False)
        event = SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text="hello"))
        stream.__iter__.return_value = iter([event])
        stream.get_final_message.return_value = response()
        p = AnthropicProvider(model="test", client=client)
        callback = Mock()
        self.assertEqual(p.complete([ChatMessage("user", "hi")], stream=True, on_delta=callback).message.content, "ok")
        callback.assert_called_once_with("hello")
        def chunks():
            """辅助构造或执行chunks所需的测试输入。"""
            yield event
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://test.invalid"))
        stream.__iter__.side_effect = chunks
        with self.assertRaises(ModelRequestError) as caught:
            p.complete([ChatMessage("user", "hi")], stream=True)
        self.assertFalse(caught.exception.retryable)
        stream.__iter__.side_effect = None
        stream.__iter__.return_value = iter([event])
        with self.assertRaises(ConfigurationError):
            p.complete([ChatMessage("user", "hi")], stream=True, on_delta=Mock(side_effect=RuntimeError("broken")))

    def test_errors_retry_and_no_secrets(self):
        """验证错误、重试、并、无、秘密：断言返回值、状态和关键调用参数符合预期。"""
        client = Mock()
        client.messages.create.side_effect = anthropic.RateLimitError("secret-key", response=httpx.Response(429, request=httpx.Request("POST", "https://test.invalid")), body={"error": {"message": "secret-key prompt"}})
        with self.assertRaises(ModelRequestError) as caught:
            AnthropicProvider(model="test", client=client).complete([ChatMessage("user", "hi")])
        self.assertTrue(caught.exception.retryable)
        self.assertNotIn("secret", str(caught.exception))

    def test_factory_env_and_sdk_configuration(self):
        """验证工厂、环境、并、SDK、配置：断言返回值、状态和关键调用参数符合预期。"""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "anthropic-test", "ANTHROPIC_BASE_URL": "https://claude.invalid/v1", "OPENAI_API_KEY": "openai-test", "OPENAI_BASE_URL": "https://openai.invalid"}, clear=True):
            p = ProviderFactory().create("anthropic", model="test")
            self.assertEqual(p.client.api_key, "anthropic-test")
            self.assertEqual(p.client.max_retries, 0)
            self.assertEqual(p.base_url, "https://claude.invalid")
            p.client.close()
        with patch.dict(os.environ, {"OPENAI_API_KEY": "wrong"}, clear=True):
            with self.assertRaises(ConfigurationError):
                AnthropicProvider(model="test")

    def test_real_sdk_offline_request(self):
        """验证真实、SDK、离线、请求：断言返回值、状态和关键调用参数符合预期。"""
        requests = []
        def handler(request):
            """辅助构造或执行handler所需的测试输入。"""
            requests.append(request)
            return httpx.Response(200, json={"id": "msg_1", "type": "message", "role": "assistant", "model": "test", "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 2, "output_tokens": 1}})
        with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
            client = anthropic.Anthropic(api_key="test", base_url="https://claude.invalid", http_client=http_client, max_retries=0)
            p = AnthropicProvider(model="test", client=client)
            self.assertEqual(p.complete([ChatMessage("system", "sys"), ChatMessage("user", "hi")]).message.content, "ok")
            self.assertEqual(requests[0].url.path, "/v1/messages")
            self.assertEqual(json.loads(requests[0].content)["max_tokens"], 4096)

    def test_real_sdk_stream_multiple_tools(self):
        """验证真实、SDK、流式、多个、工具：断言返回值、状态和关键调用参数符合预期。"""
        requests = []
        native = [{"type": "tool_use", "id": "a", "name": "echo", "input": {}},
                  {"type": "tool_use", "id": "b", "name": "echo", "input": {}}]
        def handler(request):
            """辅助构造或执行handler所需的测试输入。"""
            requests.append(json.loads(request.content))
            if len(requests) == 2:
                return httpx.Response(200, json={"id": "msg_2", "type": "message", "role": "assistant", "model": "test", "content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 3, "output_tokens": 1}})
            events = [{"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "test", "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 0}}}]
            for i, block in enumerate(native):
                events.extend([{"type": "content_block_start", "index": i, "content_block": block},
                               {"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": '{"x":1}'}},
                               {"type": "content_block_stop", "index": i}])
            events.extend([{"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 10}}, {"type": "message_stop"}])
            data = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=data.encode())
        with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
            client = anthropic.Anthropic(api_key="test", base_url="https://claude.invalid", http_client=http_client, max_retries=0)
            p = AnthropicProvider(model="test", client=client)
            history = [ChatMessage("user", "hi")]
            result = p.complete(history, stream=True)
            self.assertEqual(len(result.message.tool_calls), 2)
            self.assertEqual(json.loads(result.message.tool_calls[0]["function"]["arguments"]), {"x": 1})
            final = p.complete(history + [result.message, ChatMessage("tool", "1", tool_call_id="a"), ChatMessage("tool", "2", tool_call_id="b")])
            self.assertEqual(final.message.content, "done")
            self.assertEqual(len(requests[1]["messages"][-1]["content"]), 2)

    def test_structured_rejects_tool_response(self):
        """验证结构化、拒绝、工具、response：断言返回值、状态和关键调用参数符合预期。"""
        client = Mock()
        client.messages.create.return_value = response([{"type": "tool_use", "id": "a", "name": "echo", "input": {}}], "tool_use")
        with self.assertRaises(ConfigurationError):
            AnthropicProvider(model="test", client=client).complete_structured([ChatMessage("user", "hi")], schema=PLAN_SCHEMA, name="plan")

    def test_cli_provider_selection(self):
        """验证命令行、提供商、选择：断言返回值、状态和关键调用参数符合预期。"""
        from dlong_agent.cli import main
        with cli_config('[model]\nprovider = "anthropic"\nbase_url = "https://right.invalid"\nno_temperature = true\nmax_output_tokens = 512'), patch("sys.argv", ["dlong-agent", "hi"]), patch("dlong_agent.cli.ProviderFactory") as factory, patch("dlong_agent.cli.SessionAgent") as agent:
            agent.return_value.start.return_value = RunResult("test-run", "completed", output="ok")
            main()
            factory.return_value.create.assert_called_once_with("anthropic", model="claude-sonnet-4-5", base_url="https://right.invalid", supports_temperature=False, max_tokens=512)
            self.assertIs(agent.call_args.args[0], factory.return_value.create.return_value)
            self.assertIsInstance(agent.call_args.args[1], Session)
            self.assertIsInstance(agent.call_args.args[2], AgentConfig)
            self.assertEqual(len(agent.call_args.args), 3)
            self.assertEqual(agent.call_args.kwargs, {})


if __name__ == "__main__":
    unittest.main()
