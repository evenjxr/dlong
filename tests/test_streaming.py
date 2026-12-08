from config_support import cli_config
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, MagicMock

import httpx
from openai import APIConnectionError

from dlong_agent.errors import ModelRequestError, ConfigurationError
from dlong_agent.model import ChatMessage, OpenAICompatibleProvider


class StreamingTests(unittest.TestCase):
    """流式响应、回调和命令行输出测试。"""
    def setup_stream(self, api):
        """配置流式响应测试桩。"""
        client = Mock()
        events = MagicMock()
        manager = MagicMock()
        manager.__enter__.return_value = events
        endpoint = client.responses if api == "responses" else client.chat.completions
        endpoint.stream.return_value = manager
        events.__iter__.return_value = iter([
            SimpleNamespace(type="response.output_text.delta" if api == "responses" else "content.delta", delta="hello"),
            SimpleNamespace(type="response.output_text.delta" if api == "responses" else "content.delta", delta=" world"),
        ])
        final = Mock()
        if api == "responses":
            final.model_dump.return_value = {"status": "completed", "output": [
                {"type": "message", "content": [{"type": "output_text", "text": "hello world"}]}
            ]}
            events.get_final_response.return_value = final
        else:
            final.model_dump.return_value = {"choices": [{"message": {"content": "hello world"}}]}
            events.get_final_completion.return_value = final
        return client, endpoint, events

    def test_stream_delta_and_final_both_protocols(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        for api in ("responses", "chat-completions"):
            with self.subTest(api=api):
                client, endpoint, events = self.setup_stream(api)
                chunks = []
                provider = OpenAICompatibleProvider(model="test", api=api, client=client)
                result = provider.complete([ChatMessage("user", "hi")], stream=True,
                                           temperature=0.7, on_delta=chunks.append)
                self.assertEqual(chunks, ["hello", " world"])
                self.assertEqual(result.message.content, "hello world")
                self.assertEqual(endpoint.stream.call_args.kwargs["temperature"], 0.7)
                self.assertNotIn("tools", endpoint.stream.call_args.kwargs)
                endpoint.create.assert_not_called()

    def test_partial_stream_not_retryable(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        client, endpoint, events = self.setup_stream("responses")
        def chunks():
            """生成流式片段。"""
            yield SimpleNamespace(type="response.output_text.delta", delta="partial")
            raise APIConnectionError(request=httpx.Request("POST", "https://test.invalid"))
        events.__iter__.side_effect = chunks
        provider = OpenAICompatibleProvider(model="test", client=client)
        with self.assertRaises(ModelRequestError) as caught:
            provider.complete([], stream=True, on_delta=lambda text: None)
        self.assertFalse(caught.exception.retryable)

    def test_temperature_can_be_disabled(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        client, endpoint, events = self.setup_stream("responses")
        provider = OpenAICompatibleProvider(model="test", client=client,
                                            supports_temperature=False, reasoning_effort="high")
        provider.complete([], stream=True, temperature=0)
        options = endpoint.stream.call_args.kwargs
        self.assertNotIn("temperature", options)
        self.assertEqual(options["reasoning"], {"effort": "high"})

    def test_callback_failure_is_not_retryable_request(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        client, endpoint, events = self.setup_stream("responses")
        callback = Mock(side_effect=RuntimeError("display broke"))
        with self.assertRaises(ConfigurationError):
            OpenAICompatibleProvider(model="test", client=client).complete([], stream=True, on_delta=callback)

    def test_decision_options(self):
        """验证决策选项，并断言相关结果、异常、预算或副作用符合预期。"""
        client = Mock()
        client.chat.completions.create.return_value.model_dump.return_value = {
            "choices": [{"message": {"content": "ok"}}]
        }
        provider = OpenAICompatibleProvider(model="test", api="chat-completions", client=client)
        provider.complete([], temperature=0, tool_choice="auto")
        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["temperature"], 0)
        self.assertEqual(kwargs["tool_choice"], "auto")

    def test_cli_does_not_duplicate_streamed_answer(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        from dlong_agent.cli import main

        output = StringIO()
        def make_agent(*args, **kwargs):
            """创建流式测试代理。"""
            from dlong_agent.orchestration import RunResult
            instance = Mock()
            instance.state = None
            instance.config.log_dir = None
            def start(prompt):
                """运行测试代理并收集结果。"""
                kwargs['on_delta']('hello')
                kwargs['on_delta'](' world')
                return RunResult("stream-test", "completed", 'hello world')
            instance.start.side_effect = start
            return instance
        with cli_config(), patch('sys.argv', ['dlong-agent', 'hi']), \
             patch('dlong_agent.cli.ProviderFactory.create'), \
             patch('dlong_agent.cli.Agent', side_effect=make_agent), \
             redirect_stdout(output):
            main()
        self.assertEqual(output.getvalue(), 'hello world\n')
