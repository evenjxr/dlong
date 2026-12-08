"""测试诊断日志在异常、元数据模式和敏感内容场景下的安全性。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from dlong_agent.errors import ConfigurationError
from dlong_agent.model import ChatMessage, LLMResponse, OpenAICompatibleProvider
from dlong_agent.orchestration import Agent, AgentConfig
from dlong_agent.orchestration.runtime.diagnostics import RunJournal
from dlong_agent.tool import ToolRegistry


class BrokenError(Exception):
    """测试类：覆盖BrokenError相关行为。"""
    def __str__(self):
        """辅助构造或执行__str__所需的测试输入。"""
        raise RuntimeError("broken exception formatter")

    @property
    def status_code(self):
        """辅助构造或执行status_code所需的测试输入。"""
        raise RuntimeError("broken exception metadata")


class DiagnosticSafetyTests(unittest.TestCase):
    """测试类：覆盖DiagnosticSafetyTests相关行为。"""
    def test_diagnostics_preserve_original_exception(self):
        """验证diagnostics、保留、original、exception：断言返回值、状态和关键调用参数符合预期。"""
        for content in (False, True):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as directory:
                original = BrokenError()
                model = Mock(model="test", api="responses")
                model.complete.side_effect = original
                agent = Agent(model, ToolRegistry(), AgentConfig(
                    log_dir=Path(directory), log_content=content,
                ))
                with self.assertRaises(BrokenError) as caught:
                    agent.run("hello")
                self.assertIs(caught.exception, original)
                self.assertEqual(agent.state.status, "failed")
                self.assertEqual(agent.context.snapshot()["scopes"]["main"]["messages"], [])
                self.assertTrue(any(record["payload"].get("content") == "hello"
                                    for record in agent.context.records()
                                    if isinstance(record["payload"], dict)))
                model.complete.assert_called_once()

    def test_metadata_mode_does_not_serialize_messages(self):
        """验证metadata、模式、不会、not、serialize、messages：断言返回值、状态和关键调用参数符合预期。"""
        message = Mock()
        message.as_dict.side_effect = RuntimeError("must not serialize")
        result = LLMResponse(ChatMessage("assistant", "done"))
        operation = Mock(return_value=result)
        with tempfile.TemporaryDirectory() as directory:
            journal = RunJournal(Path(directory), "task")
            try:
                actual = journal.request(operation, stage="model", provider=Mock(model="test", api="responses"), messages=[message])
            finally:
                journal.close()
        self.assertIs(actual, result)
        operation.assert_called_once()
        message.as_dict.assert_not_called()

    def test_raw_content_serialization_error_does_not_prevent_request(self):
        """验证raw、content、serialization、错误、不会、not、prevent、请求：断言返回值、状态和关键调用参数符合预期。"""
        message = Mock()
        message.as_dict.side_effect = RuntimeError("bad serializer")
        result = LLMResponse(ChatMessage("assistant", "done"))
        operation = Mock(return_value=result)
        with tempfile.TemporaryDirectory() as directory:
            journal = RunJournal(Path(directory), "task", content=True)
            try:
                actual = journal.request(operation, stage="model", provider=Mock(model="test", api="responses"), messages=[message])
            finally:
                journal.close()
        self.assertIs(actual, result)
        operation.assert_called_once()

    def test_untrusted_failure_text_not_in_default_log(self):
        """验证untrusted、失败、文本、not、in、默认、log：断言返回值、状态和关键调用参数符合预期。"""
        with tempfile.TemporaryDirectory() as directory:
            provider = Mock(model="test", api="responses")
            provider.complete.side_effect = ValueError("PRIVATE_DOCUMENT_TEXT")
            agent = Agent(provider, ToolRegistry(), AgentConfig(log_dir=Path(directory)))
            with self.assertRaises(ValueError):
                agent.run("request")
            text = next(Path(directory).glob("*.jsonl")).read_text()
            self.assertNotIn("PRIVATE_DOCUMENT_TEXT", text)
            records = [json.loads(line) for line in text.splitlines()]
            self.assertTrue(any(record["event"] == "task_failure" for record in records))

    def test_truncated_chat_response_rejected(self):
        """验证truncated、chat、response、拒绝：断言返回值、状态和关键调用参数符合预期。"""
        for reason in ("length", "content_filter"):
            with self.subTest(reason=reason):
                client = Mock()
                client.chat.completions.create.return_value.model_dump.return_value = {
                    "choices": [{"finish_reason": reason, "message": {"content": "partial"}}]
                }
                provider = OpenAICompatibleProvider(model="test", api="chat-completions", client=client)
                with self.assertRaisesRegex(ConfigurationError, "incomplete"):
                    provider.complete([ChatMessage("user", "task")])
