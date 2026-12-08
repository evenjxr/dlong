import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from dlong_agent.errors import AgentError, ModelRequestError
from dlong_agent.model import ChatMessage, LLMResponse
from dlong_agent.orchestration import Agent, AgentConfig, StructuredRouter
from dlong_agent.tool import Tool, ToolRegistry


def answer(text):
    """构造助手文本消息。"""
    return LLMResponse(ChatMessage("assistant", text))


def provider():
    """创建脚本化模型提供者。"""
    return Mock(model="test", api="responses", _api_key="test-credential-value")


def entries(directory):
    """读取进程日志条目。"""
    files = list(Path(directory).glob("*.jsonl"))
    return [json.loads(line) for file in files for line in file.read_text().splitlines()]


class ProcessLoggingTests(unittest.TestCase):
    """进程日志、重试和敏感信息处理测试。"""
    def test_invalid_plan_diagnostics_and_opt_in_payload(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        raw_plan = json.dumps({"steps": [{
            "id": "one", "goal": "PRIVATE_PROJECT_CONTENT",
            "required_tool_group": ["unavailable_tool"], "depends_on": [],
        }]})
        for include_content in (False, True):
            with self.subTest(content=include_content), tempfile.TemporaryDirectory() as directory:
                model = provider()
                model.complete_structured.side_effect = [
                    answer('{"route":"complex_plan"}'), answer(raw_plan),
                ]
                agent = Agent(model, ToolRegistry(),
                              AgentConfig(log_dir=Path(directory), log_content=include_content, max_plan_repairs=0),
                              router=StructuredRouter(model))
                with self.assertRaisesRegex(AgentError, "invalid structured plan"):
                    agent.run("PRIVATE_USER_INPUT")
                records = entries(directory)
                validation = next(r for r in records if r["event"] == "plan_validation")
                self.assertFalse(validation["valid"])
                self.assertEqual(validation["reason"], "plan requested unavailable tools")
                failures = [r for r in records if r["event"] == "task_failure"]
                self.assertEqual([c["type"] for c in failures[0]["error_chain"]], ["AgentError", "ValueError"])
                phases = [r["stage"] for r in records if r["event"] == "request_end"]
                self.assertEqual(phases, ["route", "planner"])
                combined = json.dumps(records)
                self.assertEqual("PRIVATE_PROJECT_CONTENT" in combined, include_content)
                self.assertEqual("PRIVATE_USER_INPUT" in combined, include_content)
                model.complete.assert_not_called()
                self.assertEqual(model.complete_structured.call_count, 2)

    def test_model_retry_attempts_and_separate_task_logs(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        with tempfile.TemporaryDirectory() as directory:
            model = provider()
            model.complete.side_effect = [
                ModelRequestError("temporary", retryable=True), answer("ok"), answer("again"),
            ]
            agent = Agent(model, ToolRegistry(), AgentConfig(log_dir=Path(directory)))
            agent.retry.delay = 0
            self.assertEqual(agent.run("one"), "ok")
            self.assertEqual(agent.run("two"), "again")
            records = entries(directory)
            self.assertEqual(len({r["task_id"] for r in records}), 2)
            begins = [r for r in records if r["event"] == "request_begin"]
            self.assertEqual(sorted(r["attempt"] for r in begins), [1, 1, 2])
            self.assertEqual(model.complete.call_count, 3)

    def test_tool_returncode_without_output_content(self):
        """验证工具返回码不发生输出内容，并断言相关结果、异常、预算或副作用符合预期。"""
        with tempfile.TemporaryDirectory() as directory:
            tools = ToolRegistry()
            effect = Mock(return_value={"returncode": 1, "stdout": "PRIVATE_OUTPUT"})
            tools.register(Tool("test_command", "Test", {}, effect))
            model = provider()
            model.complete.side_effect = [
                LLMResponse(ChatMessage("assistant", tool_calls=[{
                    "id": "call1", "function": {"name": "test_command", "arguments": "{}"},
                }])), answer("reported failure"),
            ]
            agent = Agent(model, tools, AgentConfig(log_dir=Path(directory)))
            agent.run("run test")
            records = entries(directory)
            result = next(r for r in records if r["event"] == "tool_end" and r["stage"] == "tool")
            self.assertEqual(result["returncode"], 1)
            self.assertEqual(result["call_id"], "call1")
            self.assertNotIn("PRIVATE_OUTPUT", json.dumps(records))
            effect.assert_called_once()

    def test_content_mode_redacts_configured_key(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        with tempfile.TemporaryDirectory() as directory:
            model = provider()
            model.complete.return_value = answer("secret=test-credential-value")
            agent = Agent(model, ToolRegistry(), AgentConfig(log_dir=Path(directory), log_content=True))
            agent.run("test-credential-value")
            log = json.dumps(entries(directory))
            self.assertNotIn("test-credential-value", log)
            self.assertIn("[REDACTED]", log)
