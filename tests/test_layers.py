import ast
import unittest
from pathlib import Path
from unittest.mock import Mock

from dlong_agent.model import ChatMessage, LLMResponse, ScriptedProvider
from dlong_agent.orchestration import Agent, AgentConfig, ContextManager
from dlong_agent.orchestration.retry import RetryPolicy
from dlong_agent.tool import Tool, ToolRegistry
from dlong_agent.errors import AgentError, ModelRequestError


class LayerTests(unittest.TestCase):
    def test_memory_across_requests(self):
        provider = Mock()
        provider.complete.return_value = LLMResponse(ChatMessage("assistant", "ok"))
        agent = Agent(provider, ToolRegistry())
        agent.run("first")
        agent.run("second")
        self.assertEqual([m.content for m in provider.complete.call_args.args[0]], [agent.config.system_prompt, "first", "ok", "second"])

    def test_trim_complete_turn(self):
        messages = [ChatMessage("system", "sys"), ChatMessage("user", "old"),
                    ChatMessage("assistant", tool_calls=[{"id": "c"}]),
                    ChatMessage("tool", "result", tool_call_id="c"),
                    ChatMessage("assistant", "done"), ChatMessage("user", "new")]
        result = ContextManager(4).prepare(messages)
        self.assertEqual([m.content for m in result], ["sys", "new"])

    def test_current_turn_not_split(self):
        messages = [ChatMessage("system", "sys"), ChatMessage("user", "task"),
                    ChatMessage("assistant", tool_calls=[{"id": "c"}]),
                    ChatMessage("tool", "result", tool_call_id="c")]
        with self.assertRaises(AgentError):
            ContextManager(3).prepare(messages)

    def test_policy_blocks_hallucinated_tool(self):
        handler = Mock()
        tools = ToolRegistry()
        tools.register(Tool("shell", "shell", {}, handler))
        provider = Mock()
        provider.complete.side_effect = [LLMResponse(ChatMessage("assistant", tool_calls=[
            {"id": "c", "function": {"name": "shell", "arguments": "{}"}}
        ])), LLMResponse(ChatMessage("assistant", "done"))]
        agent = Agent(provider, tools, AgentConfig(shell_enabled=False))
        agent.run("run shell")
        handler.assert_not_called()
        self.assertEqual(provider.complete.call_args_list[0].args[1], [])
        self.assertIn('"ok": false', provider.complete.call_args_list[1].args[0][-1].content)

    def test_retry_transient_only(self):
        operation = Mock(side_effect=[ModelRequestError("busy", retryable=True), "ok"])
        self.assertEqual(RetryPolicy(1, 0).call(operation), "ok")
        permanent = Mock(side_effect=ModelRequestError("404"))
        with self.assertRaises(ModelRequestError):
            RetryPolicy(2, 0).call(permanent)
        self.assertEqual(permanent.call_count, 1)

    def test_failed_turn_rolls_back_memory(self):
        provider = Mock()
        provider.complete.side_effect = ModelRequestError("404")
        agent = Agent(provider, ToolRegistry())
        with self.assertRaises(ModelRequestError):
            agent.run("failed")
        self.assertEqual(len(agent.memory.snapshot()), 1)

    def test_lower_layers_do_not_import_upper_layers(self):
        root = Path(__file__).resolve().parents[1] / "src" / "dlong_agent"
        for layer, forbidden in [("model", {"orchestration", "tool", "tools", "agent"}), ("tool", {"model", "llm", "orchestration", "agent"})]:
            for file in (root / layer).glob("*.py"):
                for node in ast.walk(ast.parse(file.read_text())):
                    if isinstance(node, ast.ImportFrom):
                        self.assertFalse(set((node.module or "").split(".")) & forbidden, str(file))
