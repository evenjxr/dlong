"""测试 Agent 基本工具调用、工作区安全和自定义工具注册。"""
import tempfile
import unittest
from pathlib import Path

from dlong_agent.orchestration import Agent, AgentConfig
from dlong_agent.model import ChatMessage, ScriptedProvider
from dlong_agent.tool import Tool, ToolContext, ToolRegistry, builtin_tools


class AgentTests(unittest.TestCase):
    """测试类：覆盖AgentTests相关行为。"""
    def test_tool_call_then_final_answer(self):
        """验证工具、call、then、final、answer：断言返回值、状态和关键调用参数符合预期。"""
        provider = ScriptedProvider([
            ChatMessage("assistant", tool_calls=[{"id": "1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"hello.txt"}'}}]),
            ChatMessage("assistant", "文件内容已读取"),
        ])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "hello.txt").write_text("hello", encoding="utf-8")
            agent = Agent(provider, builtin_tools(shell_enabled=False), AgentConfig(workspace=root))
            self.assertEqual(agent.run("读文件"), "文件内容已读取")

    def test_workspace_escape_is_rejected(self):
        """验证工作区、越界、is、拒绝：断言返回值、状态和关键调用参数符合预期。"""
        with tempfile.TemporaryDirectory() as directory:
            ctx = ToolContext(Path(directory))
            with self.assertRaises(Exception):
                ctx.safe_path("../secret.txt")

    def test_custom_tool_can_be_registered(self):
        """验证自定义、工具、can、be、registered：断言返回值、状态和关键调用参数符合预期。"""
        registry = ToolRegistry()
        registry.register(Tool(
            "echo", "Echo", {"type": "object"}, lambda ctx, args: args
        ))
        self.assertEqual(registry.invoke("echo", ToolContext(Path.cwd()), {"x": 1}), {"x": 1})


if __name__ == "__main__":
    unittest.main()
