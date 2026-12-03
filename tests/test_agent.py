import tempfile
import unittest
from pathlib import Path

from dlong_agent.orchestration import Agent, AgentConfig
from dlong_agent.model import ChatMessage, ScriptedProvider
from dlong_agent.tool import Tool, ToolContext, ToolRegistry, builtin_tools


class AgentTests(unittest.TestCase):
    def test_tool_call_then_final_answer(self):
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
        with tempfile.TemporaryDirectory() as directory:
            ctx = ToolContext(Path(directory))
            with self.assertRaises(Exception):
                ctx.safe_path("../secret.txt")

    def test_custom_tool_can_be_registered(self):
        registry = ToolRegistry()
        registry.register(Tool(
            "echo", "Echo", {"type": "object"}, lambda ctx, args: args
        ))
        self.assertEqual(registry.invoke("echo", ToolContext(Path.cwd()), {"x": 1}), {"x": 1})


if __name__ == "__main__":
    unittest.main()
