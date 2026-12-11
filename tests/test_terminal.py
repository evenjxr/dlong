"""终端会话：输出端口接线、人工边界展示与回复收集。"""
from io import StringIO
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_support import FakeModel, fixed_router, tool_call

from dlong_agent import (
    AgentConfig, ChatMessage, Session, SessionAgent, SessionConfig, Tool, ToolRegistry,
)
from dlong_agent.terminal import Terminal


def answer(text):
    return ChatMessage("assistant", text)


class TerminalTests(unittest.TestCase):
    def setUp(self):
        self.stdout = StringIO()
        self.stderr = StringIO()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.session = Session(SessionConfig(workspace=self.root))

    def agent(self, responses, *, config=None, tools=None):
        model = FakeModel(responses)
        agent = SessionAgent(
            model, self.session, config, tools=tools, router=fixed_router("single_tool")
        )
        return Terminal(agent, stdout=self.stdout, stderr=self.stderr)

    def test_reload_rebuilds_agent_keeping_session(self):
        calls = []
        model = FakeModel([answer("done")])
        agent = SessionAgent(model, self.session, router=fixed_router("direct_chat"))
        terminal = Terminal(
            agent, stdout=self.stdout, stderr=self.stderr,
            reload=lambda: calls.append(1) or SessionAgent(
                FakeModel([answer("fresh")]), self.session, router=fixed_router("direct_chat")
            ),
        )
        terminal.run("/reload")
        self.assertEqual(self.stdout.getvalue().strip(), "已重新加载配置，新配置对下一个任务生效。")
        self.assertIsNot(terminal.agent, agent)          # 内核已重建
        self.assertIs(terminal.agent.session, self.session)  # 会话保持不变
        terminal.run("new task")                          # 新内核可继续工作
        self.assertIn("fresh", self.stdout.getvalue())

    def test_run_prints_result_to_stdout(self):
        terminal = self.agent([answer("done")])
        terminal.run("task")
        self.assertEqual(self.stdout.getvalue(), "done\n")

    def test_waiting_request_shows_json_and_hint_when_non_tty(self):
        handler = lambda context, arguments: {"ok": True}
        tools = ToolRegistry()
        tools.register(Tool("effect", "Effect", {"type": "object"}, handler))
        terminal = self.agent(
            [tool_call("c1", "effect"), answer("done")],
            config=AgentConfig(approval_required_tools={"effect"}),
            tools=tools,
        )
        with patch("sys.stdin.isatty", return_value=False), patch("builtins.input") as input_fn:
            terminal.run("task")
        input_fn.assert_not_called()
        self.assertIn('"kind": "approve"', self.stdout.getvalue())
        self.assertIn("/resume", self.stderr.getvalue())

    def test_tty_collects_approval_and_resumes(self):
        handler = lambda context, arguments: {"ok": True}
        tools = ToolRegistry()
        tools.register(Tool("effect", "Effect", {"type": "object"}, handler))
        terminal = self.agent(
            [tool_call("c1", "effect"), answer("done")],
            config=AgentConfig(approval_required_tools={"effect"}),
            tools=tools,
        )
        with patch("sys.stdin.isatty", return_value=True), patch(
            "builtins.input", return_value="y"
        ):
            terminal.run("task")
        self.assertIn("done\n", self.stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
