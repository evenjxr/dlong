"""终端人工输入不会把空输入或非交互输入误当成授权。"""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import unittest
from unittest.mock import Mock, patch

from config_support import cli_config
from dlong_agent.cli import collect_reply, main
from dlong_agent.orchestration.runtime.human import HumanRequest, RunResult


class CliHumanTests(unittest.TestCase):
    """验证审批界面和任务恢复入口。"""

    def test_empty_approval_is_rejected(self):
        """空确认只表示拒绝，不隐式执行工具。"""
        request = HumanRequest("r1", "approve", "写入文件？", {"path": "a.txt"})
        with patch("builtins.input", side_effect=["", "稍后处理"]), redirect_stdout(StringIO()):
            reply = collect_reply(request)
        self.assertFalse(reply.approved)
        self.assertEqual(reply.request_id, "r1")
        self.assertEqual(reply.text, "稍后处理")

    def test_clarification_requires_content(self):
        """澄清回答忽略空行，保留用户实际补充。"""
        request = HumanRequest("r1", "clarify", "选择哪个目录？")
        with patch("builtins.input", side_effect=["", "src"]), redirect_stdout(StringIO()):
            reply = collect_reply(request)
        self.assertEqual(reply.text, "src")
        self.assertIsNone(reply.approved)

    def test_non_tty_does_not_answer_pending_approval(self):
        """管道输入只展示待决请求，不消费额外输入或默认批准。"""
        request = HumanRequest("r1", "approve", "执行 Shell？", {"command": "echo hi"})
        with cli_config(), patch("sys.argv", ["dlong-agent", "task"]), \
                patch("dlong_agent.cli.ProviderFactory"), patch("dlong_agent.cli.Agent") as factory, \
                patch("sys.stdin.isatty", return_value=False), patch("builtins.input") as input_fn, \
                redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()) as errors:
            agent = factory.return_value
            agent.state = None
            agent.start.return_value = RunResult("run1", "waiting_input", requests=[request])
            main()
            agent.resume.assert_not_called()
            input_fn.assert_not_called()
        self.assertIn("echo hi", output.getvalue())
        self.assertIn("/resume run1", errors.getvalue())

    def test_resume_command_reads_existing_requests(self):
        """恢复命令先读取检查点，再由终端收集待决回复。"""
        with cli_config(), patch("sys.argv", ["dlong-agent", "/resume run1"]), \
                patch("dlong_agent.cli.ProviderFactory"), patch("dlong_agent.cli.Agent") as factory, \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            agent = factory.return_value
            agent.state = None
            agent.resume.return_value = RunResult("run1", "completed", "done")
            main()
            agent.resume.assert_called_once_with("run1", [])
            agent.start.assert_not_called()
