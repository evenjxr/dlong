"""终端展示与执行循环分离后的输出行为。"""
from io import StringIO
from pathlib import Path
import unittest

from dlong_agent.terminal import _ConsoleOutput as ConsoleOutput
from dlong_agent.agent.run_state import AgentEvent


class ConsoleOutputTests(unittest.TestCase):
    def setUp(self):
        self.stdout = StringIO()
        self.stderr = StringIO()
        self.output = ConsoleOutput(stdout=self.stdout, stderr=self.stderr)

    def test_quiet_observer_emits_nothing(self):
        self.output.observe(AgentEvent("start", "run1", 1, 0))
        self.assertEqual(self.stdout.getvalue(), "")
        self.assertEqual(self.stderr.getvalue(), "")

    def test_verbose_event_uses_stderr(self):
        self.output.verbose = True
        self.output.observe(AgentEvent("route_selected", "run1", 2, 3, ok=True, route="direct_chat"))
        self.assertEqual(self.stderr.getvalue(),
                         "[route_selected] turn=2 calls=3 ok=True route=direct_chat\n")
        self.assertEqual(self.stdout.getvalue(), "")

    def test_event_without_route(self):
        self.output.verbose = True
        self.output.observe(AgentEvent("start", "run1", 0, 0))
        self.assertEqual(self.stderr.getvalue(), "[start] turn=0 calls=0 ok=None\n")

    def test_stream_is_flushed_and_final_result_is_not_duplicated(self):
        class FlushStream(StringIO):
            flush_count = 0

            def flush(self):
                self.flush_count += 1

        stream = FlushStream()
        output = ConsoleOutput(stdout=stream, stderr=self.stderr)
        output.on_delta("")
        self.assertEqual(stream.flush_count, 0)
        output.on_delta("你")
        output.on_delta("好")
        self.assertEqual(stream.flush_count, 2)
        output.show_result("你好")
        self.assertEqual(stream.getvalue(), "你好\n")

    def test_changed_result_has_explicit_heading(self):
        self.output.on_delta("草稿")
        self.output.show_result("定稿")
        self.assertEqual(self.stdout.getvalue(), "草稿\n[最终结果]\n定稿\n")

    def test_unstreamed_result_is_printed_once(self):
        self.output.show_result("done")
        self.assertEqual(self.stdout.getvalue(), "done\n")

    def test_end_stream_is_idempotent_and_clears_dedup_state(self):
        self.output.on_delta("片段")
        self.output.end_stream()
        self.output.end_stream()
        self.output.show_result("片段")
        self.assertEqual(self.stdout.getvalue(), "片段\n片段\n")

    def test_begin_clears_previous_task_state(self):
        self.output.on_delta("same")
        self.output.end_stream()
        self.output.begin()
        self.output.show_result("same")
        self.assertEqual(self.stdout.getvalue(), "same\nsame\n")

    def test_errors_and_log_paths_use_stderr(self):
        self.output.show_error(ValueError("bad input"))
        self.output.show_log_path(Path("logs"), "run1")
        self.output.show_log_path(None, "run1")
        self.output.show_log_path(Path("logs"), None)
        self.assertEqual(self.stderr.getvalue(), "错误：bad input\n诊断日志：logs/run1.jsonl\n")
        self.assertEqual(self.stdout.getvalue(), "")
