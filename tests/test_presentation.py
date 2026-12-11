"""纯终端展示格式化函数测试。"""
from pathlib import Path
import unittest

from dlong_agent.agent.run_state import HumanRequest
from dlong_agent.agent.run_state import AgentEvent
from dlong_agent.utils.presentation import (
    format_error,
    format_event,
    format_human_request,
    format_log_path,
    format_result,
)


class PresentationTests(unittest.TestCase):
    def test_format_event(self):
        self.assertEqual(
            format_event(AgentEvent("route_selected", "run1", 2, 3, ok=True, route="direct_chat")),
            "[route_selected] turn=2 calls=3 ok=True route=direct_chat",
        )
        self.assertEqual(format_event(AgentEvent("start", "run1", 0, 0)), "[start] turn=0 calls=0 ok=None")

    def test_format_error(self):
        self.assertEqual(format_error(ValueError("bad input")), "错误：bad input")

    def test_format_log_path(self):
        self.assertEqual(format_log_path(Path("logs"), "run1"), "诊断日志：logs/run1.jsonl")
        self.assertIsNone(format_log_path(None, "run1"))
        self.assertIsNone(format_log_path(Path("logs"), None))

    def test_format_result_deduplicates_stream(self):
        self.assertEqual(format_result("", "done"), "done")
        self.assertEqual(format_result("你好", "你好"), "")
        self.assertEqual(format_result("草稿", "定稿"), "\n[最终结果]\n定稿")
        self.assertEqual(format_result("", None), "")
        self.assertEqual(format_result("草稿", None), "\n[最终结果]\n")

    def test_format_human_request(self):
        request = HumanRequest("q1", "clarify", "选择目录？", {"choices": ["a", "b"]})
        self.assertEqual(
            format_human_request(request),
            '\n[clarify] 选择目录？\n{\n  "choices": [\n    "a",\n    "b"\n  ]\n}',
        )
        self.assertEqual(
            format_human_request(HumanRequest("q2", "clarify", "继续？")),
            "\n[clarify] 继续？",
        )
        self.assertEqual(
            format_human_request(request, as_json=True),
            '{\n  "id": "q1",\n  "kind": "clarify",\n  "prompt": "选择目录？",\n'
            '  "details": {\n    "choices": [\n      "a",\n      "b"\n    ]\n  }\n}',
        )
        self.assertEqual(request.details, {"choices": ["a", "b"]})


if __name__ == "__main__":
    unittest.main()
