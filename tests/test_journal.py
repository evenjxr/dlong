"""诊断日志：失败原因落盘、恢复时追加续写。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from agent_support import fixed_router

from dlong_agent import ChatMessage, Session, SessionAgent, SessionConfig
from dlong_agent.agent.diagnostics import RunJournal
from dlong_agent.utils.errors import ModelRequestError


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.logs = Path(self.directory.name) / "logs"
        self.session = Session(
            SessionConfig(workspace=Path(self.directory.name), log_dir=self.logs)
        )

    def agent(self, model):
        return SessionAgent(model, self.session, router=fixed_router("direct_chat"))

    def test_model_failure_is_logged_to_run_file(self):
        model = Mock()
        model.model = "test"
        model.api = "responses"
        model._api_key = "sk-test"
        model.complete.side_effect = ModelRequestError("gateway 401", retryable=False)
        agent = self.agent(model)
        with self.assertRaises(ModelRequestError):
            agent.run("hello")
        files = list(self.logs.glob("*.jsonl"))
        self.assertEqual(len(files), 1)
        rows = [json.loads(line) for line in files[0].read_text().splitlines()]
        events = [row["event"] for row in rows]
        self.assertIn("request_begin", events)
        self.assertIn("request_failure", events)
        failure = next(r for r in rows if r["event"] == "request_failure")
        self.assertEqual(failure["stage"], "model")

    def test_same_run_resume_appends_to_same_file(self):
        path = self.logs / "run1.jsonl"
        first = RunJournal(self.logs, "run1")
        first.record("task_start")
        first.close()
        second = RunJournal(self.logs, "run1")   # 恢复场景：追加续写
        second.record("checkpoint")
        second.close()
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([r["event"] for r in rows], ["task_start", "checkpoint"])

    def test_no_log_dir_means_no_file(self):
        session = Session(SessionConfig(workspace=Path(self.directory.name)))
        model = Mock()
        model.model = "test"
        model.api = "responses"
        model._api_key = "sk-test"
        model.complete.side_effect = ModelRequestError("boom", retryable=False)
        agent = SessionAgent(model, session, router=fixed_router("direct_chat"))
        with self.assertRaises(ModelRequestError):
            agent.run("hello")
        self.assertEqual(list(Path(self.directory.name).rglob("*.jsonl")), [])


if __name__ == "__main__":
    unittest.main()
