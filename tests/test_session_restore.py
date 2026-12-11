"""会话持久化与恢复：无上下文快照、记录重建与恢复期压缩。"""
import tempfile
import unittest
from pathlib import Path

from agent_support import FakeModel, fixed_router

from dlong_agent import ChatMessage, Session, SessionAgent, SessionConfig, SessionStore
from dlong_agent.agent.context import Context


def answer(text):
    return ChatMessage("assistant", text)


class SessionRestoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.db = self.root / "sessions.sqlite3"

    def config(self, **options):
        return SessionConfig(workspace=self.root, session_db=self.db, **options)

    def test_snapshot_persists_run_but_not_context(self):
        session = Session(self.config())
        agent = SessionAgent(FakeModel([answer("ok")]), session, router=fixed_router())
        self.assertEqual(agent.run("hello"), "ok")
        store = SessionStore(self.db)
        snapshot = store.load(session.session_id)
        self.assertNotIn("context", snapshot)
        self.assertEqual(snapshot["run_state"]["status"], "completed")
        self.assertEqual(snapshot["run_state"]["output"], "ok")
        kinds = [r["kind"] for r in store.records(session.session_id)]
        self.assertEqual(kinds.count("message"), 2)

    def test_load_rebuilds_history_from_records(self):
        session = Session(self.config())
        agent = SessionAgent(FakeModel([answer("ok")]), session, router=fixed_router())
        agent.run("hello")
        loaded = Session.load(self.config(), session.session_id)
        context = Context(loaded)
        messages = context.messages()
        self.assertEqual(
            [(m.role, m.content) for m in messages],
            [("user", "hello"), ("assistant", "ok")],
        )

    def test_conversation_continues_after_restart(self):
        session = Session(self.config())
        first = SessionAgent(FakeModel([answer("one")]), session, router=fixed_router())
        first.run("first question")
        loaded = Session.load(self.config(), session.session_id)
        model = FakeModel([answer("second answer")])
        second = SessionAgent(model, loaded, router=fixed_router())
        self.assertEqual(second.run("second question"), "second answer")
        messages = model.calls[0]["messages"]
        contents = [m.content for m in messages if m.content]
        self.assertTrue(any("first question" in c for c in contents))
        self.assertTrue(any("one" in c for c in contents))

    def test_window_summarizes_older_history_before_model_call(self):
        # 窗口=4：7 条消息中最早的 3 条实时摘要，最近 4 条原样传给模型。
        config = self.config(max_context_messages=4)
        session = Session(config)
        for index in range(3):
            session.append(ChatMessage("user", f"question {index} " + "x" * 300))
            session.append(ChatMessage("assistant", f"answer {index} " + "y" * 300))
        model = FakeModel([answer("SUMMARY NOTES"), answer("final")])
        agent = SessionAgent(model, session, router=fixed_router())
        self.assertEqual(agent.run("new task"), "final")
        self.assertIn("Summarize", model.calls[0]["messages"][0].content)
        main_messages = model.calls[1]["messages"]
        contents = [m.content for m in main_messages if m.content]
        self.assertTrue(any("Previous conversation summary" in c for c in contents))
        self.assertTrue(any("SUMMARY NOTES" in c for c in contents))
        self.assertTrue(any("new task" in c for c in contents))
        self.assertTrue(any("answer 2" in c for c in contents))
        self.assertFalse(any("question 0" in c for c in contents))
        # summary 只存内存，绝不写入记录。
        self.assertEqual(agent.context.summary, "SUMMARY NOTES")
        kinds = [r["kind"] for r in session.records()]
        self.assertNotIn("summary", kinds)

    def test_small_history_needs_no_summary(self):
        session = Session(self.config(input_token_budget=400))
        session.append(ChatMessage("user", "hi"))
        model = FakeModel([answer("ok")])
        agent = SessionAgent(model, session, router=fixed_router())
        agent.run("again")
        self.assertEqual(len(model.calls), 1)
        self.assertIsNone(agent.context.summary)


if __name__ == "__main__":
    unittest.main()
