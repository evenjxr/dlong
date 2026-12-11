"""人工边界：工具审批、拒绝、成果审阅与中断后的结果核实。"""
import json
import unittest
from unittest.mock import Mock

from agent_support import FakeModel, fixed_router, tool_call

from dlong_agent import AgentConfig, ChatMessage, HumanReply, Session, SessionAgent, Tool, ToolRegistry


def answer(text):
    return ChatMessage("assistant", text)


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.session = Session()
        self.handler = Mock(return_value={"written": True})
        self.tools = ToolRegistry()
        self.tools.register(Tool("effect", "Side effect", {"type": "object"}, self.handler))
        self.config = AgentConfig(approval_required_tools={"effect"})

    def agent(self, responses, **options):
        model = FakeModel(responses)
        agent = SessionAgent(
            model, self.session, options.pop("config", self.config),
            tools=self.tools, router=fixed_router("single_tool"), **options,
        )
        return agent, model

    def test_approval_pauses_before_effect_and_runs_once(self):
        agent, _ = self.agent([tool_call("c1", "effect"), answer("done")])
        result = agent.start("do it")
        self.assertEqual(result.status, "waiting_input")
        request = result.requests[0]
        self.assertEqual(request.kind, "approve")
        self.assertEqual(request.details["tool"], "effect")
        self.assertIn("identity", request.details)
        self.handler.assert_not_called()
        final = agent.resume(result.run_id, [HumanReply(request.id, approved=True)])
        self.assertEqual((final.status, final.output), ("completed", "done"))
        self.handler.assert_called_once()

    def test_denial_executes_nothing_and_reports_failure(self):
        agent, _ = self.agent([tool_call("c1", "effect"), answer("done")])
        result = agent.start("do it")
        final = agent.resume(result.run_id, [HumanReply(result.requests[0].id, approved=False)])
        self.assertEqual(final.output, "done")
        self.handler.assert_not_called()
        tool_messages = [
            r["payload"]
            for r in self.session.records()
            if r["payload"].get("role") == "tool"
        ]
        self.assertEqual(json.loads(tool_messages[0]["content"])["error"], "user denied tool call")

    def test_review_reject_then_revise_then_approve(self):
        agent, _ = self.agent(
            [answer("draft"), answer("revised")],
            config=AgentConfig(review_before_completion=True),
        )
        first = agent.start("write")
        self.assertEqual(first.status, "waiting_input")
        self.assertEqual(first.requests[0].kind, "review")
        self.assertEqual(first.requests[0].details["output"], "draft")
        second = agent.resume(
            first.run_id, [HumanReply(first.requests[0].id, approved=False, text="add tests")]
        )
        self.assertEqual(second.status, "waiting_input")
        final = agent.resume(second.run_id, [HumanReply(second.requests[0].id, approved=True)])
        self.assertEqual((final.status, final.output), ("completed", "revised"))

    def test_review_rejection_without_feedback_fails(self):
        agent, _ = self.agent(
            [answer("draft")],
            config=AgentConfig(review_before_completion=True),
        )
        first = agent.start("write")
        final = agent.resume(first.run_id, [HumanReply(first.requests[0].id, approved=False)])
        self.assertEqual(final.status, "failed")

    def test_unknown_result_after_crash_never_replays(self):
        agent, _ = self.agent([tool_call("c1", "effect"), answer("done")])
        result = agent.start("do it")
        # 模拟崩溃窗口：执行意图已落盘、结果未写回、执行未完成。
        self.session.append_event(
            "tool_started", {"call_id": "c1", "tool": "effect", "arguments": {}}
        )
        approved = agent.resume(result.run_id, [HumanReply(result.requests[0].id, approved=True)])
        self.assertEqual(approved.status, "waiting_input")
        verify = approved.requests[0]
        self.assertEqual(verify.kind, "review")
        self.assertTrue(verify.details.get("result_unknown"))
        self.handler.assert_not_called()
        final = agent.resume(approved.run_id, [HumanReply(verify.id, text="the file was written")])
        self.assertEqual((final.status, final.output), ("completed", "done"))
        # 核实结论注入工具消息；副作用从未被重放。
        self.handler.assert_not_called()
        tool_messages = [
            r["payload"] for r in self.session.records() if r["payload"].get("role") == "tool"
        ]
        self.assertIn("the file was written", tool_messages[0]["content"])


if __name__ == "__main__":
    unittest.main()
