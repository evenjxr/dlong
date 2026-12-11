"""SessionAgent 核心流程：路由、执行循环、记录归档与预算。"""
import json
import unittest
from unittest.mock import Mock

from agent_support import FakeModel, fixed_router, tool_call

from dlong_agent import (
    AgentConfig, ChatMessage, HumanReply, RunPaused, Session,
    SessionAgent, Tool, ToolRegistry,
)
from dlong_agent.utils.errors import AgentError


def answer(text):
    return ChatMessage("assistant", text)


class KernelTests(unittest.TestCase):
    def setUp(self):
        self.session = Session()

    def agent(self, responses, *, config=None, tools=None, router=None):
        model = FakeModel(responses)
        agent = SessionAgent(
            model, self.session, config,
            tools=tools,
        )
        return agent, model

    def test_direct_chat_answer_and_records(self):
        agent, model = self.agent([answer("ok")])
        result = agent.start("hello")
        self.assertEqual((result.status, result.output), ("completed", "ok"))
        messages = [r["payload"] for r in self.session.records() if r["kind"] == "message"]
        self.assertEqual(
            [(m["role"], m["content"]) for m in messages],
            [("user", "hello"), ("assistant", "ok")],
        )
        self.assertEqual(model.calls[0]["tools"], [])

    def test_tool_round_then_final_answer(self):
        handler = Mock(return_value={"done": True})
        tools = ToolRegistry()
        tools.register(Tool("effect", "Side effect", {"type": "object"}, handler))
        agent, model = self.agent(
            [tool_call("c1", "effect"), answer("finished")],
            tools=tools,
            router=fixed_router("single_tool"),
        )
        result = agent.start("do it")
        self.assertEqual((result.status, result.output), ("completed", "finished"))
        handler.assert_called_once()
        kinds = [r["kind"] for r in self.session.records()]
        self.assertIn("tool_started", kinds)
        tool_messages = [
            r["payload"] for r in self.session.records() if r["payload"].get("role") == "tool"
        ]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn("done", str(model.calls[1]["messages"]))

    def test_conversation_memory_across_runs(self):
        agent, model = self.agent([answer("one"), answer("two")])
        self.assertEqual(agent.run("first"), "one")
        self.assertEqual(agent.run("second"), "two")
        messages = model.calls[1]["messages"]
        contents = [m.content for m in messages if m.content]
        self.assertTrue(any("first" in c for c in contents))
        self.assertTrue(any("one" in c for c in contents))

    def test_turn_budget_forces_partial_delivery(self):
        handler = Mock(return_value={"ok": True})
        tools = ToolRegistry()
        tools.register(Tool("effect", "Effect", {"type": "object"}, handler))
        agent, model = self.agent(
            [tool_call("c1", "effect"), answer("partial")],
            config=AgentConfig(max_turns=1),
            tools=tools,
            router=fixed_router("single_tool"),
        )
        result = agent.start("task")
        self.assertEqual(result.output, "partial")
        # 策略指令在尾部（易变区），不在缓存稳定头。
        self.assertIn("PARTIAL", model.calls[1]["messages"][-1].content)

    def test_run_convenience_raises_pause(self):
        router = Mock()
        router.decide.return_value = RouteDecision("clarify")
        agent, _ = self.agent([answer("which?")])
        with self.assertRaises(RunPaused):
            agent.run("read")
        self.assertEqual(self.session.run_state.status, "waiting_input")


PLAN = {
    "steps": [
        {"id": "1", "goal": "read config", "status": "pending"},
        {"id": "2", "goal": "write report", "status": "pending"},
    ]
}
PLAN_TEXT = json.dumps(PLAN)


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.session = Session()

    def test_plan_created_via_structured_call(self):
        model = FakeModel([ChatMessage("assistant", PLAN_TEXT), answer("done")])
        agent = SessionAgent(model, self.session)
        result = agent.start("do work")
        self.assertEqual(result.output, "done")
        self.assertEqual([s["id"] for s in self.session.run_state.plan], ["1", "2"])
        # 计划内容归档为 assistant 消息（模型在窗口内可见）。
        contents = [
            r["payload"].get("content")
            for r in self.session.records()
            if r["kind"] == "message"
        ]
        self.assertTrue(any('"plan"' in (c or "") for c in contents))

    def test_update_plan_tool_updates_state_and_skips_budget(self):
        updated = {
            "steps": [
                {"id": "1", "goal": "read config", "status": "done"},
                {"id": "2", "goal": "write report", "status": "in_progress"},
            ]
        }
        model = FakeModel([
            ChatMessage("assistant", PLAN_TEXT),
            tool_call("c1", "update_plan", updated),
            answer("done"),
        ])
        agent = SessionAgent(model, self.session)
        result = agent.start("do work")
        self.assertEqual(result.output, "done")
        self.assertEqual(
            [s["status"] for s in self.session.run_state.plan], ["done", "in_progress"]
        )
        # update_plan 是簿记操作：不占工具预算。
        self.assertEqual(self.session.run_state.tool_calls, 0)
        tool_messages = [
            r["payload"] for r in self.session.records() if r["payload"].get("role") == "tool"
        ]
        self.assertEqual(json.loads(tool_messages[0]["content"])["ok"], True)

    def test_invalid_update_plan_rejected_without_touching_plan(self):
        bad = {"steps": [{"id": "1", "goal": "x", "status": "finished"}]}
        model = FakeModel([
            ChatMessage("assistant", PLAN_TEXT),
            tool_call("c1", "update_plan", bad),
            answer("done"),
        ])
        agent = SessionAgent(model, self.session)
        result = agent.start("do work")
        self.assertEqual(result.output, "done")
        self.assertEqual(
            [s["status"] for s in self.session.run_state.plan], ["pending", "pending"]
        )
        tool_messages = [
            r["payload"] for r in self.session.records() if r["payload"].get("role") == "tool"
        ]
        self.assertEqual(json.loads(tool_messages[0]["content"])["ok"], False)

    def test_planner_repairs_invalid_plan(self):
        model = FakeModel([
            ChatMessage("assistant", "not json"),
            ChatMessage("assistant", PLAN_TEXT),
            answer("done"),
        ])
        agent = SessionAgent(
            model, self.session,
            config=AgentConfig(max_plan_repairs=1),
            router=fixed_router("complex_plan"),
        )
        self.assertEqual(agent.run("task"), "done")
        structured = [c for c in model.calls if c["type"] == "structured"]
        self.assertEqual(len(structured), 2)

    def test_planner_invalid_without_repairs_raises(self):
        model = FakeModel([ChatMessage("assistant", "not json")])
        agent = SessionAgent(
            model, self.session,
            config=AgentConfig(max_plan_repairs=0),
            router=fixed_router("complex_plan"),
        )
        with self.assertRaisesRegex(AgentError, "invalid structured plan"):
            agent.run("task")


if __name__ == "__main__":
    unittest.main()
