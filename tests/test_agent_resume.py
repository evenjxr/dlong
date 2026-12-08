"""会话上下文迁移与人工边界的回归测试。"""
import json
from pathlib import Path
import tempfile
import threading
import unittest

from dlong_agent.errors import AgentError
from dlong_agent.model import ChatMessage, LLMResponse
from dlong_agent.orchestration import (
    Agent, AgentConfig, HumanReply, RouteDecision, RunPaused,
)
from dlong_agent.tool import Tool, ToolRegistry


def tool_call(call_id="write", name="effect"):
    return ChatMessage("assistant", tool_calls=[{
        "id": call_id, "type": "function",
        "function": {"name": name, "arguments": "{}"},
    }])


class Provider:
    """分别记录执行模型与规划模型调用次数。"""
    def __init__(self, answers, plans=()):
        self.answers = iter(answers)
        self.plans = iter(plans)
        self.calls = []
        self.planner_calls = []

    def complete(self, messages, tools=None, **options):
        self.calls.append((messages, tools, options))
        return LLMResponse(next(self.answers))

    def complete_structured(self, messages, *, schema, name):
        self.planner_calls.append((messages, schema, name))
        return LLMResponse(ChatMessage("assistant", json.dumps(next(self.plans))))


class Router:
    """返回预设意图，同时保留绑定的会话。"""
    def __init__(self, *routes):
        self.routes = iter(routes)
        self.calls = []

    def decide(self, user_input, context):
        self.calls.append((user_input, context))
        return RouteDecision(next(self.routes))


class AgentResumeTests(unittest.TestCase):
    def tools(self, effects):
        registry = ToolRegistry()
        registry.register(Tool("effect", "Side effect", {"type": "object"},
                               lambda context, arguments: effects.append("ran") or {"ok": True}))
        return registry

    def test_conversation_is_shared_and_current_input_archived_once(self):
        provider = Provider([ChatMessage("assistant", "one"), ChatMessage("assistant", "two")])
        router = Router("direct_chat", "direct_chat")
        agent = Agent(provider, ToolRegistry(), router=router)
        self.assertEqual(agent.run("first"), "one")
        self.assertEqual(agent.run("second"), "two")
        self.assertIs(router.calls[0][1], router.calls[1][1])
        users = [record["payload"]["content"] for record in agent.context.records()
                 if record["payload"].get("role") == "user"]
        self.assertEqual(users, ["first", "second"])
        run_ids = {record["run_id"] for record in agent.context.records()}
        self.assertEqual(len(run_ids), 2)

    def test_clarify_waits_then_reroutes_without_reasking(self):
        provider = Provider([ChatMessage("assistant", "Which file?"), ChatMessage("assistant", "Understood")])
        router = Router("clarify", "direct_chat")
        agent = Agent(provider, ToolRegistry(), router=router)
        waiting = agent.start("Read the file")
        self.assertEqual(waiting.status, "waiting_input")
        self.assertEqual(waiting.requests[0].kind, "clarify")
        self.assertEqual(agent.resume(waiting.run_id, []).requests, waiting.requests)
        result = agent.resume(waiting.run_id, [HumanReply(waiting.requests[0].id, text="README.md")])
        self.assertEqual((result.status, result.output), ("completed", "Understood"))
        self.assertEqual(len(provider.calls), 2)
        users = [record["payload"].get("content") for record in agent.context.records()
                 if record["payload"].get("role") == "user"]
        self.assertEqual(users, ["Read the file", "README.md"])

    def test_approval_pauses_before_effect_and_runs_exactly_once(self):
        effects = []
        provider = Provider([tool_call(), ChatMessage("assistant", "done")])
        agent = Agent(provider, self.tools(effects), AgentConfig(approval_required_tools={"effect"}))
        waiting = agent.start("do it")
        self.assertEqual(waiting.status, "waiting_input")
        self.assertEqual(effects, [])
        result = agent.resume(waiting.run_id, [HumanReply(waiting.requests[0].id, approved=True)])
        self.assertEqual(result.output, "done")
        self.assertEqual(effects, ["ran"])
        self.assertEqual(len(provider.calls), 2)
        with self.assertRaises(AgentError):
            agent.resume(waiting.run_id, [HumanReply(waiting.requests[0].id, approved=True)])
        self.assertEqual(effects, ["ran"])

    def test_run_convenience_raises_pause(self):
        provider = Provider([ChatMessage("assistant", "Which file?")])
        agent = Agent(provider, ToolRegistry(), router=Router("clarify"))
        with self.assertRaises(RunPaused):
            agent.run("Read it")
        self.assertEqual(agent.state.status, "waiting_input")

    def test_review_modify_then_approve_and_stop(self):
        provider = Provider([ChatMessage("assistant", "draft"), ChatMessage("assistant", "revised")])
        agent = Agent(provider, ToolRegistry(), AgentConfig(review_before_completion=True))
        waiting = agent.start("write an answer")
        modified = agent.resume(waiting.run_id, [HumanReply(waiting.requests[0].id, approved=False, text="Be more concise")])
        self.assertEqual(modified.status, "waiting_input")
        self.assertEqual(modified.requests[0].details["output"], "revised")
        self.assertEqual(len(provider.calls), 2)
        self.assertEqual(provider.calls[-1][1], [])
        accepted = agent.resume(waiting.run_id, [HumanReply(modified.requests[0].id, approved=True)])
        self.assertEqual((accepted.status, accepted.output), ("completed", "revised"))
        self.assertEqual(len(provider.calls), 2)
        second = Agent(Provider([ChatMessage("assistant", "draft")]), ToolRegistry(),
                       AgentConfig(review_before_completion=True))
        waiting = second.start("write")
        rejected = second.resume(waiting.run_id, [HumanReply(waiting.requests[0].id, text="stop")])
        self.assertEqual(rejected.status, "failed")

    def test_plan_restart_restores_completed_and_pending_step(self):
        effects = []
        plan = {"steps": [
            {"id": "first", "goal": "reason", "required_tool_group": [], "depends_on": []},
            {"id": "second", "goal": "effect", "required_tool_group": ["effect"], "depends_on": ["first"]},
        ]}
        with tempfile.TemporaryDirectory() as directory:
            config = AgentConfig(workspace=Path(directory), session_db=Path(directory) / "session.sqlite3",
                                 approval_required_tools={"effect"}, max_turns=8)
            first_provider = Provider([ChatMessage("assistant", "artifact one"), tool_call()], [plan])
            first = Agent(first_provider, self.tools(effects), config, router=Router("complex_plan"))
            waiting = first.start("do both steps")
            self.assertEqual(waiting.status, "waiting_input")
            self.assertEqual(len(first_provider.planner_calls), 1)
            self.assertEqual(effects, [])
            second_provider = Provider([ChatMessage("assistant", "artifact two"), ChatMessage("assistant", "final")])
            second = Agent(second_provider, self.tools(effects), config, router=Router())
            self.assertEqual(second.resume(waiting.run_id, []).status, "waiting_input")
            result = second.resume(waiting.run_id, [HumanReply(waiting.requests[0].id, approved=True)])
            self.assertEqual((result.status, result.output), ("completed", "final"))
            self.assertEqual(effects, ["ran"])
            self.assertEqual(len(second_provider.planner_calls), 0)
            self.assertEqual(len(second_provider.calls), 2)
            self.assertEqual([step.status for step in second.plan.steps], ["done", "done"])


if __name__ == "__main__":
    unittest.main()
