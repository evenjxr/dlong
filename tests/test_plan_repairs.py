import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from dlong_agent.errors import AgentError, ModelRequestError
from dlong_agent.model import ChatMessage, LLMResponse
from dlong_agent.orchestration import Agent, AgentConfig, RouteDecision
from dlong_agent.tool import Tool, ToolRegistry


def answer(text):
    """构造助手文本消息。"""
    return LLMResponse(ChatMessage("assistant", text))


def plan(*, tools=(), dependencies=()):
    """构造计划响应。"""
    return answer(json.dumps({"steps": [{
        "id": "one", "goal": "PRIVATE_GOAL", "required_tool_group": list(tools),
        "depends_on": list(dependencies),
    }]}))


def tool_call():
    """构造工具调用载荷。"""
    return LLMResponse(ChatMessage("assistant", tool_calls=[{
        "id": "c1", "function": {"name": "effect", "arguments": "{}"},
    }]))


class PlanRepairTests(unittest.TestCase):
    """计划校验修复、预算与权限测试。"""
    def build(self, plans, *, config=None, responses=None):
        """测试辅助函数。"""
        provider = Mock(model="test", api="responses", _api_key=None)
        provider.complete_structured.side_effect = plans
        provider.complete.side_effect = responses or [answer("artifact"), answer("final")]
        router = Mock()
        router.decide.return_value = RouteDecision("complex_plan")
        tools = ToolRegistry()
        effect = Mock(return_value="effect happened")
        tools.register(Tool("effect", "effect", {}, effect))
        agent = Agent(provider, tools, config, router=router)
        agent.retry.delay = 0
        return agent, provider, effect

    def test_invalid_then_valid_feedback_private_and_no_premature_effects(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        invalid = plan(tools=["unavailable"])
        agent, provider, effect = self.build([], responses=[tool_call(), answer("artifact"), answer("final")])
        seen = []

        def planner(messages, **options):
            """返回计划响应的测试规划器。"""
            effect.assert_not_called()
            seen.append(messages)
            return invalid if len(seen) == 1 else plan(tools=["effect"])

        provider.complete_structured.side_effect = planner
        self.assertEqual(agent.run("task"), "final")
        feedback = json.loads(seen[1][-1].content)
        self.assertEqual(feedback["validation_error"], "plan requested unavailable tools")
        self.assertEqual(feedback["invalid_plan"], invalid.message.content)
        self.assertNotIn("validation_error", repr(agent.context.build()))
        self.assertNotIn("unavailable", repr(agent.context.build()))
        self.assertEqual(effect.call_count, 1)
        self.assertEqual(agent.state.turns, 4)
        self.assertEqual(agent.state.finalizations, 1)

    def test_repairs_cover_json_dependencies_and_planner_tool_calls(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        for invalid, reason in [
            (answer("not json"), "Expecting value"),
            (answer('{"steps": [], "steps": []}'), "duplicate JSON key"),
            (plan(dependencies=["later"]), "dependencies must precede"),
            (tool_call(), "planner attempted tools"),
        ]:
            with self.subTest(reason=reason):
                agent, provider, effect = self.build([invalid, plan()])
                self.assertEqual(agent.run("task"), "final")
                self.assertIn(reason, provider.complete_structured.call_args.args[0][-1].content)
                effect.assert_not_called()

    def test_invalid_exhaustion_and_zero_repairs_fail_closed(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        for repairs in (0, 1, 3):
            with self.subTest(repairs=repairs):
                agent, provider, effect = self.build(
                    [plan(tools=["unavailable"])] * (repairs + 1),
                    config=AgentConfig(max_plan_repairs=repairs),
                )
                with self.assertRaisesRegex(AgentError, "invalid structured plan"):
                    agent.run("task")
                self.assertEqual(provider.complete_structured.call_count, repairs + 1)
                self.assertEqual(agent.state.turns, repairs + 1)
                provider.complete.assert_not_called()
                effect.assert_not_called()
                self.assertEqual(agent.state.tool_calls, 0)
                self.assertEqual(agent.state.status, "failed")

    def test_global_turn_budget_prevents_repair(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        agent, provider, effect = self.build(
            [answer("invalid"), plan(tools=["effect"])],
            config=AgentConfig(max_turns=1, max_plan_repairs=5),
        )
        with self.assertRaisesRegex(AgentError, "invalid structured plan"):
            agent.run("task")
        self.assertEqual(provider.complete_structured.call_count, 1)
        self.assertEqual(agent.state.turns, 1)
        effect.assert_not_called()
        provider.complete.assert_not_called()

    def test_repair_can_consume_last_round_but_not_execute_tools(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        agent, provider, effect = self.build(
            [answer("invalid"), plan(tools=["effect"])],
            config=AgentConfig(max_turns=2), responses=[answer("partial")],
        )
        self.assertEqual(agent.run("task"), "partial")
        self.assertEqual(agent.state.turns, 2)
        self.assertEqual(agent.state.finalizations, 1)
        self.assertEqual(agent.state.status, "partial")
        self.assertEqual(provider.complete.call_args.args[1], [])
        effect.assert_not_called()

    def test_repair_does_not_relax_global_permissions(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        agent, provider, effect = self.build(
            [plan(tools=["effect"]), plan(tools=["effect"])],
            config=AgentConfig(allowed_tools=set()),
        )
        with self.assertRaisesRegex(AgentError, "invalid structured plan"):
            agent.run("task")
        for call in provider.complete_structured.call_args_list:
            self.assertEqual(next(json.loads(message.content)["available_tools"] for message in call.args[0] if message.content and message.content.startswith("{\"task\":")), [])
        effect.assert_not_called()
        provider.complete.assert_not_called()

    def test_transient_request_retry_is_not_a_plan_repair(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        agent, provider, effect = self.build([
            ModelRequestError("transient", retryable=True), answer("bad"), plan(),
        ])
        self.assertEqual(agent.run("task"), "final")
        self.assertEqual(provider.complete_structured.call_count, 3)
        self.assertEqual(agent.state.turns, 3)  # Two planning rounds and one step.
        effect.assert_not_called()

    def test_validation_feedback_not_in_metadata_logs(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        with tempfile.TemporaryDirectory() as directory:
            agent, _, _ = self.build(
                [plan(tools=["PRIVATE_TOOL"]), plan()],
                config=AgentConfig(log_dir=Path(directory)),
            )
            agent.run("PRIVATE_TASK")
            content = next(Path(directory).glob("*.jsonl")).read_text()
            for private in ("PRIVATE_TOOL", "PRIVATE_TASK", "PRIVATE_GOAL", "invalid_plan"):
                self.assertNotIn(private, content)
            records = [json.loads(line) for line in content.splitlines()]
            self.assertEqual([r["valid"] for r in records if r["event"] == "plan_validation"], [False, True])

    def test_invalid_repair_configuration(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        for value in (-1, 1.5, True, "1", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "max_plan_repairs"):
                Agent(Mock(), ToolRegistry(), AgentConfig(max_plan_repairs=value))
