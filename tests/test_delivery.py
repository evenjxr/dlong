"""测试不同路由下公开文本的流式交付，以及私有规划和工具结果的隐藏。"""
import json
import unittest
from unittest.mock import Mock

from dlong_agent.errors import AgentError, ModelRequestError
from dlong_agent.model import ChatMessage, LLMResponse
from dlong_agent.orchestration import Agent, AgentConfig, RouteDecision
from dlong_agent.tool import Tool, ToolRegistry


def answer(text):
    """辅助构造或执行answer所需的测试输入。"""
    return LLMResponse(ChatMessage("assistant", text))


def tool_call():
    """辅助构造或执行tool_call所需的测试输入。"""
    return LLMResponse(ChatMessage("assistant", "PRIVATE_TOOL_DECISION", tool_calls=[{
        "id": "c1", "function": {"name": "effect", "arguments": "{}"},
    }]))


class DeliveryTests(unittest.TestCase):
    """测试类：覆盖DeliveryTests相关行为。"""
    def build(self, route, responses, *, config=None, emit=True):
        """辅助构造或执行build所需的测试输入。"""
        provider = Mock()
        provider.complete_structured.return_value = answer(json.dumps({"steps": [{
            "id": "one", "goal": "PRIVATE_PLAN", "required_tool_group": ["effect"], "depends_on": [],
        }]}))
        pending = iter(responses)

        def complete(messages, tools, **options):
            """辅助构造或执行complete所需的测试输入。"""
            response = next(pending)
            # Deliberately emit whenever a callback is supplied, even if stream=False:
            # orchestration must never hand private completions a public callback.
            if emit and options.get("on_delta") and response.message.content:
                content = response.message.content
                middle = len(content) // 2
                options["on_delta"](content[:middle])
                options["on_delta"](content[middle:])
            return response

        provider.complete.side_effect = complete
        router = Mock()
        router.decide.return_value = RouteDecision(route)
        tools = ToolRegistry()
        tools.register(Tool("effect", "effect", {}, Mock(return_value="PRIVATE_TOOL_RESULT")))
        deltas = []
        agent = Agent(provider, tools, config, router=router, on_delta=deltas.append)
        agent.retry.delay = 0
        return agent, provider, deltas

    def test_direct_and_clarify_stream_public_text_once(self):
        """验证直接、并、clarify、流式、公开、文本、一次：断言返回值、状态和关键调用参数符合预期。"""
        for route in ("direct_chat", "clarify"):
            with self.subTest(route=route):
                agent, provider, deltas = self.build(route, [answer("public answer")])
                result = agent.start("task")
                self.assertEqual(result.status, "waiting_input" if route == "clarify" else "completed")
                self.assertEqual(result.requests[0].prompt if result.requests else result.output, "public answer")
                if route == "clarify":
                    self.assertEqual(deltas, [])
                    self.assertFalse(provider.complete.call_args.kwargs["stream"])
                else:
                    self.assertEqual("".join(deltas), "public answer")
                    self.assertEqual(len(deltas), 2)
                    self.assertTrue(provider.complete.call_args.kwargs["stream"])
                self.assertEqual(provider.complete.call_args.args[1], [])

    def test_single_tool_streams_only_final_synthesis(self):
        """验证单个、工具、streams、仅、final、综合：断言返回值、状态和关键调用参数符合预期。"""
        agent, provider, deltas = self.build("single_tool", [tool_call(), answer("public final")])
        self.assertEqual(agent.run("task"), "public final")
        self.assertEqual("".join(deltas), "public final")
        execution, final = provider.complete.call_args_list
        self.assertFalse(execution.kwargs["stream"])
        self.assertIsNone(execution.kwargs["on_delta"])
        self.assertTrue(final.kwargs["stream"])
        self.assertEqual(final.args[1], [])

    def test_complex_hides_planner_step_text_and_tools(self):
        """验证complex、隐藏、规划器、步骤、文本、并、工具：断言返回值、状态和关键调用参数符合预期。"""
        agent, provider, deltas = self.build("complex_plan", [
            tool_call(), answer("PRIVATE_STEP_ARTIFACT"), answer("public final"),
        ])
        self.assertEqual(agent.run("task"), "public final")
        self.assertEqual("".join(deltas), "public final")
        for execution in provider.complete.call_args_list[:-1]:
            self.assertIsNone(execution.kwargs["on_delta"])
            self.assertFalse(execution.kwargs["stream"])
        final = provider.complete.call_args_list[-1]
        self.assertTrue(final.kwargs["stream"])
        self.assertIsNotNone(final.kwargs["on_delta"])
        self.assertEqual(final.args[1], [])

    def test_complex_partial_before_step_streams_final(self):
        """验证complex、部分、之前、步骤、streams、final：断言返回值、状态和关键调用参数符合预期。"""
        agent, provider, deltas = self.build(
            "complex_plan", [answer("public partial")], config=AgentConfig(max_turns=1),
        )
        self.assertEqual(agent.run("task"), "public partial")
        self.assertEqual("".join(deltas), "public partial")
        self.assertEqual(len(deltas), 2)
        self.assertTrue(provider.complete.call_args.kwargs["stream"])
        self.assertEqual(agent.state.status, "partial")

    def test_complex_partial_step_delivered_after_private_finalization_once(self):
        """验证complex、部分、步骤、delivered、之后、private、最终化、一次：断言返回值、状态和关键调用参数符合预期。"""
        agent, provider, deltas = self.build(
            "complex_plan", [tool_call(), answer("public partial")], config=AgentConfig(max_turns=2),
        )
        self.assertEqual(agent.run("task"), "public partial")
        self.assertEqual(deltas, ["public partial"])
        for execution in provider.complete.call_args_list:
            self.assertIsNone(execution.kwargs["on_delta"])
        self.assertEqual(agent.state.finalizations, 1)
        self.assertEqual(agent.state.turns, 2)
        self.assertEqual(agent.state.status, "partial")

    def test_nonstream_provider_and_no_tool_decision_fallback_once(self):
        """验证nonstream、提供商、并、无、工具、decision、fallback、一次：断言返回值、状态和关键调用参数符合预期。"""
        for route in ("direct_chat", "clarify", "single_tool"):
            with self.subTest(route=route):
                agent, _, deltas = self.build(route, [answer("public answer")], emit=False)
                result = agent.start("task")
                self.assertEqual(result.status, "waiting_input" if route == "clarify" else "completed")
                self.assertEqual(result.requests[0].prompt if result.requests else result.output, "public answer")
                if route != "clarify":
                    self.assertEqual(deltas, ["public answer"])

    def test_partial_stream_failure_never_retries_or_fallback_duplicates(self):
        """验证部分、流式、失败、never、retries、or、fallback、duplicates：断言返回值、状态和关键调用参数符合预期。"""
        agent, provider, deltas = self.build("direct_chat", [])

        def broken(messages, tools, **options):
            """辅助构造或执行broken所需的测试输入。"""
            options["on_delta"]("partial")
            raise ModelRequestError("broken", retryable=True)

        provider.complete.side_effect = broken
        with self.assertRaises(ModelRequestError):
            agent.run("task")
        self.assertEqual(provider.complete.call_count, 1)
        self.assertEqual(deltas, ["partial"])
        self.assertEqual(agent.state.status, "failed")

    def test_failure_before_stream_can_retry(self):
        """验证失败、之前、流式、can、重试：断言返回值、状态和关键调用参数符合预期。"""
        agent, provider, deltas = self.build("direct_chat", [answer("public answer")])
        successful = provider.complete.side_effect
        requests = []

        def transient(messages, tools, **options):
            """辅助构造或执行transient所需的测试输入。"""
            requests.append(options)
            if len(requests) == 1:
                raise ModelRequestError("transient", retryable=True)
            return successful(messages, tools, **options)

        provider.complete.side_effect = transient
        self.assertEqual(agent.run("task"), "public answer")
        self.assertEqual(provider.complete.call_count, 2)
        self.assertEqual("".join(deltas), "public answer")

    def test_cancelled_result_is_not_delivered_by_buffered_fallback(self):
        """验证cancelled、result、is、not、delivered、by、buffered、fallback：断言返回值、状态和关键调用参数符合预期。"""
        agent, provider, deltas = self.build("single_tool", [answer("public")], emit=False)
        cancelled = False
        complete = provider.complete.side_effect

        def cancel_after_reply(*args, **kwargs):
            """辅助构造或执行cancel_after_reply所需的测试输入。"""
            nonlocal cancelled
            result = complete(*args, **kwargs)
            cancelled = True
            return result

        provider.complete.side_effect = cancel_after_reply
        agent.cancelled = lambda: cancelled
        with self.assertRaisesRegex(AgentError, "task cancelled"):
            agent.run("task")
        self.assertEqual(deltas, [])
