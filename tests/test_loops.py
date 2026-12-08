import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

from dlong_agent.errors import AgentError, ModelRequestError
from dlong_agent.model import ChatMessage, LLMResponse, ScriptedProvider
from dlong_agent.orchestration import (
    Agent,
    AgentConfig,
    AgentLoop,
    ContextView,
    ConversationContext,
    IntentStrategy,
    RouteDecision,
    RunContext,
    StrategyRegistry,
    ToolExecutor,
    ToolPolicy,
    ToolsLoop,
    ToolsetPolicy,
)
from dlong_agent.orchestration.runtime.human import HumanReply
from dlong_agent.orchestration.runtime.retry import RetryPolicy
from dlong_agent.tool import Tool, ToolContext, ToolRegistry


def tool_call(name="effect", call_id="c"):
    """构造工具调用载荷。"""
    return {"id": call_id, "function": {"name": name, "arguments": "{}"}}


def answer(text="done"):
    """构造助手文本消息。"""
    return ChatMessage("assistant", text)


class LoopTests(unittest.TestCase):
    """循环运行时与策略行为测试。"""
    def runtime(self, responses=(), *, toolset=None, allowed=None):
        """创建带工具、策略、记忆和重试器的运行时。"""
        tools = ToolRegistry()
        self.effect = Mock(return_value="result")
        tools.register(Tool("effect", "Effect", {}, self.effect))
        policy = ToolPolicy(allowed)
        return RunContext(
            provider=ScriptedProvider(responses),
            tools=tools,
            executor=ToolExecutor(tools, ToolContext(Path.cwd()), policy),
            context=ConversationContext("base"),
            retry=RetryPolicy(0),
            toolset=(toolset or ToolsetPolicy()).resolve(policy),
        )

    def test_step_runtime_shares_audit_state_and_preserves_restrictions(self):
        runtime = self.runtime(toolset=ToolsetPolicy(max_environment_calls=1))
        context = runtime.context.fork("step:isolated", task="isolated step", dependencies={})
        child = runtime.fork_step(context, {"effect", "not_registered"})
        self.assertIs(child.state, runtime.state)
        self.assertIs(child.plan, runtime.plan)
        self.assertIs(child.context, context)
        self.assertIsNot(child.context, runtime.context)
        child.reserve_turn()
        child.reserve_tool("effect")
        child.reserve_finalization()
        self.assertEqual(runtime.state.turns, 1)
        self.assertEqual(runtime.state.tool_calls, 1)
        self.assertEqual(runtime.state.finalizations, 1)
        self.assertEqual(child.toolset.max_environment_calls, 1)
        with self.assertRaisesRegex(AgentError, "environment tool call budget"):
            child.check_tool_budget()
        with self.assertRaisesRegex(AgentError, "already used"):
            runtime.reserve_finalization()
        self.assertEqual(runtime.context.build(view=ContextView(blocks=()))[0].content, "base")

    def test_runtime_checks_both_tool_budgets_without_spending_calls(self):
        for intent_limit, global_limit in [(0, 10), (10, 0)]:
            with self.subTest(intent_limit=intent_limit, global_limit=global_limit):
                runtime = self.runtime(
                    toolset=ToolsetPolicy(max_environment_calls=intent_limit)
                )
                runtime.max_tool_calls = global_limit
                with self.assertRaises(AgentError):
                    runtime.reserve_tool("effect")
                self.assertFalse(runtime.check_tool_budget(allow_partial=True))
                self.assertTrue(runtime.partial)
                self.assertEqual(runtime.state.tool_calls, 0)
                self.assertEqual(runtime.environment_calls, 0)
                self.effect.assert_not_called()

    def test_agent_loop_direct_use_without_facade(self):
        runtime = self.runtime([
            ChatMessage("assistant", tool_calls=[tool_call()]), answer(),
        ])
        self.assertEqual(AgentLoop().run(runtime, "task"), "done")
        self.assertEqual(runtime.state.turns, 2)
        self.assertEqual(runtime.state.tool_calls, 1)
        self.effect.assert_called_once()
        self.assertEqual(runtime.state.status, "running")  # Lifecycle belongs to facade.

    def test_tools_loop_serial_outcomes_and_budget_direct_use(self):
        runtime = self.runtime(toolset=ToolsetPolicy(max_environment_calls=1))
        loop = ToolsLoop()
        outcomes = loop.run(runtime, [tool_call()])
        self.assertTrue(outcomes[0].ok)
        self.assertEqual(runtime.context.build(view=ContextView(blocks=()))[-1].tool_call_id, "c")
        with self.assertRaisesRegex(AgentError, "environment tool call budget"):
            loop.run(runtime, [tool_call(call_id="next")])
        self.effect.assert_called_once()

    def test_unknown_tool_is_environment_permission_and_budget_checked(self):
        runtime = self.runtime(
            toolset=ToolsetPolicy(max_environment_calls=1), allowed=set()
        )
        call = tool_call("update_plan")
        call["function"]["arguments"] = json.dumps({
            "steps": [{"id": "1", "title": "reason", "status": "done", "evidence": "reasoned"}]
        })
        outcome = ToolsLoop().run(runtime, [call])[0]
        self.assertFalse(outcome.ok)
        self.assertEqual(runtime.environment_calls, 1)
        self.assertEqual(runtime.state.tool_calls, 1)
        self.assertFalse(runtime.plan.complete)

    def test_final_guard_and_retry_are_in_agent_loop(self):
        runtime = self.runtime([answer()], toolset=ToolsetPolicy())
        self.assertEqual(AgentLoop().run(runtime, "task"), "done")
        runtime = self.runtime()
        runtime.provider = Mock()
        runtime.provider.complete.side_effect = [
            ModelRequestError("temporary", retryable=True), LLMResponse(answer()),
        ]
        runtime.retry = RetryPolicy(1, delay=0)
        self.assertEqual(AgentLoop().run(runtime, "task"), "done")
        self.assertEqual(runtime.provider.complete.call_count, 2)

    def test_restricted_intent_cannot_elevate_global_permissions(self):
        runtime = self.runtime(
            toolset=ToolsetPolicy(allowed_tools=frozenset({"effect"})), allowed=set()
        )
        self.assertEqual(
            [d["function"]["name"] for d in runtime.toolset.definitions(runtime.tools.definitions(), 0)],
            [],
        )
        self.assertFalse(ToolsLoop().run(runtime, [tool_call()])[0].ok)
        self.effect.assert_not_called()


class IntentTests(unittest.TestCase):
    """意图注册、上下文隔离与策略测试。"""
    def test_registered_custom_intent_and_unknown_fail_closed(self):
        registry = StrategyRegistry.defaults()
        registry.register(
            "read_only",
            IntentStrategy(
                context=ContextView("Read-only analysis.", history_turns=0),
                toolset=ToolsetPolicy(allowed_tools=frozenset()),
            ),
        )
        provider = Mock(wraps=ScriptedProvider([answer()]))
        router = Mock()
        router.decide.return_value = RouteDecision("read_only")
        agent = Agent(provider, ToolRegistry(), router=router, strategies=registry)
        agent.run("task")
        messages, tools = provider.complete.call_args.args
        self.assertIn("Read-only analysis.", messages[0].content)
        self.assertEqual(tools, [])
        with self.assertRaises(ValueError):
            registry.register("read_only", IntentStrategy())
        router.decide.return_value = RouteDecision("unknown")
        with self.assertRaisesRegex(AgentError, "unregistered intent"):
            agent.run("bad")
        self.assertEqual(provider.complete.call_count, 1)

    def test_registered_custom_handler(self):
        registry = StrategyRegistry.defaults()
        handler = Mock(return_value="handled")
        registry.register("custom", IntentStrategy(handler=handler))
        router = Mock()
        router.decide.return_value = RouteDecision("custom")
        provider = Mock()
        agent = Agent(provider, ToolRegistry(), router=router, strategies=registry)
        self.assertEqual(agent.run("task"), "handled")
        self.assertIsInstance(handler.call_args.args[0], RunContext)
        provider.complete.assert_not_called()
        self.assertEqual(agent.state.status, "completed")

    def test_shared_config_and_route_context_do_not_leak(self):
        config = AgentConfig()
        router = Mock()
        router.decide.side_effect = [RouteDecision("clarify"), RouteDecision("single_tool")]
        provider = Mock(wraps=ScriptedProvider([answer("question"), answer()]))
        agent = Agent(provider, ToolRegistry(), config, router=router)
        original = deepcopy(config)
        pending = agent.start("first")
        self.assertEqual(pending.status, "waiting_input")
        self.assertEqual(pending.requests[0].kind, "clarify")
        result = agent.resume(pending.run_id, [HumanReply(pending.requests[0].id, text="second")])
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.output, "done")
        first, second = provider.complete.call_args_list
        self.assertIn("Ask a clarification question", first.args[0][0].content)
        self.assertNotIn("Ask a clarification question", second.args[0][0].content)
        self.assertIn("Make one decision", second.args[0][0].content)
        self.assertEqual(config, original)
        self.assertEqual(agent.context.build(view=ContextView(blocks=()))[0].content, config.system_prompt)
        plain = Mock(wraps=ScriptedProvider([answer()]))
        Agent(plain, ToolRegistry(), config).run("no routing")
        self.assertTrue(plain.complete.call_args.args[0][0].content.startswith(config.system_prompt))
        self.assertNotIn("Ask a clarification question", plain.complete.call_args.args[0][0].content)
        self.assertNotIn("Make one decision", plain.complete.call_args.args[0][0].content)
        self.assertEqual(
            [d["function"]["name"] for d in plain.complete.call_args.args[1]], []
        )

    def test_custom_toolset_intersects_global_and_shell_disable(self):
        for config in (AgentConfig(allowed_tools=set()), AgentConfig(shell_enabled=False)):
            with self.subTest(config=config):
                effect = Mock(return_value="bad")
                tools = ToolRegistry()
                tools.register(Tool("shell", "Shell", {}, effect))
                registry = StrategyRegistry.defaults()
                registry.register(
                    "custom",
                    IntentStrategy(toolset=ToolsetPolicy(
                        allowed_tools=frozenset({"shell"})
                    )),
                )
                router = Mock()
                router.decide.return_value = RouteDecision("custom")
                provider = Mock(wraps=ScriptedProvider([
                    ChatMessage("assistant", tool_calls=[tool_call("shell")]), answer(),
                ]))
                Agent(provider, tools, config, router=router, strategies=registry).run("task")
                effect.assert_not_called()
                self.assertEqual(provider.complete.call_args_list[0].args[1], [])


class ContextViewTests(unittest.TestCase):
    """上下文策略及历史投影测试。"""
    def messages(self):
        """构造测试用对话消息。"""
        return [
            ChatMessage("system", "base"),
            ChatMessage("user", "old"),
            ChatMessage(
                "assistant", "intermediate", tool_calls=[tool_call()],
                provider_items=[{"type": "reasoning", "encrypted_content": "opaque"}],
            ),
            ChatMessage("tool", "tool-secret", tool_call_id="c"),
            answer("previous final"),
            ChatMessage("user", "current"),
            ChatMessage("assistant", tool_calls=[tool_call(call_id="now")]),
            ChatMessage("tool", "current result", tool_call_id="now"),
        ]

    def context(self, *, max_messages=100):
        """将消息存入真实会话，视图只负责选择请求内容。"""
        context = ConversationContext("base", max_messages=max_messages)
        for message in self.messages()[1:]:
            context.append(message)
        return context

    def test_deep_copy_and_no_instruction_mixing(self):
        context = self.context()
        original = context.snapshot()
        result = context.build(view=ContextView("FIRST", blocks=()))
        result[2].tool_calls[0]["function"]["name"] = "mutated"
        result[2].provider_items[0]["encrypted_content"] = "mutated"
        other = context.build(view=ContextView("SECOND", blocks=()))
        self.assertEqual(context.snapshot(), original)
        self.assertNotIn("FIRST", other[0].content)
        self.assertNotIn("Planning is disabled", other[0].content)
        self.assertIn("SECOND", other[0].content)

    def test_history_text_projection_keeps_current_tool_pairs(self):
        result = self.context().build(view=ContextView(blocks=(), history="text"))
        self.assertEqual([m.content for m in result[:4]], ["base", "old", "previous final", "current"])
        self.assertNotIn("tool-secret", repr(result))
        self.assertNotIn("opaque", repr(result))
        self.assertEqual(result[-2].tool_calls[0]["id"], result[-1].tool_call_id)
        current = self.context().build(view=ContextView(blocks=(), history_turns=0))
        self.assertEqual([m.role for m in current], ["system", "user", "assistant", "tool"])
        with self.assertRaises(AgentError):
            self.context(max_messages=2).build(view=ContextView(blocks=(), history_turns=0))

    def test_invalid_policy_options(self):
        for kwargs in ({"history": "summary"}, {"history_turns": -1}):
            with self.assertRaises(ValueError):
                ContextView(**kwargs)
        for kwargs in ({"max_environment_calls": -1},):
            with self.assertRaises(ValueError):
                ToolsetPolicy(**kwargs)
