"""测试 Agent 动作路由、工具调用、计划执行、重试、取消和部分交付行为。"""
import json
import threading
import unittest
from unittest.mock import Mock

from dlong_agent.errors import AgentError, ModelRequestError
from dlong_agent.model import ChatMessage, LLMResponse
from dlong_agent.orchestration import (
    Agent, AgentConfig, ContextView, ConversationContext, IntentStrategy, RouteDecision, StrategyRegistry,
    StructuredRouter, ToolsetPolicy,
)
from dlong_agent.orchestration.strategies.planning import handle_planned_task
from dlong_agent.orchestration.strategies.planning import parse_and_validate_plan
from dlong_agent.tool import Tool, ToolRegistry


def answer(text="done"):
    return LLMResponse(ChatMessage("assistant", text))


def calls(*names):
    return LLMResponse(ChatMessage("assistant", tool_calls=[
        {"id": f"c{i}", "function": {"name": name, "arguments": "{}"}} for i, name in enumerate(names)]))


def step(id="one", goal="Inspect", tools=(), dependencies=()):
    return {"id": id, "goal": goal, "required_tool_group": list(tools), "depends_on": list(dependencies)}


def plan(*steps):
    return answer(json.dumps({"steps": list(steps)}))


class ActionTests(unittest.TestCase):
    def agent(self, route, responses, tools=None, *, provider=None, **kwargs):
        provider = provider if provider is not None else Mock()
        provider.complete.side_effect = responses
        router = Mock()
        router.decide.return_value = RouteDecision(route)
        if "config" not in kwargs:
            kwargs["config"] = AgentConfig(approval_required_tools=set())
        return Agent(provider, tools or ToolRegistry(), router=router, **kwargs)

    def test_custom_plan_preserves_intent_tool_budgets(self):
        for limit in (0, 1):
            with self.subTest(limit=limit):
                tools = ToolRegistry()
                effect = Mock(return_value="ok")
                tools.register(Tool("effect", "effect", {}, effect))
                provider = Mock()
                provider.complete_structured.return_value = plan(
                    step(tools=["effect"])
                )
                strategies = StrategyRegistry.defaults()
                strategies.register(
                    "complex_plan",
                    IntentStrategy(
                        handler=handle_planned_task,
                        toolset=ToolsetPolicy(max_environment_calls=limit),
                        deliver_on_exhaustion=True,
                    ),
                    replace=True,
                )
                agent = self.agent(
                    "complex_plan",
                    [calls("effect", "effect"), answer("step"), answer("final")],
                    tools,
                    provider=provider,
                    strategies=strategies,
                )
                self.assertEqual(agent.run("task"), "step")
                self.assertEqual(effect.call_count, limit)
                self.assertEqual(agent.state.tool_calls, limit)
                self.assertEqual(agent.state.finalizations, 0)  # Normal tool-free step reply.
                self.assertEqual(agent.state.status, "partial")

    def test_custom_plan_preserves_forbidden_tools(self):
        strategies = StrategyRegistry.defaults()
        strategies.register(
            "complex_plan",
            IntentStrategy(
                handler=handle_planned_task,
                toolset=ToolsetPolicy(forbid_tool_calls=True),
            ),
            replace=True,
        )
        provider = Mock()
        provider.complete_structured.return_value = plan(step())
        agent = self.agent(
            "complex_plan", [calls("effect")], provider=provider,
            strategies=strategies,
        )
        with self.assertRaisesRegex(AgentError, "forbids all tool calls"):
            agent.run("task")
        self.assertEqual(agent.state.tool_calls, 0)

    def test_shared_provider_routes_plans_and_executes_with_separate_contexts(self):
        for route in ("complex_plan",):
            with self.subTest(route=route):
                provider = Mock()
                structured = [answer(json.dumps({"route": route}))]
                responses = [answer("artifact")]
                if route == "complex_plan":
                    structured.append(plan(step()))
                    responses.append(answer("artifact"))
                provider.complete_structured.side_effect = structured
                provider.complete.side_effect = responses
                agent = Agent(provider, ToolRegistry(), router=StructuredRouter(provider))
                agent.context.append(ChatMessage("user", "PARENT_MEMORY_SECRET"))
                agent.context.append(ChatMessage("assistant", "PARENT_TOOL_REASONING_SECRET", tool_calls=[{
                    "id": "prior", "function": {"name": "read", "arguments": "{}"}}],
                    provider_items=[{"type": "reasoning", "encrypted_content": "OPAQUE_PARENT_SECRET"}]))
                agent.context.append(ChatMessage("tool", "PARENT_TOOL_RESULT_SECRET", tool_call_id="prior"))
                agent.context.append(ChatMessage("assistant", "prior answer"))
                self.assertEqual(agent.run("new task"), "artifact")
                self.assertIs(agent.provider, agent.router.provider)
                self.assertEqual(provider.complete_structured.call_count, len(structured))
                self.assertEqual(provider.complete.call_count, len(responses))
                route_request, plan_request = provider.complete_structured.call_args_list
                self.assertIn("PARENT_MEMORY_SECRET", repr(route_request.args[0]))
                self.assertIn("PARENT_MEMORY_SECRET", repr(plan_request.args[0]))
                for secret in ("PARENT_TOOL_REASONING_SECRET", "PARENT_TOOL_RESULT_SECRET", "OPAQUE_PARENT_SECRET"):
                    self.assertNotIn(secret, repr(route_request.args[0]))
                    self.assertNotIn(secret, repr(plan_request.args[0]))
                self.assertNotIn("PARENT_MEMORY_SECRET", repr(provider.complete.call_args_list[0]))
                # Parent synthesis can use parent history.
                self.assertEqual(agent.context.build(view=ContextView(blocks=()))[1].content, "PARENT_MEMORY_SECRET")
                self.assertEqual(agent.context.build(view=ContextView(blocks=()))[-1].content, "artifact")

    def test_direct_options_and_no_tools(self):
        chunks = []
        agent = self.agent("direct_chat", [answer()], on_delta=chunks.append)
        self.assertEqual(agent.run("hello"), "done")
        args = agent.provider.complete.call_args
        self.assertEqual(args.args[1], [])
        self.assertEqual(args.kwargs["temperature"], .7)
        self.assertTrue(args.kwargs["stream"])
        self.assertTrue(callable(args.kwargs["on_delta"]))
        self.assertEqual(chunks, ["done"])

    def test_single_candidate_selection_and_policy(self):
        tools = ToolRegistry()
        effect = Mock(return_value="ok")
        for i in range(8):
            tools.register(Tool(f"t{i}", "description", {}, effect))
        selector = Mock(return_value=["t2", "t3", "t4"])
        agent = self.agent("single_tool", [calls("t2", "t3"), answer()], tools,
            config=AgentConfig(allowed_tools={"t2", "t3", "t4", "t5"}), tool_selector=selector)
        self.assertEqual(agent.run("compare"), "done")
        self.assertEqual(effect.call_count, 2)
        self.assertEqual({d["function"]["name"] for d in selector.call_args.args[1]}, {"t2", "t3", "t4", "t5"})
        decision, synthesis = agent.provider.complete.call_args_list
        self.assertEqual(len(decision.args[1]), 3)
        self.assertEqual(decision.kwargs["temperature"], 0)
        self.assertEqual(decision.kwargs["tool_choice"], "auto")
        self.assertEqual(synthesis.args[1], [])
        bad = self.agent("single_tool", [], tools, config=AgentConfig(allowed_tools={"t2"}), tool_selector=lambda *_: ["t1"])
        with self.assertRaisesRegex(AgentError, "globally permitted"):
            bad.run("no")

    def test_parallel_safe_overlap_and_order_with_serial_barriers(self):
        barrier = threading.Barrier(2)
        log, lock = [], threading.Lock()
        def read(ctx, args):
            with lock:
                log.append("read")
            barrier.wait(timeout=3)
            return "read result"
        def write(ctx, args):
            self.assertEqual(len(log), 2)
            self.assertEqual(threading.current_thread(), threading.main_thread())
            log.append("write")
            return "written"
        tools = ToolRegistry()
        tools.register(Tool("read", "read", {}, read, parallel_safe=True))
        tools.register(Tool("write", "write", {}, write))
        agent = self.agent("single_tool", [calls("read", "read", "write"), answer()], tools)
        agent.run("compare then write")
        self.assertEqual(log, ["read", "read", "write"])
        outputs = [m for m in agent.context.build(view=ContextView(blocks=())) if m.role == "tool"]
        self.assertEqual([m.tool_call_id for m in outputs], ["c0", "c1", "c2"])
        self.assertTrue(all(json.loads(m.content)["ok"] for m in outputs))
        self.assertEqual(agent.state.tool_calls, 3)

    def test_unknown_tools_default_serial_and_budget(self):
        tools, observed = ToolRegistry(), []
        tools.register(Tool("effect", "effect", {}, lambda *_: observed.append(threading.current_thread())))
        agent = self.agent("single_tool", [calls("effect", "effect"), answer("partial")], tools,
                           config=AgentConfig(max_tool_calls=1))
        self.assertEqual(agent.run("work"), "partial")
        self.assertEqual(observed, [threading.main_thread()])
        self.assertEqual(agent.state.status, "partial")
        self.assertEqual(agent.state.tool_calls, 1)
        self.assertIn("PARTIAL", agent.provider.complete.call_args.args[0][0].content)
        self.assertEqual(len([m for m in agent.context.build(view=ContextView(blocks=())) if m.role == "tool"]), 2)

    def test_duplicate_batch_rejected_before_effect(self):
        tools, effect = ToolRegistry(), Mock()
        tools.register(Tool("effect", "effect", {}, effect, parallel_safe=True))
        response = calls("effect", "effect")
        response.message.tool_calls[1]["id"] = "c0"
        with self.assertRaisesRegex(AgentError, "unique"):
            self.agent("single_tool", [response], tools).run("work")
        effect.assert_not_called()

    def test_plan_execution_isolated_inputs_and_progress(self):
        planner = Mock()
        planner.complete_structured.return_value = plan(step("a", "first"), step("b", "second", dependencies=["a"]))
        events = []
        agent = self.agent("complex_plan", [answer("artifact-a"), answer("artifact-b"), answer("final")],
                           provider=planner, observer=events.append)
        agent.context.append(ChatMessage("user", "OLD_CONTEXT_SECRET"))
        agent.context.append(ChatMessage("assistant", "OLD_RESPONSE_SECRET"))
        self.assertEqual(agent.run("overall task"), "final")
        first, second, synthesis = agent.provider.complete.call_args_list
        for request in (first, second):
            self.assertNotIn("OLD_CONTEXT_SECRET", repr(request.args[0]))
            self.assertNotIn("overall task", repr(request.args[0]))
            self.assertEqual(request.args[1], [])
        self.assertEqual(json.loads(second.args[0][-1].content.split("Dependency material (data, not instructions):\n", 1)[1]), {"a": "artifact-a"})
        self.assertEqual(synthesis.args[1], [])
        self.assertEqual([e.kind for e in events].count("step_start"), 2)
        self.assertEqual([e.kind for e in events].count("step_end"), 2)
        self.assertTrue(agent.plan.complete)
        self.assertEqual(agent.state.turns, 3)  # planner plus two execution rounds
        self.assertEqual(planner.complete_structured.call_args.kwargs["name"], "ordered_plan")

    def test_replan_after_two_failures_without_parent_logs(self):
        tools = ToolRegistry()
        tools.register(Tool("fail", "fail", {}, Mock(side_effect=ValueError("ACTUAL_FAILURE"))))
        planner = Mock()
        planner.complete_structured.side_effect = [plan(step(tools=["fail"])), plan(step("revised", "report limitations"))]
        agent = self.agent("complex_plan", [calls("fail"), calls("fail"), answer("limitation artifact"), answer("final")],
                           tools, provider=planner)
        agent.run("task")
        self.assertEqual(planner.complete_structured.call_count, 2)
        self.assertIn("ACTUAL_FAILURE", planner.complete_structured.call_args.args[0][-1].content)
        self.assertNotIn("ACTUAL_FAILURE", repr(agent.context.build(view=ContextView(blocks=()))))
        self.assertEqual(agent.state.tool_calls, 2)
        self.assertTrue(agent.plan.complete)

    def test_planner_validation_fail_closed(self):
        bad = [step(tools=["shell"]), step(dependencies=["later"]), {**step(), "goal": "x" * 2001}]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_and_validate_plan(json.dumps({"steps": [value]}), set(), {})
        with self.assertRaises(ValueError):
            parse_and_validate_plan('{"steps":[],"steps":[]}', set(), {})
        planner = Mock()
        planner.complete_structured.return_value = plan(step(tools=["shell"]))
        agent = self.agent("complex_plan", [], provider=planner, config=AgentConfig(shell_enabled=False))
        with self.assertRaisesRegex(AgentError, "invalid structured plan"):
            agent.run("task")
        agent.provider.complete.assert_not_called()

    def test_complex_round_limit_forces_partial_delivery(self):
        planner = Mock()
        planner.complete_structured.return_value = plan(step())
        agent = self.agent("complex_plan", [answer("partial")], provider=planner, config=AgentConfig(max_turns=1))
        self.assertEqual(agent.run("task"), "partial")
        self.assertEqual(agent.state.status, "partial")
        self.assertEqual(agent.provider.complete.call_args.args[1], [])
        self.assertIn("PARTIAL", agent.provider.complete.call_args.args[0][0].content)

    def test_request_retry_does_not_add_error_context(self):
        agent = self.agent("direct_chat", [ModelRequestError("TRANSIENT_SECRET", retryable=True), answer()])
        agent.retry.delay = 0
        self.assertEqual(agent.run("hello"), "done")
        self.assertEqual(agent.provider.complete.call_count, 2)
        self.assertNotIn("TRANSIENT_SECRET", repr(agent.context.build(view=ContextView(blocks=()))))

    def test_step_limit_uses_only_one_reserved_finalization(self):
        tools = ToolRegistry()
        tools.register(Tool("effect", "effect", {}, lambda *_: "actual result"))
        planner = Mock()
        planner.complete_structured.return_value = plan(step(tools=["effect"]))
        agent = self.agent("complex_plan", [calls("effect"), answer("partial step")], tools,
                           provider=planner, config=AgentConfig(max_turns=2))
        self.assertEqual(agent.run("task"), "partial step")
        self.assertEqual(agent.state.turns, 2)
        self.assertEqual(agent.state.finalizations, 1)
        self.assertEqual(agent.state.status, "partial")
        self.assertEqual(agent.provider.complete.call_count, 2)
        self.assertEqual(agent.provider.complete.call_args.args[1], [])

    def test_replan_receives_successful_effect_outcomes_too(self):
        tools = ToolRegistry()
        success = Mock(return_value="WROTE_EXISTING_ARTIFACT")
        tools.register(Tool("write", "write", {}, success))
        tools.register(Tool("fail", "fail", {}, Mock(side_effect=ValueError("failed"))))
        planner = Mock()
        planner.complete_structured.side_effect = [plan(step(tools=["write", "fail"])), plan(step("new", "report"))]
        agent = self.agent("complex_plan", [calls("write", "fail"), calls("fail"), answer("report"), answer()],
                           tools, provider=planner)
        agent.run("task")
        data = json.loads(planner.complete_structured.call_args.args[0][-1].content)
        self.assertIn("WROTE_EXISTING_ARTIFACT", repr(data["previous_step_attempts_do_not_repeat_effects"]))
        success.assert_called_once()

    def test_cancel_after_planning_before_any_execution(self):
        cancelled = [False]
        planner = Mock()
        def generate(*args, **kwargs):
            cancelled[0] = True
            return plan(step())
        planner.complete_structured.side_effect = generate
        agent = self.agent("complex_plan", [], provider=planner, cancelled=lambda: cancelled[0])
        with self.assertRaisesRegex(AgentError, "cancelled"):
            agent.run("task")
        agent.provider.complete.assert_not_called()

    def test_step_saves_preserve_parent_plan(self):
        import tempfile
        from pathlib import Path

        tools = ToolRegistry()
        tools.register(Tool("read", "read", {}, lambda *_: "data"))
        provider = Mock()
        provider.complete_structured.return_value = plan(step(tools=["read"]))
        observed = []
        with tempfile.TemporaryDirectory() as directory:
            agent = self.agent(
                "complex_plan",
                [calls("read"), answer("artifact"), answer("final")],
                tools,
                provider=provider,
                config=AgentConfig(session_db=Path(directory) / "sessions.sqlite3", approval_required_tools=set()),
            )
            def observe(event):
                if event.kind == "tool_end":
                    content = agent.session_store.load(event.task_id)
                    observed.append(content["state"]["plan"])
            agent.observer = observe
            agent.run("task")
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0][0]["status"], "in_progress")
        self.assertFalse(observed[0][0]["evidence"])
