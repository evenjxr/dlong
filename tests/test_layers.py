"""测试编排分层的公开导出、依赖方向、工具循环和状态持久化。"""
import ast
import unittest
from pathlib import Path
from unittest.mock import Mock

from dlong_agent.model import ChatMessage, LLMResponse, ScriptedProvider
from dlong_agent.orchestration import Agent, AgentConfig, ConversationContext, ContextView
from dlong_agent.orchestration.runtime.retry import RetryPolicy
from dlong_agent.tool import Tool, ToolRegistry
from dlong_agent.errors import AgentError, ModelRequestError


class LayerTests(unittest.TestCase):
    def test_memory_across_requests(self):
        provider = Mock()
        provider.complete.return_value = LLMResponse(ChatMessage("assistant", "ok"))
        agent = Agent(provider, ToolRegistry())
        agent.run("first")
        agent.run("second")
        self.assertEqual([m.content for m in provider.complete.call_args.args[0][2:]], ["first", "ok", "second"])
        self.assertTrue(provider.complete.call_args.args[0][0].content.startswith(agent.config.system_prompt))
        self.assertEqual(agent.context.build(view=ContextView(blocks=()))[0].content, agent.config.system_prompt)

    def test_trim_complete_turn(self):
        messages = [ChatMessage("system", "sys"), ChatMessage("user", "old"),
                    ChatMessage("assistant", tool_calls=[{"id": "c"}]),
                    ChatMessage("tool", "result", tool_call_id="c"),
                    ChatMessage("assistant", "done"), ChatMessage("user", "new")]
        context = ConversationContext("sys", max_messages=4)
        for message in messages[1:]:
            context.append(message)
        result = context.build(view=ContextView(blocks=()))
        self.assertEqual(result[-1].content, "new")
        self.assertIn("omitted context", result[0].content)

    def test_current_turn_not_split(self):
        messages = [ChatMessage("system", "sys"), ChatMessage("user", "task"),
                    ChatMessage("assistant", tool_calls=[{"id": "c"}]),
                    ChatMessage("tool", "result", tool_call_id="c")]
        context = ConversationContext("sys", max_messages=3)
        for message in messages[1:]:
            context.append(message)
        with self.assertRaises(AgentError):
            context.build(view=ContextView(blocks=()))

    def test_policy_blocks_hallucinated_tool(self):
        handler = Mock()
        tools = ToolRegistry()
        tools.register(Tool("shell", "shell", {}, handler))
        provider = Mock()
        provider.complete.side_effect = [LLMResponse(ChatMessage("assistant", tool_calls=[
            {"id": "c", "function": {"name": "shell", "arguments": "{}"}}
        ])), LLMResponse(ChatMessage("assistant", "done"))]
        agent = Agent(provider, tools, AgentConfig(shell_enabled=False))
        agent.run("run shell")
        handler.assert_not_called()
        self.assertEqual([d["function"]["name"] for d in provider.complete.call_args_list[0].args[1]], [])
        self.assertIn('"ok": false', provider.complete.call_args_list[1].args[0][-1].content)

    def test_retry_transient_only(self):
        operation = Mock(side_effect=[ModelRequestError("busy", retryable=True), "ok"])
        self.assertEqual(RetryPolicy(1, 0).call(operation), "ok")
        permanent = Mock(side_effect=ModelRequestError("404"))
        with self.assertRaises(ModelRequestError):
            RetryPolicy(2, 0).call(permanent)
        self.assertEqual(permanent.call_count, 1)

    def test_failed_turn_rolls_back_memory(self):
        provider = Mock()
        provider.complete.side_effect = ModelRequestError("404")
        agent = Agent(provider, ToolRegistry())
        with self.assertRaises(ModelRequestError):
            agent.run("failed")
        self.assertEqual(len(agent.context.build(view=ContextView(blocks=()))), 1)
        self.assertTrue(any(record["payload"].get("content") == "failed"
                            for record in agent.context.records() if record["kind"] == "message"))

    def test_lower_layers_do_not_import_upper_layers(self):
        root = Path(__file__).resolve().parents[1] / "src" / "dlong_agent"
        for layer, forbidden in [("model", {"orchestration", "tool", "tools", "agent"}), ("tool", {"model", "llm", "orchestration", "agent"})]:
            for file in (root / layer).glob("*.py"):
                for node in ast.walk(ast.parse(file.read_text())):
                    if isinstance(node, ast.ImportFrom):
                        self.assertFalse(set((node.module or "").split(".")) & forbidden, str(file))

    def test_orchestration_has_acyclic_internal_dependencies(self):
        root = Path(__file__).resolve().parents[1] / "src" / "dlong_agent" / "orchestration"
        modules = {
            ".".join(file.relative_to(root).with_suffix("").parts): file
            for file in root.rglob("*.py") if file.name != "__init__.py"
        }
        retired = {"context_policy", "memory", "policy", "toolset", "planning",
                   "completion", "chat", "single_tool", "plan",
                   "intent", "executor", "state", "journal", "workspace",
                   "handlers.plan", "handlers.single_tool"}
        self.assertFalse(retired & modules.keys())
        edges = {module: set() for module in modules}
        for module, file in modules.items():
            package = ["orchestration", *module.split(".")[:-1]]
            for node in ast.walk(ast.parse(file.read_text())):
                if isinstance(node, ast.ImportFrom) and node.level:
                    parts = package[:len(package) - node.level + 1]
                    parts += (node.module or "").split(".")
                    if parts[0] == "orchestration":
                        target = ".".join(parts[1:])
                        if target in modules:
                            edges[module].add(target)
        def visit(module, active):
            self.assertNotIn(module, active, f"circular dependency: {active} -> {module}")
            for target in edges[module]:
                visit(target, active + [module])
        for module in modules:
            visit(module, [])
        for module in ("context.builder", "runtime.permissions", "runtime.task_state", "runtime.tool_executor", "runtime.run_context"):
            self.assertFalse(
                edges[module] & {"agent", "strategies.registry", "runtime.agent_loop", "runtime.tools_loop"}
                or any(target.startswith("strategies.handlers.") for target in edges[module]),
                module,
            )

    def test_public_exports_reference_canonical_implementations(self):
        from importlib import import_module
        import dlong_agent
        from dlong_agent import orchestration

        exports = {
            "agent": ("Agent", "AgentConfig"),
            "runtime.agent_loop": ("AgentLoop",),
            "runtime.tools_loop": ("ToolsLoop",),
            "runtime.run_context": ("RunContext",),
            "context.builder": ("ConversationContext", "ContextView"),
            "context.workspace": ("validate_workspace",),
            "runtime.human": ("HumanRequest", "HumanReply", "RunResult", "RunPaused"),
            "runtime.storage": ("SessionStore",),
            "runtime.permissions": ("ToolPolicy", "ToolsetPolicy", "EffectiveToolset"),
            "strategies.registry": ("IntentHandler", "IntentStrategy", "StrategyRegistry"),
            "runtime.tool_executor": ("ToolExecutor",),
            "runtime.task_state": ("TaskPlan", "PlanStep", "AgentEvent", "TaskState"),
            "routing.router": ("RouteTarget", "RouteDecision", "StructuredRouter"),
        }
        self.assertEqual(set(orchestration.__all__), {name for names in exports.values() for name in names})
        for module, names in exports.items():
            implementation = import_module(f"dlong_agent.orchestration.{module}")
            for name in names:
                self.assertIs(getattr(orchestration, name), getattr(implementation, name))
        self.assertIs(dlong_agent.Agent, orchestration.Agent)
        self.assertIs(dlong_agent.AgentConfig, orchestration.AgentConfig)
        for name in dlong_agent.__all__:
            self.assertTrue(hasattr(dlong_agent, name), name)

    def test_default_strategies_use_named_handlers(self):
        from dlong_agent.orchestration import RouteTarget, StrategyRegistry
        from dlong_agent.orchestration.strategies.chat import handle_chat, handle_clarify
        from dlong_agent.orchestration.strategies.planning import handle_planned_task
        from dlong_agent.orchestration.strategies.tool_task import handle_tool_task
        from dlong_agent.orchestration.strategies.registry import handle_default_task

        registry = StrategyRegistry.defaults()
        expected = {
            RouteTarget.DIRECT_CHAT: handle_chat,
            RouteTarget.CLARIFY: handle_clarify,
            RouteTarget.SINGLE_TOOL: handle_tool_task,
            RouteTarget.COMPLEX_PLAN: handle_planned_task,
        }
        self.assertEqual(set(RouteTarget), set(expected))
        for route, handler in expected.items():
            self.assertIs(registry.get(route).handler, handler)
        self.assertIs(registry.get("default").handler, handle_default_task)
