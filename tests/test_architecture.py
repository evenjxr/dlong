"""测试编排模块的规范目录、依赖边界、无环导入和公开身份。"""
import ast
import importlib
from importlib.util import resolve_name
from pathlib import Path
import unittest

ROOT = Path(__file__).parents[1] / "src" / "dlong_agent" / "orchestration"

class ArchitectureTests(unittest.TestCase):
    def test_canonical_tree_and_retired_paths(self):
        expected = {
            "agent.py", "routing/router.py", "strategies/registry.py", "strategies/chat.py",
            "strategies/tool_task.py", "strategies/planning.py", "context/builder.py", "context/workspace.py",
            "runtime/agent_loop.py", "runtime/tools_loop.py", "runtime/tool_executor.py",
            "runtime/permissions.py", "runtime/run_context.py", "runtime/task_state.py",
            "runtime/retry.py", "runtime/diagnostics.py", "runtime/human.py", "runtime/storage.py",
        }
        actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.py") if p.name != "__init__.py"}
        self.assertTrue(expected <= actual, expected - actual)
        for retired in ("router.py", "strategies.py", "context.py", "host_context.py", "runtime.py", "handlers"):
            self.assertFalse((ROOT / retired).exists(), retired)

    @staticmethod
    def dependencies(path):
        relative = path.relative_to(ROOT).with_suffix("").parts
        module = "dlong_agent.orchestration." + ".".join(relative)
        package = module.removesuffix(".__init__") if path.name == "__init__.py" else module.rpartition(".")[0]

        def visit(node):
            if isinstance(node, ast.If) and (
                isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"
                or isinstance(node.test, ast.Attribute) and node.test.attr == "TYPE_CHECKING"
            ):
                for child in node.orelse:
                    yield from visit(child)
                return
            if isinstance(node, ast.ImportFrom):
                name = "." * node.level + (node.module or "")
                base = resolve_name(name, package) if node.level else name
                yield base
                for alias in node.names:
                    yield base + "." + alias.name
            elif isinstance(node, ast.Import):
                yield from (alias.name for alias in node.names)
            for child in ast.iter_child_nodes(node):
                yield from visit(child)

        return module, set(visit(ast.parse(path.read_text())))

    def test_dependency_boundaries(self):
        prefix = "dlong_agent.orchestration"
        for path in ROOT.rglob("*.py"):
            if path.name == "__init__.py":
                continue  # Package re-exports deliberately compose the API.
            module, targets = self.dependencies(path)
            category = path.relative_to(ROOT).parts[0]
            for target in targets:
                if category in {"runtime", "context", "routing"}:
                    self.assertFalse(
                        target == prefix or target.startswith(prefix + ".strategies")
                        or target == prefix + ".agent",
                        f"{module} must not depend on {target}",
                    )
                if category == "context":
                    self.assertFalse(
                        target.startswith(prefix + ".runtime") or target.startswith(prefix + ".routing"),
                        f"{module} must not depend on {target}",
                    )
                if category == "routing":
                    self.assertFalse(target.startswith(prefix + ".runtime"), target)

    def test_implementation_imports_are_acyclic(self):
        graph = dict(self.dependencies(path) for path in ROOT.rglob("*.py") if path.name != "__init__.py")
        complete = set()
        visiting = set()

        def visit(module):
            self.assertNotIn(module, visiting, f"circular implementation import at {module}")
            if module in complete:
                return
            visiting.add(module)
            for target in graph[module] & graph.keys():
                visit(target)
            visiting.remove(module)
            complete.add(module)

        for module in graph:
            visit(module)

    def test_public_identities(self):
        from dlong_agent import orchestration
        for module, names in {
            "agent": ("Agent", "AgentConfig"),
            "routing.router": ("RouteTarget", "RouteDecision", "StructuredRouter"),
            "strategies.registry": ("IntentHandler", "IntentStrategy", "StrategyRegistry"),
            "context.builder": ("ConversationContext", "ContextView"),
            "runtime.run_context": ("RunContext",),
            "runtime.human": ("HumanRequest", "HumanReply", "RunResult", "RunPaused"),
            "runtime.storage": ("SessionStore",),
        }.items():
            implementation = importlib.import_module("dlong_agent.orchestration." + module)
            for name in names:
                self.assertIs(getattr(orchestration, name), getattr(implementation, name))
