from config_support import cli_config
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from dlong_agent.errors import AgentError
from dlong_agent.model import ChatMessage, ScriptedProvider, LLMResponse
from dlong_agent.orchestration import Agent, AgentConfig, ConversationContext, ContextView, TaskPlan, RouteDecision
from dlong_agent.tool import Tool, ToolRegistry, builtin_tools


def call(name, args, id="c"):
    """构造工具调用载荷。"""
    return ChatMessage("assistant", tool_calls=[{"id": id, "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)}}])


def step(status="pending", evidence=""):
    """构造计划步骤。"""
    return {"id": "read", "title": "Read document", "status": status, "evidence": evidence}


class OrchestrationTests(unittest.TestCase):
    """编排执行、预算、取消与事件测试。"""
    def test_simple_document_auto_no_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "doc.txt").write_text("Document facts")
            provider = Mock(wraps=ScriptedProvider([call("read_file", {"path": "doc.txt"}),
                                                  ChatMessage("assistant", "Document facts")]))
            agent = Agent(provider, builtin_tools(shell_enabled=False), AgentConfig(workspace=root, approval_required_tools=set()))
            self.assertEqual(agent.run("Read doc.txt"), "Document facts")
            self.assertEqual(provider.complete.call_count, 2)
            self.assertEqual(agent.plan.steps, [])
            self.assertIn("Document facts", provider.complete.call_args.args[0][-1].content)

    def test_greeting_one_call(self):
        provider = Mock(wraps=ScriptedProvider([ChatMessage("assistant", "Hello")]))
        agent = Agent(provider, ToolRegistry())
        self.assertEqual(agent.run("Hello"), "Hello")
        self.assertEqual(provider.complete.call_count, 1)
        self.assertEqual(agent.state.tool_calls, 0)

    def test_structured_plan_and_events(self):
        events = []
        provider = Mock()
        provider.complete_structured.return_value = LLMResponse(ChatMessage("assistant", json.dumps({
            "steps": [{"id": "read", "goal": "Read doc", "required_tool_group": ["read_file"], "depends_on": []}]
        })))
        provider.complete.side_effect = [
            LLMResponse(call("read_file", {"path": "doc.txt"})),
            LLMResponse(ChatMessage("assistant", "Verified input")),
            LLMResponse(ChatMessage("assistant", "Done")),
        ]
        router = Mock()
        router.decide.return_value = RouteDecision("complex_plan")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "doc.txt").write_text("Verified input")
            agent = Agent(provider, builtin_tools(shell_enabled=False), AgentConfig(workspace=root, approval_required_tools=set()),
                          router=router, observer=events.append)
            self.assertEqual(agent.run("Read and report"), "Done")
        self.assertTrue(agent.plan.complete)
        self.assertEqual(agent.state.tool_calls, 1)
        self.assertEqual(events[0].kind, "start")
        self.assertEqual(events[-1].kind, "completion")
        self.assertEqual(sum(event.kind == "plan" for event in events), 1)
        self.assertEqual(sum(event.kind == "tool_end" for event in events), 1)
        for request in provider.complete.call_args_list:
            self.assertNotIn("update_plan", [item["function"]["name"] for item in request.args[1]])

    def test_legacy_planning_api_removed(self):
        with self.assertRaises(TypeError):
            AgentConfig(planning="always")
        self.assertFalse(hasattr(TaskPlan(), "update"))
        provider = Mock(wraps=ScriptedProvider([
            call("update_plan", {}), ChatMessage("assistant", "not available")
        ]))
        agent = Agent(provider, ToolRegistry())
        agent.run("task")
        self.assertEqual(agent.plan.steps, [])
        self.assertFalse(json.loads(provider.complete.call_args.args[0][-1].content)["ok"])
        self.assertEqual(provider.complete.call_args.args[1], [])

    def test_executor_denied_bad_json_and_no_retry(self):
        handler = Mock(side_effect=RuntimeError("effect failed"))
        tools = ToolRegistry()
        tools.register(Tool("effect", "Effect", {}, handler))
        for arguments in ([], None, "bad JSON"):
            agent = Agent(ScriptedProvider([call("effect", arguments), ChatMessage("assistant", "done")]), tools)
            agent.run("Task")
        handler.assert_not_called()
        agent = Agent(ScriptedProvider([call("effect", {}), ChatMessage("assistant", "done")]), tools,
                      AgentConfig(allowed_tools=set()))
        agent.run("Task")
        handler.assert_not_called()
        Agent(ScriptedProvider([call("effect", {}), ChatMessage("assistant", "done")]), tools).run("Task")
        self.assertEqual(handler.call_count, 1)

    def test_budget_counts_invalid_and_control_calls(self):
        provider = ScriptedProvider([call("unknown", {}), call("update_plan", {"steps": [step()]})])
        agent = Agent(provider, ToolRegistry(), AgentConfig(max_tool_calls=1))
        with self.assertRaisesRegex(AgentError, "max_tool_calls"):
            agent.run("Task")
        self.assertEqual(agent.state.tool_calls, 1)
        agent = Agent(ScriptedProvider([call("unknown", {})]), ToolRegistry(), AgentConfig(max_turns=1))
        with self.assertRaisesRegex(AgentError, "max_turns"):
            agent.run("Task")

    def test_cancel_before_model_and_between_effects(self):
        provider = Mock()
        agent = Agent(provider, ToolRegistry(), cancelled=lambda: True)
        with self.assertRaisesRegex(AgentError, "cancelled"):
            agent.run("Task")
        provider.complete.assert_not_called()
        stopped = []
        handler = Mock(side_effect=lambda ctx, args: stopped.append(True))
        tools = ToolRegistry()
        tools.register(Tool("effect", "Effect", {}, handler))
        message = call("effect", {})
        message.tool_calls += call("effect", {}, "second").tool_calls
        agent = Agent(ScriptedProvider([message]), tools, cancelled=lambda: bool(stopped))
        with self.assertRaisesRegex(AgentError, "cancelled"):
            agent.run("Task")
        self.assertEqual(handler.call_count, 1)

    def test_observer_failure_does_not_change_result(self):
        observer = Mock(side_effect=RuntimeError("logging failed"))
        agent = Agent(ScriptedProvider([ChatMessage("assistant", "ok")]), ToolRegistry(), observer=observer)
        self.assertEqual(agent.run("Task"), "ok")
        self.assertEqual(observer.call_count, 4)  # start, route_selected, model, completion

    def test_session_checkpoint_preserves_records_and_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            provider = Mock()
            provider.complete_structured.return_value = LLMResponse(ChatMessage("assistant", json.dumps({
                "steps": [{"id": "x", "goal": "SECRET", "required_tool_group": [], "depends_on": []}]
            })))
            provider.complete.side_effect = [LLMResponse(ChatMessage("assistant", "SECRET")), LLMResponse(ChatMessage("assistant", "SECRET"))]
            router = Mock()
            router.decide.return_value = RouteDecision("complex_plan")
            agent = Agent(provider, ToolRegistry(), AgentConfig(session_db=Path(directory) / "sessions.sqlite3"), router=router)
            agent.run("SECRET")
            completed_id = agent.state.task_id
            data = agent.session_store.load(completed_id)
            self.assertEqual(data["state"]["status"], "completed")
            self.assertEqual(data["state"]["plan"][0]["status"], "done")
            self.assertTrue(data["state"]["plan"][0]["evidence"])
            records = agent.session_store.records(completed_id)
            self.assertIn("SECRET", repr(records))  # 完整日志不是脱敏诊断日志。
            self.assertEqual(len({record["record_id"] for record in records}), len(records))
            self.assertNotIn("provider", data)
            self.assertNotIn("executor", data)
            agent.cancelled = lambda: True
            with self.assertRaises(AgentError):
                agent.run("FAILED_TASK")
            failed = agent.session_store.load(agent.state.task_id)
            self.assertEqual(failed["state"]["status"], "failed")
            self.assertEqual(failed["state"]["failure_type"], "AgentError")
            self.assertIn("FAILED_TASK", repr(agent.session_store.records(agent.state.task_id)))
            self.assertEqual(agent.session_store.load(completed_id)["state"]["status"], "completed")

    def test_context_compaction_keeps_pairing_and_reasoning(self):
        """压缩旧工具输出，但不裁断当前轮次、配对或提供方条目。"""
        first = call("read_file", {}, "first")
        first.provider_items = [{"type": "reasoning", "id": "r", "encrypted_content": "opaque"}]
        messages = [ChatMessage("user", "old task"), first,
                    ChatMessage("tool", "x" * 1000, tool_call_id="first"),
                    ChatMessage("assistant", "old answer"), ChatMessage("user", "current task"),
                    call("read_file", {}, "last"), ChatMessage("tool", "y" * 1000, tool_call_id="last")]
        context = ConversationContext("sys", max_messages=10, compact_tool_output_chars=100)
        for message in messages:
            context.append(message)
        original = context.records()
        result = context.build(view=ContextView(blocks=()))
        self.assertEqual(len(result), len(messages) + 1)
        self.assertIn("[COMPACTED:", result[3].content)
        self.assertEqual(result[3].tool_call_id, "first")
        self.assertEqual(result[2].provider_items, first.provider_items)
        self.assertEqual(result[-1].content, "y" * 1000)
        self.assertEqual(context.records(), original)
        self.assertEqual(messages[2].content, "x" * 1000)
        context.max_messages = 3
        with self.assertRaises(AgentError):
            context.build(view=ContextView(blocks=()))

    def test_config_validation(self):
        for config in (AgentConfig(max_turns=0), AgentConfig(max_tool_calls=-1)):
            with self.assertRaises(ValueError):
                Agent(Mock(), ToolRegistry(), config)

    def test_runtime_annotations_resolve(self):
        from typing import get_type_hints
        from dlong_agent.orchestration import RunContext
        self.assertIn("on_delta", get_type_hints(RunContext))


class CLITests(unittest.TestCase):
    """命令行配置、参数和输出测试。"""
    def test_cli_options_forwarded_and_verbose_stderr(self):
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        from dlong_agent.cli import main
        out, err = StringIO(), StringIO()
        from dlong_agent.model import LLMResponse
        provider = Mock()
        provider.complete.side_effect = [LLMResponse(ChatMessage("assistant", "ok"))]
        provider.complete_structured.side_effect = [LLMResponse(ChatMessage("assistant", '{"route":"direct_chat"}'))]
        with tempfile.TemporaryDirectory() as directory:
            with cli_config('[agent]\nshell_enabled = false\nmax_turns = 2\nmax_tool_calls = 0\nsession_db = ".dlong/sessions.sqlite3"\n[logging]\nverbose = true', directory), \
                 patch("sys.argv", ["dlong-agent", "Hi"]), \
                 patch("dlong_agent.cli.ProviderFactory.create", return_value=provider) as factory, \
                 redirect_stdout(out), redirect_stderr(err):
                main()
            factory.assert_called_once()
            provider.complete_structured.assert_called_once()
            provider.complete.assert_called_once()
            self.assertEqual(out.getvalue(), "ok\n")
            self.assertIn("[completion]", err.getvalue())
            self.assertTrue((Path(directory) / ".dlong" / "sessions.sqlite3").is_file())

    def test_invalid_cli_budget_rejected_before_provider(self):
        from dlong_agent.cli import main
        from contextlib import redirect_stderr
        from io import StringIO
        with cli_config("[agent]\nmax_turns = 0"), patch("sys.argv", ["dlong-agent"]), \
             patch("dlong_agent.cli.ProviderFactory.create") as provider, \
             redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main()
        provider.assert_not_called()

    def test_cli_rejects_removed_planning_flag(self):
        from dlong_agent.cli import main
        from contextlib import redirect_stderr
        from io import StringIO
        with patch("sys.argv", ["dlong-agent", "--planning", "always"]), \
             redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main()
