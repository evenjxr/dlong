"""验证人工边界、精确续跑和 SQLite 的真实恢复行为。"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from dlong_agent.model import ChatMessage, ScriptedProvider
from dlong_agent.orchestration.context import ConversationContext
from dlong_agent.orchestration.runtime import AgentLoop, HumanReply, RunContext, RunPaused, SessionStore, ToolExecutor, ToolPolicy, ToolsetPolicy, ToolsLoop
from dlong_agent.tool import Tool, ToolContext, ToolRegistry


def call(name="shell", call_id="c", arguments=None):
    """构造带实际参数的工具调用。"""
    return {"id": call_id, "function": {"name": name, "arguments": arguments or {}}}


class RuntimeResumeTests(unittest.TestCase):
    """测试不依赖 Agent 的运行恢复协议。"""

    def make_runtime(self, responses=(), *, store=None, context=None, ask=None):
        """创建具有读写工具和可观察副作用的运行时。"""
        tools = ToolRegistry()
        effects = Mock(return_value="real result")
        tools.register(Tool("shell", "shell", {}, effects))
        tools.register(Tool("read_file", "read", {}, effects, parallel_safe=True))
        policy = ToolPolicy(ask_tools=ask)
        runtime = RunContext(provider=ScriptedProvider(responses), tools=tools, executor=ToolExecutor(tools, ToolContext(Path.cwd()), policy), context=context or ConversationContext("base"), toolset=ToolsetPolicy().resolve(policy), session_store=store)
        return runtime, effects

    def test_pause_then_approve_does_not_repeat_model_or_user(self):
        """批准后从原工具继续，不重复模型调用或用户输入。"""
        runtime, effect = self.make_runtime([ChatMessage("assistant", tool_calls=[call()]), ChatMessage("assistant", "done")])
        loop = AgentLoop()
        with self.assertRaises(RunPaused):
            loop.run(runtime, "task")
        effect.assert_not_called()
        self.assertEqual(runtime.state.turns, 1)
        self.assertEqual(runtime.state.tool_calls, 0)
        runtime.apply_replies([HumanReply("c", approved=True)])
        self.assertEqual(loop.run(runtime, "task"), "done")
        self.assertEqual(effect.call_count, 1)
        self.assertEqual(runtime.state.turns, 2)
        self.assertEqual(len([r for r in runtime.context.records() if r["payload"].get("role") == "user"]), 1)
        self.assertEqual(loop.run(runtime), "done")
        self.assertEqual(effect.call_count, 1)

    def test_whole_batch_waits_and_rejection_has_tool_result(self):
        """读取也等待同批审批，拒绝写入合法工具结果但不消耗预算。"""
        runtime, effect = self.make_runtime([ChatMessage("assistant", tool_calls=[call("read_file", "read"), call()]), ChatMessage("assistant", "denied")])
        with self.assertRaises(RunPaused):
            AgentLoop().run(runtime, "task")
        effect.assert_not_called()
        runtime.apply_replies([HumanReply("c", approved=False)])
        self.assertEqual(AgentLoop().run(runtime), "denied")
        self.assertEqual(effect.call_count, 1)
        self.assertEqual(runtime.state.tool_calls, 1)
        results = [r for r in runtime.context.records() if r["payload"].get("role") == "tool"]
        self.assertEqual([r["payload"]["tool_call_id"] for r in results], ["read", "c"])
        self.assertIn("denied", results[-1]["payload"]["content"])

    def test_restart_restores_call_budget_and_original_records(self):
        """重启恢复审批快照，原调用执行一次且独立记录表不重复。"""
        with tempfile.TemporaryDirectory() as directory:
            store = SessionStore(Path(directory) / "nested" / "sessions.db")
            runtime, _ = self.make_runtime([ChatMessage("assistant", tool_calls=[call()])], store=store)
            with self.assertRaises(RunPaused):
                AgentLoop().run(runtime, "task")
            snapshot = store.load(runtime.state.task_id)
            restored_context = ConversationContext.from_snapshot(snapshot["context"])
            restored, effects = self.make_runtime([ChatMessage("assistant", "done")], store=store, context=restored_context)
            restored.restore_snapshot(snapshot)
            restored.apply_replies([HumanReply("c", approved=True)])
            self.assertEqual(AgentLoop().run(restored), "done")
            effects.assert_called_once()
            self.assertEqual(restored.state.tool_calls, 1)
            record_count = len(store.records(restored.state.task_id))
            restored.save()
            self.assertEqual(len(store.records(restored.state.task_id)), record_count)
            self.assertTrue(store.claim(restored.state.task_id))
            self.assertFalse(store.claim(restored.state.task_id))
            store.release(restored.state.task_id)
            self.assertTrue(store.claim(restored.state.task_id))
            store.release(restored.state.task_id)

    def test_interrupted_executing_call_never_replays(self):
        """执行中崩溃的副作用只允许人工核对，不能批准后重放。"""
        runtime, effects = self.make_runtime()
        pending_call = call()
        runtime.context.append(ChatMessage("assistant", tool_calls=[pending_call]))
        runtime.loop_state["tool_batch"] = {"calls": [pending_call], "states": {"c": {"status": "executing"}}}
        with self.assertRaises(RunPaused):
            ToolsLoop().run(runtime, [pending_call])
        effects.assert_not_called()
        runtime.apply_replies([HumanReply("verify:c", text="verified the file exists")])
        result = ToolsLoop().run(runtime, [pending_call])
        self.assertFalse(result[0].ok)
        self.assertIn("not replayed", result[0].content)
        messages = runtime.context.build()
        protocol_messages = [message.role for message in messages if message.role in {"assistant", "tool"}]
        self.assertEqual(protocol_messages, ["assistant", "tool"])
        self.assertFalse(any(message.content == "verified the file exists" for message in messages))
        effects.assert_not_called()

    def test_invalid_reply_batch_is_atomic_and_denied_policy_stays_denied(self):
        """无效回复不部分消费；审批后权限收窄不能绕过。"""
        runtime, effects = self.make_runtime([ChatMessage("assistant", tool_calls=[call()]), ChatMessage("assistant", "done")])
        with self.assertRaises(RunPaused):
            AgentLoop().run(runtime, "task")
        with self.assertRaises(ValueError):
            runtime.apply_replies([HumanReply("c", approved=True), HumanReply("unknown", approved=True)])
        self.assertEqual(len(runtime.pending_requests), 1)
        runtime.apply_replies([HumanReply("c", approved=True)])
        runtime.executor.policy = ToolPolicy(set())
        self.assertEqual(AgentLoop().run(runtime), "done")
        effects.assert_not_called()

    def test_default_without_pressure_does_not_summarize(self):
        """默认小历史不额外消耗维护模型请求。"""
        runtime, _ = self.make_runtime([ChatMessage("assistant", "answer")])
        runtime.context.append(ChatMessage("user", "old"))
        runtime.context.append(ChatMessage("assistant", "old answer"))
        self.assertEqual(AgentLoop().run(runtime, "task"), "answer")
        self.assertEqual(runtime.maintenance_calls, 0)

    def test_summary_is_tool_free_and_preserves_originals(self):
        """消息压力触发真实无工具总结，原始记录仍完整。"""
        context = ConversationContext("base", max_messages=8)
        for text in ["old one", "old two", "old three"]:
            context.append(ChatMessage("user", text))
            context.append(ChatMessage("assistant", "prior result"))
        runtime, _ = self.make_runtime([ChatMessage("assistant", "summary"), ChatMessage("assistant", "answer")], context=context)
        self.assertEqual(AgentLoop().run(runtime, "current"), "answer")
        self.assertEqual(runtime.maintenance_calls, 1)
        self.assertEqual(runtime.state.turns, 2)
        self.assertTrue(any(r["kind"] == "maintenance_result" for r in context.records()))
        self.assertTrue(any(r["payload"].get("content") == "old one" for r in context.records()))


if __name__ == "__main__":
    unittest.main()
