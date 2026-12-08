"""ConversationContext 行为测试。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dlong_agent.errors import AgentError
from dlong_agent.model import ChatMessage
from dlong_agent.orchestration.context import ContextView, ConversationContext


class ConversationContextTests(unittest.TestCase):
    def make_context(self, **kwargs):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return ConversationContext("You are helpful.", Path(directory.name), **kwargs)

    def test_blocks_history_and_provider_items(self):
        context = self.make_context()
        context.set_block("project", "dlong")
        context.append(ChatMessage("user", "hello"))
        context.append(ChatMessage("assistant", "hi", provider_items=[{"id": "p1"}]))
        messages = context.build(view=ContextView(blocks=("project",), history="full"))
        self.assertEqual(messages[0].role, "system")
        self.assertIn("dlong", messages[1].content)
        self.assertEqual(messages[-1].provider_items, [{"id": "p1"}])

    def test_fork_isolates_messages_and_shares_records(self):
        context = self.make_context()
        context.append(ChatMessage("user", "parent"))
        child = context.fork("step-1", task="do step", dependencies={"x": 1})
        child.append(ChatMessage("assistant", "done"))
        self.assertNotIn("done", [m.content for m in context.build()])
        self.assertIn("done", [m.content for m in child.build()])
        self.assertEqual({r["scope"] for r in context.records()}, {"main", "step-1"})

    def test_snapshot_restore_and_from_snapshot(self):
        context = self.make_context()
        context.append(ChatMessage("user", "keep"))
        snapshot = context.snapshot()
        context.append(ChatMessage("assistant", "extra"))
        context.restore(snapshot)
        self.assertEqual([m.content for m in context.build(view=ContextView(blocks=())) if m.role != "system" and m.content], ["keep"])
        restored = ConversationContext.from_snapshot(snapshot)
        self.assertEqual(len(restored.records()), 1)
        self.assertEqual(json.loads(json.dumps(restored.snapshot()))["scope"], "main")

    def test_budget_drops_old_complete_turns_and_keeps_current_batch(self):
        context = self.make_context(max_messages=4, input_token_budget=100000)
        context.append(ChatMessage("user", "old"))
        context.append(ChatMessage("assistant", "old answer"))
        context.append(ChatMessage("user", "current"))
        context.append(ChatMessage("assistant", tool_calls=[{"id": "call-1"}]))
        context.append(ChatMessage("tool", "result", tool_call_id="call-1"))
        result = context.build(view=ContextView(blocks=()))
        self.assertEqual([m.content for m in result if m.role == "user"], ["current"])
        self.assertEqual(result[-1].tool_call_id, "call-1")

    def test_summary_candidates_and_apply_summary(self):
        context = self.make_context()
        context.append(ChatMessage("user", "old"))
        context.append(ChatMessage("assistant", "answer"))
        context.append(ChatMessage("user", "new"))
        candidate = context.summary_candidates()
        self.assertIsNotNone(candidate)
        context.apply_summary("old was answered", candidate["through_record_id"])
        self.assertIn("old was answered", context.build(view=ContextView(blocks=()))[1].content)
        self.assertEqual(len(context.records()), 3)

    def test_repeated_input_is_a_new_user_turn_after_assistant(self):
        context = self.make_context()
        context.append(ChatMessage("user", "again"))
        context.append(ChatMessage("assistant", "first answer"))
        result = context.build(view=ContextView(blocks=()), input_text="again")
        self.assertEqual([m.content for m in result if m.role == "user"], ["again", "again"])
        self.assertEqual(len(context.records()), 2)
        context.append(ChatMessage("user", "again"))
        result = context.build(view=ContextView(blocks=()), input_text="again")
        self.assertEqual([m.content for m in result if m.role == "user"], ["again", "again"])

    def test_raw_and_working_messages_are_deeply_isolated(self):
        context = self.make_context()
        message = ChatMessage("assistant", "answer", provider_items=[{"id": "original", "nested": [1]}])
        context.append(message)
        message.provider_items[0]["nested"].append(2)
        result = context.build(view=ContextView(blocks=()))
        result[-1].provider_items[0]["nested"].append(3)
        records = context.records()
        records[0]["payload"]["provider_items"][0]["nested"].append(4)
        self.assertEqual(context.records()[0]["payload"]["provider_items"][0]["nested"], [1])
        self.assertEqual(context.build(view=ContextView(blocks=()))[-1].provider_items[0]["nested"], [1])

    def test_restore_never_deletes_failure_records_or_reuses_ids(self):
        context = self.make_context()
        context.append(ChatMessage("user", "keep"))
        snapshot = context.snapshot()
        context.append(ChatMessage("assistant", "failed attempt"))
        context.append_record("failed", {"error": "timeout"})
        context.restore(snapshot)
        context.append(ChatMessage("assistant", "retry"))
        self.assertEqual([r["record_id"] for r in context.records()], [1, 2, 3, 4])
        self.assertEqual([r["record_id"] for r in context.records(after_id=2)], [3, 4])
        self.assertEqual([m.content for m in context.build(view=ContextView(blocks=()))], ["You are helpful.", "keep", "retry"])

    def test_current_task_can_summarize_old_batches_without_losing_goal(self):
        context = self.make_context()
        context.append(ChatMessage("user", "Do task with constraints"))
        context.append(ChatMessage("assistant", tool_calls=[{"id": "a"}]))
        context.append(ChatMessage("tool", "old output", tool_call_id="a"))
        context.append(ChatMessage("assistant", tool_calls=[{"id": "b"}]))
        context.append(ChatMessage("tool", "new output", tool_call_id="b"))
        candidate = context.summary_candidates()
        self.assertEqual(candidate["through_record_id"], 3)
        self.assertEqual([m["role"] for m in candidate["messages"]], ["assistant", "tool"])
        context.apply_summary("first batch completed", 3)
        result = context.build(view=ContextView(blocks=()))
        self.assertIn("Do task with constraints", [m.content for m in result])
        self.assertEqual(result[-1].tool_call_id, "b")
        self.assertEqual(len(context.records()), 5)

    def test_summary_cannot_split_batch_or_summarize_current_goal(self):
        context = self.make_context()
        context.append(ChatMessage("user", "goal"))
        context.append(ChatMessage("assistant", tool_calls=[{"id": "a"}, {"id": "b"}]))
        context.append(ChatMessage("tool", "A", tool_call_id="a"))
        context.append(ChatMessage("tool", "B", tool_call_id="b"))
        context.append(ChatMessage("assistant", "done"))
        with self.assertRaises(ValueError):
            context.apply_summary("not complete", 3)
        with self.assertRaises(ValueError):
            context.apply_summary("goal", 1)
        context.apply_summary("batch done", 4)
        self.assertEqual(context.build(view=ContextView(blocks=()))[-1].content, "done")

    def test_long_current_turn_requires_summary_before_dropping_evidence(self):
        context = self.make_context(max_messages=5)
        context.append(ChatMessage("user", "goal"))
        for call_id in ("a", "b", "c"):
            context.append(ChatMessage("assistant", tool_calls=[{"id": call_id}]))
            context.append(ChatMessage("tool", "deployed successfully; NEVER retry" if call_id == "a" else call_id, tool_call_id=call_id))
        with self.assertRaises(AgentError):
            context.build(view=ContextView(blocks=()))
        candidate = context.summary_candidates()
        self.assertEqual(candidate["through_record_id"], 5)
        context.apply_summary("Already deployed successfully; NEVER retry. Checked b.", 5)
        result = context.build(view=ContextView(blocks=()))
        self.assertIn("NEVER retry", result[1].content)
        self.assertEqual([m.content for m in result if m.role == "user" and m.content == "goal"], ["goal"])
        self.assertEqual([m.tool_call_id for m in result if m.role == "tool"], ["c"])
        self.assertEqual(len(context.records()), 7)

    def test_old_output_compaction_preserves_latest_batch_and_raw(self):
        context = self.make_context(compact_tool_output_chars=100)
        context.append(ChatMessage("user", "goal"))
        context.append(ChatMessage("assistant", tool_calls=[{"id": "a"}]))
        context.append(ChatMessage("tool", "A" * 500, tool_call_id="a"))
        context.append(ChatMessage("assistant", "old task complete"))
        context.append(ChatMessage("user", "new task"))
        context.append(ChatMessage("assistant", tool_calls=[{"id": "b"}]))
        context.append(ChatMessage("tool", "B" * 500, tool_call_id="b"))
        result = context.build(view=ContextView(blocks=()))
        self.assertIn("[COMPACTED:", result[3].content)
        self.assertEqual(result[-1].content, "B" * 500)
        self.assertEqual(context.records()[2]["payload"]["content"], "A" * 500)

    def test_native_tool_items_are_never_compacted(self):
        context = self.make_context(compact_tool_output_chars=100)
        context.append(ChatMessage("user", "goal"))
        context.append(ChatMessage("assistant", tool_calls=[{"id": "a"}]))
        context.append(ChatMessage("tool", "A" * 500, tool_call_id="a", provider_items=[{"type": "native", "value": "A" * 500}]))
        context.append(ChatMessage("assistant", "done"))
        result = context.build(view=ContextView(blocks=()))
        self.assertEqual(result[3].content, "A" * 500)
        self.assertEqual(result[3].provider_items[0]["value"], "A" * 500)

    def test_tool_schema_is_counted_and_current_goal_not_truncated(self):
        context = self.make_context(input_token_budget=500)
        context.append(ChatMessage("user", "goal"))
        self.assertEqual(context.build(view=ContextView(blocks=()))[-1].content, "goal")
        with self.assertRaises(AgentError):
            context.build(view=ContextView(blocks=()), tools=[{"description": "X" * 5000}])
        self.assertEqual(context.records()[0]["payload"]["content"], "goal")

    def test_for_scope_restores_existing_fork_without_duplicate_task(self):
        context = self.make_context()
        child = context.fork("step", task="step goal", dependencies={})
        child.append(ChatMessage("assistant", "progress"))
        restored = ConversationContext.from_snapshot(context.snapshot())
        step = restored.for_scope("step")
        self.assertEqual([m.content for m in step.build(view=ContextView(blocks=()))], ["You are helpful.", "step goal", "progress"])
        step.append(ChatMessage("assistant", "done"))
        self.assertEqual(restored.records()[-1]["scope"], "step")

    def test_text_view_projects_old_turn_without_tools_or_provider_data(self):
        context = self.make_context()
        context.append(ChatMessage("user", "old"))
        context.append(ChatMessage("assistant", tool_calls=[{"id": "a"}], provider_items=[{"type": "native"}]))
        context.append(ChatMessage("tool", "raw tool output", tool_call_id="a"))
        context.append(ChatMessage("assistant", "answer", provider_items=[{"type": "native"}]))
        result = context.build(view=ContextView(blocks=(), history="text"), input_text="new")
        self.assertEqual([(m.role, m.content) for m in result], [("system", "You are helpful."), ("user", "old"), ("assistant", "answer"), ("user", "new")])
        self.assertTrue(all(not m.provider_items and not m.tool_calls for m in result))

    def test_human_reply_constraints_survive_summary_in_same_task(self):
        context = self.make_context(max_messages=6)
        context.append(ChatMessage("user", "Deploy only to staging, never production"))
        context.append(ChatMessage("assistant", tool_calls=[{"id": "a"}]))
        context.append(ChatMessage("tool", "deployed; NEVER retry", tool_call_id="a"))
        context.append(ChatMessage("user", "Use region eu-west, keep backup",), kind="human_reply")
        context.append(ChatMessage("assistant", tool_calls=[{"id": "b"}]))
        context.append(ChatMessage("tool", "backup retained", tool_call_id="b"))
        context.append(ChatMessage("assistant", tool_calls=[{"id": "c"}]))
        context.append(ChatMessage("tool", "verified", tool_call_id="c"))
        with self.assertRaises(AgentError):
            context.build(view=ContextView(blocks=()))
        candidate = context.summary_candidates()
        self.assertTrue(all(message["role"] != "user" for message in candidate["messages"]))
        context.apply_summary("Deployed to staging; NEVER retry. Backup retained.", candidate["through_record_id"])
        result = context.build(view=ContextView(blocks=()))
        users = [m.content for m in result if m.role == "user"]
        self.assertIn("Deploy only to staging, never production", users)
        self.assertIn("Use region eu-west, keep backup", users)
        self.assertEqual([m.tool_call_id for m in result if m.role == "tool"], ["c"])
        snapshot = context.snapshot()
        self.assertEqual(snapshot["scopes"]["main"]["messages"][1]["kind"], "human_reply")
        self.assertEqual(len(context.records()), 8)

    def test_fork_goal_and_human_reply_are_pinned_during_summary(self):
        parent = self.make_context(max_messages=6)
        context = parent.fork("step", task="Never change production", dependencies={})
        context.append(ChatMessage("assistant", tool_calls=[{"id": "a"}]))
        context.append(ChatMessage("tool", "done", tool_call_id="a"))
        context.append(ChatMessage("user", "Keep backup",), kind="human_reply")
        context.append(ChatMessage("assistant", tool_calls=[{"id": "b"}]))
        context.append(ChatMessage("tool", "verified", tool_call_id="b"))
        with self.assertRaises(AgentError):
            context.build(view=ContextView(blocks=()))
        context.apply_summary("a completed", context.summary_candidates()["through_record_id"])
        result = context.build(view=ContextView(blocks=()))
        self.assertIn("Never change production", [m.content for m in result])
        self.assertIn("Keep backup", [m.content for m in result])

    def test_old_task_trimming_is_explicit_and_keeps_current_evidence(self):
        context = self.make_context(max_messages=4)
        context.append(ChatMessage("user", "old task"))
        context.append(ChatMessage("assistant", "old answer"))
        context.append(ChatMessage("user", "current goal"))
        context.append(ChatMessage("assistant", tool_calls=[{"id": "c"}]))
        context.append(ChatMessage("tool", "current evidence", tool_call_id="c"))
        result = context.build(view=ContextView(blocks=()))
        self.assertIn("[omitted context:", result[0].content)
        self.assertEqual(result[-1].content, "current evidence")
        self.assertEqual(len(context.records()), 5)

    def test_restore_removes_future_scope_and_allows_refork(self):
        context = self.make_context()
        checkpoint = context.snapshot()
        child = context.fork("step", task="first attempt", dependencies={})
        child.append(ChatMessage("assistant", "failed attempt"))
        context.restore(checkpoint)
        with self.assertRaises(ValueError):
            context.for_scope("step")
        retried = context.fork("step", task="retry goal", dependencies={})
        self.assertEqual(retried.build(view=ContextView(blocks=()))[-1].content, "retry goal")
        self.assertEqual(len(context.records()), 1)


if __name__ == "__main__":
    unittest.main()
