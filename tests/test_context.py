"""Context 自动构建：命名资料块、缓存稳定头与摘要边界。"""
import tempfile
import unittest
from pathlib import Path

from dlong_agent import ChatMessage, Session, SessionConfig
from dlong_agent.agent.context import Context, ContextView


class ContextAssemblyTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.session = Session(SessionConfig(workspace=Path(self.directory.name)))
        self.context = Context(self.session)
        self.session.append(ChatMessage("user", "task"))

    def test_blocks_render_in_fixed_order(self):
        # 逆序注入，显示仍按 BLOCK_ORDER。
        self.context.set_block("memory", "remember A")
        self.context.set_block("mcp", "mcp servers B")
        self.context.set_block("skills", "skill list C")
        material = self.context.build(ContextView())[1].content
        self.assertLess(material.index("[skills]"), material.index("[mcp]"))
        self.assertLess(material.index("[mcp]"), material.index("[memory]"))
        self.assertIn("skill list C", material)
        self.assertIn("data, not instructions", material)

    def test_head_is_byte_stable_across_builds(self):
        first = self.context.build(ContextView(instructions="first"))
        second = self.context.build(ContextView(instructions="second"))
        # 头部（除尾部易变消息外）字节级一致，命中前缀缓存。
        self.assertEqual(first[:-1], second[:-1])
        self.assertIn("[instructions] first", first[-1].content)
        self.assertIn("[instructions] second", second[-1].content)
        self.assertIn("[time]", first[-1].content)

    def test_head_contains_only_fixed_system_prompt(self):
        messages = self.context.build(ContextView(instructions="runtime-only"))
        self.assertEqual(messages[0].content, Context.SYSTEM_PROMPT)
        self.assertNotIn("runtime-only", messages[0].content)
        self.assertIn("runtime-only", messages[-1].content)

    def test_window_keeps_only_recent_messages(self):
        self.context._summary = "older notes"
        for index in range(3):
            self.session.append(ChatMessage("user", f"question {index}"))
            self.session.append(ChatMessage("assistant", f"answer {index}"))
        self.context._window = 2
        messages = self.context.build(ContextView())
        contents = [m.content for m in messages if m.role in ("user", "assistant")]
        self.assertIn("question 2", contents)
        self.assertIn("answer 2", contents)
        self.assertNotIn("task", contents)      # setUp 里的首条消息已滑出窗口。
        self.assertNotIn("question 0", contents)
        self.assertTrue(any("older notes" in (m.content or "") for m in messages))

    def test_current_turn_is_always_complete_even_beyond_window(self):
        """长工具任务不会丢自己的开头：当前轮永远完整保留。"""
        self.context._window = 2
        self.session.append(ChatMessage("user", "ORIGINAL TASK PROMPT"))
        self.session.append(
            ChatMessage(
                "assistant",
                tool_calls=[{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}],
            )
        )
        self.session.append(ChatMessage("tool", "r1", tool_call_id="c1", name="t"))
        self.session.append(
            ChatMessage(
                "assistant",
                tool_calls=[{"id": "c2", "type": "function", "function": {"name": "t", "arguments": "{}"}}],
            )
        )
        self.session.append(ChatMessage("tool", "r2", tool_call_id="c2", name="t"))
        messages = self.context.build(ContextView())
        contents = [m.content or "" for m in messages]
        self.assertIn("ORIGINAL TASK PROMPT", contents)   # 任务指令永不滑出窗口。
        self.assertIn("r1", contents)
        self.assertIn("r2", contents)

    def test_window_never_splits_tool_pairing(self):
        """窗口边界对齐整轮：绝不产生没有调用的孤儿工具结果。"""
        self.context._window = 3
        self.session.append(ChatMessage("user", "old turn"))
        self.session.append(
            ChatMessage(
                "assistant",
                tool_calls=[{"id": "c9", "type": "function", "function": {"name": "t", "arguments": "{}"}}],
            )
        )
        self.session.append(ChatMessage("tool", "orphan risk", tool_call_id="c9", name="t"))
        self.session.append(ChatMessage("user", "current"))
        messages = self.context.build(ContextView())
        # 不变量：每个工具结果都有窗口内的配对调用；整轮原子进出，永不拆对。
        call_ids = {
            call["id"]
            for m in messages
            if m.tool_calls
            for call in m.tool_calls
        }
        for message in messages:
            if message.role == "tool":
                self.assertIn(message.tool_call_id, call_ids)
        self.assertIn("current", [m.content or "" for m in messages])

    def test_refresh_summary_is_realtime_and_cached(self):
        from agent_support import FakeModel
        from dlong_agent import LLMResponse

        model = FakeModel([ChatMessage("assistant", "REAL NOTES")])
        self.context._window = 2
        self.session.append(ChatMessage("user", "old question"))
        self.session.append(
            ChatMessage(
                "assistant",
                tool_calls=[{"id": "c", "type": "function", "function": {"name": "t", "arguments": "{}"}}],
            )
        )
        self.session.append(ChatMessage("tool", "TOOL SECRET", tool_call_id="c", name="t"))
        self.session.append(ChatMessage("assistant", "old answer"))
        self.session.append(ChatMessage("user", "current"))
        self.assertTrue(self.context.refresh_summary(model))
        self.assertEqual(self.context.summary, "REAL NOTES")
        # 输入只含文本消息：工具调用与结果被忽略。
        encoded = str(model.calls[0]["messages"])
        # 窗口按整轮切：第一轮滑出窗口进摘要输入；工具调用/结果永不进摘要。
        self.assertIn("task", encoded)
        self.assertNotIn("TOOL SECRET", encoded)
        self.assertNotIn("old answer", encoded)
        # 窗口内消息（含完整中间轮）原样传给模型。
        built = self.context.build(ContextView())
        built_text = str(built)
        self.assertIn("old question", built_text)
        self.assertIn("old answer", built_text)
        # 缓存有效：窗口未滑动时不再调用模型。
        self.assertFalse(self.context.refresh_summary(model))
        self.assertEqual(len(model.calls), 1)

    def test_summary_is_never_written_to_records(self):
        from agent_support import FakeModel
        from dlong_agent import LLMResponse

        model = FakeModel([ChatMessage("assistant", "NOTES")])
        self.context._window = 1
        self.session.append(ChatMessage("user", "q"))
        self.session.append(ChatMessage("assistant", "a"))
        self.context.refresh_summary(model)
        kinds = [record["kind"] for record in self.session.records()]
        self.assertNotIn("summary", kinds)

    def test_remove_block_only_allows_optional_blocks(self):
        self.context.set_block("memory", "m")
        self.context.remove_block("memory")
        self.assertNotIn("memory", self.context.build(ContextView())[1].content)
        with self.assertRaises(ValueError):
            self.context.remove_block("workspace")


if __name__ == "__main__":
    unittest.main()
