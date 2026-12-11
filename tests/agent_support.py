"""新内核测试共享的确定性模型与路由替身。"""
from unittest.mock import Mock

from dlong_agent import ChatMessage, LLMResponse


class FakeModel:
    """顺序回放预设响应；记录 complete 与 complete_structured 调用。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, messages, tools=None, **options):
        self.calls.append(
            {"type": "complete", "messages": list(messages), "tools": tools, "options": options}
        )
        item = self.responses.pop(0)
        message = item if isinstance(item, ChatMessage) else ChatMessage("assistant", str(item))
        return LLMResponse(message)

    def complete_structured(self, messages, *, schema, name):
        self.calls.append({"type": "structured", "messages": list(messages), "name": name})
        item = self.responses.pop(0)
        message = item if isinstance(item, ChatMessage) else ChatMessage("assistant", str(item))
        return LLMResponse(message)




def tool_call(call_id="c1", name="effect", arguments=None):
    """构造一条工具调用助手消息。"""
    import json

    return ChatMessage(
        "assistant",
        tool_calls=[
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments or {})},
            }
        ],
    )
