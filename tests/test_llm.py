import unittest
from unittest.mock import Mock

from dlong_agent.orchestration import Agent
from dlong_agent.model import ChatMessage, OpenAICompatibleProvider, ProviderFactory
from dlong_agent.tool import Tool, ToolRegistry
from dlong_agent.errors import ConfigurationError


def response(body):
    value = Mock()
    value.model_dump.return_value = body
    return value


class ProviderTests(unittest.TestCase):
    def test_responses_tool_round_trip(self):
        client = Mock()
        output = [
            {"type": "reasoning", "id": "r1", "summary": []},
            {"type": "function_call", "id": "fc1", "call_id": "call1", "name": "echo", "arguments": '{"text":"hello"}'},
        ]
        client.responses.create.side_effect = [
            response({"status": "completed", "output": output}),
            response({"status": "completed", "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}]}),
        ]
        provider = OpenAICompatibleProvider(model="test", api="responses", client=client)
        tools = ToolRegistry()
        tools.register(Tool("echo", "Echo", {"type": "object"}, lambda ctx, args: args))
        self.assertEqual(Agent(provider, tools).run("hello"), "done")
        first, second = client.responses.create.call_args_list
        self.assertEqual(first.kwargs["tools"][0]["name"], "echo")
        self.assertFalse(first.kwargs["tools"][0]["strict"])
        self.assertFalse(first.kwargs["store"])
        self.assertIn(output[0], second.kwargs["input"])
        self.assertIn(output[1], second.kwargs["input"])
        tool_output = second.kwargs["input"][-1]
        self.assertEqual(tool_output["type"], "function_call_output")
        self.assertEqual(tool_output["call_id"], "call1")
        self.assertIn("hello", tool_output["output"])

    def test_chat_completion(self):
        client = Mock()
        client.chat.completions.create.return_value = response({"choices": [{"message": {"content": "hello"}}]})
        provider = OpenAICompatibleProvider(model="test", api="chat-completions", client=client)
        self.assertEqual(provider.complete([ChatMessage("user", "hi")]).message.content, "hello")
        self.assertEqual(client.chat.completions.create.call_args.kwargs["messages"], [{"role": "user", "content": "hi"}])
        client.responses.create.assert_not_called()

    def test_chat_tool_calls(self):
        client = Mock()
        calls = [{"id": "c1", "type": "function", "function": {"name": "echo", "arguments": "{}"}}]
        client.chat.completions.create.return_value = response({"choices": [{"message": {"tool_calls": calls}}]})
        result = OpenAICompatibleProvider(model="test", api="chat-completions", client=client).complete([])
        self.assertEqual(result.message.tool_calls, calls)

    def test_empty_response_rejected(self):
        client = Mock()
        client.responses.create.return_value = response({"status": "completed", "output": []})
        with self.assertRaises(ConfigurationError):
            OpenAICompatibleProvider(model="test", api="responses", client=client).complete([])

    def test_factory(self):
        provider = ProviderFactory().create("openai", model="test", api="responses", client=Mock())
        self.assertEqual(provider.api, "responses")

    def test_invalid_api(self):
        with self.assertRaises(ConfigurationError):
            OpenAICompatibleProvider(model="test", api="invalid", client=Mock())

    def test_default_responses_http_path(self):
        import json
        import httpx
        from openai import OpenAI

        requests = []
        def handle(request):
            requests.append(request)
            return httpx.Response(200, json={
                "id": "resp_test", "object": "response", "created_at": 0,
                "model": "test", "status": "completed",
                "output": [{"id": "msg_test", "type": "message", "role": "assistant",
                            "status": "completed", "content": [{"type": "output_text", "text": "hello", "annotations": []}]}],
            })

        with OpenAI(api_key="test-only", base_url="https://gateway.example/api/deepwiki/gateway/codex/v1",
                    http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
            provider = OpenAICompatibleProvider(model="test", client=client)
            self.assertEqual(provider.complete([ChatMessage("user", "hi")]).message.content, "hello")
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].url.path, "/api/deepwiki/gateway/codex/v1/responses")
        body = json.loads(requests[0].content)
        self.assertIn("input", body)
        self.assertNotIn("messages", body)
