from config_support import cli_config
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from unittest.mock import Mock, patch

from dlong_agent.errors import AgentError, ConfigurationError
from dlong_agent.model import ChatMessage, LLMResponse, OpenAICompatibleProvider, ScriptedProvider
from dlong_agent.orchestration import Agent, AgentConfig, ContextView, ConversationContext, StructuredRouter, RouteTarget, RouteDecision
from dlong_agent.orchestration.routing.router import ROUTE_SCHEMA
from dlong_agent.tool import Tool, ToolRegistry


def answer(text="done"):
    """构造助手文本消息。"""
    return LLMResponse(ChatMessage("assistant", text))


def call(name="effect", count=1):
    """构造工具调用载荷。"""
    return LLMResponse(ChatMessage("assistant", tool_calls=[
        {"id": f"c{i}", "function": {"name": name, "arguments": "{}"}} for i in range(count)]))


def router_for(route):
    """创建测试路由器。"""
    provider = Mock()
    provider.complete_structured.return_value = answer(json.dumps({"route": route}))
    return StructuredRouter(provider)


def sdk_response(body):
    """构造 SDK 风格响应。"""
    result = Mock()
    result.model_dump.return_value = body
    return result


class StructuredAPITests(unittest.TestCase):
    """结构化路由 API 响应校验测试。"""
    def test_schema_payload_both_apis(self):
        for api in ("responses", "chat-completions"):
            with self.subTest(api=api):
                client = Mock()
                text = '{"route":"direct_chat"}'
                client.chat.completions.create.return_value = sdk_response({"choices": [{"finish_reason": "stop", "message": {"content": text}}]})
                client.responses.create.return_value = sdk_response({"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}]})
                router = StructuredRouter(OpenAICompatibleProvider(model="fast", api=api, client=client))
                self.assertEqual(router.decide("hi", ConversationContext("base")).route, RouteTarget.DIRECT_CHAT)
                create = client.responses.create if api == "responses" else client.chat.completions.create
                payload = create.call_args.kwargs
                self.assertNotIn("tools", payload)
                if api == "responses":
                    spec = payload["text"]["format"]
                    self.assertEqual(spec["type"], "json_schema")
                else:
                    self.assertEqual(payload["response_format"]["type"], "json_schema")
                    spec = payload["response_format"]["json_schema"]
                self.assertIs(spec["strict"], True)
                self.assertEqual(spec["schema"], ROUTE_SCHEMA)
                self.assertEqual(payload["model"], "fast")

    def test_refusal_and_incomplete_rejected_even_with_valid_text(self):
        text = '{"route":"single_tool"}'
        bodies = [
            ("chat-completions", {"choices": [{"message": {"content": text, "refusal": "no"}}]}),
            ("chat-completions", {"choices": [{"finish_reason": "length", "message": {"content": text}}]}),
            ("responses", {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": text}, {"type": "refusal", "refusal": "no"}]}]}),
            ("responses", {"status": "incomplete", "output": []}),
        ]
        for api, body in bodies:
            client = Mock()
            create = client.responses.create if api == "responses" else client.chat.completions.create
            create.return_value = sdk_response(body)
            with self.subTest(api=api, body=body), self.assertRaises(AgentError):
                StructuredRouter(OpenAICompatibleProvider(model="fast", api=api, client=client)).decide("hi", ConversationContext("base"))


class RouterTests(unittest.TestCase):
    """路由器选择、历史和工具门控测试。"""
    def test_enum_exact(self):
        self.assertEqual({r.value for r in RouteTarget}, {"direct_chat", "single_tool", "complex_plan", "clarify"})
        for route in RouteTarget:
            self.assertEqual(router_for(route.value).decide("hi", ConversationContext("base")), RouteDecision(route))

    def test_strict_local_validation(self):
        invalid = ['{}', '[]', 'null', '"direct_chat"', '{"route":null}', '{"route":1}',
                   '{"route":"DIRECT_CHAT"}', '{"route":"bad"}', '{"route":"direct_chat","reason":"x"}',
                   '{"route":"direct_chat","route":"single_tool"}', '```json\n{}\n```', 'not json']
        for text in invalid:
            router = router_for("direct_chat")
            router.provider.complete_structured.return_value = answer(text)
            with self.subTest(text=text), self.assertRaises(AgentError):
                router.decide("hi", ConversationContext("base"))
        router.provider.complete_structured.return_value = call()
        with self.assertRaises(AgentError):
            router.decide("hi", ConversationContext("base"))

    def test_bounded_history(self):
        """路由只读最近两轮文本，最新目标不能被静默截断。"""
        router = router_for("direct_chat")
        context = ConversationContext("base")
        for user, response in (("OLD_TURN_SECRET", "old"), ("u" * 5000, "a" * 5000), ("last", "last")):
            context.append(ChatMessage("user", user))
            context.append(ChatMessage("assistant", response))
        original = context.snapshot()
        router.decide("c" * 20000, context)
        messages = router.provider.complete_structured.call_args.args[0]
        self.assertEqual([m.role for m in messages], ["system", "user", "user", "assistant", "user", "assistant", "user"])
        self.assertEqual(messages[-1].content, "c" * 20000)
        self.assertEqual(messages[2].content, "u" * 5000)
        self.assertNotIn("OLD_TURN_SECRET", repr(messages))
        self.assertEqual(context.snapshot(), original)
        context.input_token_budget = 100
        with self.assertRaisesRegex(AgentError, "预算"):
            router.decide("c" * 20000, context)



class RouteExecutionTests(unittest.TestCase):
    """路由执行与失败隔离测试。"""
    def setUp(self):
        """测试辅助函数。"""
        self.handler = Mock(return_value="TOOL_RESULT_SECRET")
        self.tools = ToolRegistry()
        self.tools.register(Tool("effect", "Effect", {}, self.handler))

    def agent(self, route, responses, **kwargs):
        """测试辅助函数。"""
        provider = Mock(wraps=ScriptedProvider(responses))
        return Agent(provider, self.tools, router=router_for(route), **kwargs)

    def test_no_tools_and_clarification_instruction(self):
        for route in ("direct_chat", "clarify"):
            agent = self.agent(route, [answer()], config=AgentConfig())
            result = agent.start("hi")
            if route == "clarify":
                self.assertEqual(result.status, "waiting_input")
                self.assertIsNone(result.output)
                self.assertEqual(result.requests[0].kind, "clarify")
                self.assertEqual(result.requests[0].prompt, "done")
            else:
                self.assertEqual(result.status, "completed")
                self.assertEqual(result.output, "done")
            messages, definitions = agent.provider.complete.call_args.args
            self.assertEqual(definitions, [])
            if route == "clarify":
                self.assertIn("Ask a clarification question", messages[0].content)
            for tool in ("effect", "update_plan"):
                agent = self.agent(route, [call(tool)])
                with self.assertRaises(AgentError):
                    agent.run("hi")
                self.assertEqual(agent.state.tool_calls, 0)
        self.handler.assert_not_called()

    def test_single_tool_synthesis_and_budget(self):
        agent = self.agent("single_tool", [call(), answer()])
        self.assertEqual(agent.run("task"), "done")
        self.assertEqual(self.handler.call_count, 1)
        first, second = agent.provider.complete.call_args_list
        self.assertEqual([d["function"]["name"] for d in first.args[1]], ["effect"])
        self.assertEqual(second.args[1], [])
        self.handler.reset_mock()
        agent = self.agent("single_tool", [call(count=2), answer()])
        self.assertEqual(agent.run("compare A B"), "done")
        self.assertEqual(self.handler.call_count, 2)
        self.handler.reset_mock()
        agent = self.agent("single_tool", [call(), call()])
        with self.assertRaisesRegex(AgentError, "tool-free synthesis"):
            agent.run("task")
        self.assertEqual(self.handler.call_count, 1)
        self.handler.reset_mock()
        agent = self.agent("single_tool", [call("update_plan"), answer()])
        self.assertEqual(agent.run("task"), "done")
        self.handler.assert_not_called()

    def test_complex_plan_gate_and_success(self):
        agent = self.agent("complex_plan", [call(), answer()], config=AgentConfig())
        with self.assertRaisesRegex(AgentError, "structured planner"):
            agent.run("task")
        self.handler.assert_not_called()
        agent = self.agent("complex_plan", [answer("artifact"), answer()])
        agent.provider.complete_structured = Mock(return_value=answer(json.dumps({"steps": [{
            "id": "1", "goal": "reason conceptually", "required_tool_group": [], "depends_on": []}]})))
        self.assertEqual(agent.run("task"), "done")
        agent.provider.complete_structured.assert_called_once()
        self.assertEqual(agent.provider.complete.call_count, 2)

    def test_routing_failure_never_runs_main_or_tools(self):
        for failure in (RuntimeError("SECRET"), ValueError("invalid")):
            agent = self.agent("single_tool", [call()])
            agent.router.provider.complete_structured.side_effect = failure
            with self.assertRaisesRegex(AgentError, "structured routing failed") as error:
                agent.run("task")
            self.assertNotIn("SECRET", str(error.exception))
            agent.provider.complete.assert_not_called()
            self.assertEqual(len(agent.context.build(view=ContextView(blocks=()))), 1)
        self.handler.assert_not_called()

    def test_history_excludes_tool_logs_and_failed_turns(self):
        tool_message = call()
        tool_message.message.content = "INTERMEDIATE_SECRET"
        tool_message.message.provider_items = [{"type": "reasoning", "encrypted_content": "PROVIDER_SECRET"}]
        agent = self.agent("single_tool", [tool_message, answer("final"), answer("second"), call("update_plan"), call("update_plan"), answer("third")])
        agent.run("first")
        agent.run("second")
        with self.assertRaises(AgentError):
            agent.run("FAILED_INPUT")
        agent.run("third")
        messages = agent.router.provider.complete_structured.call_args.args[0]
        encoded = repr(messages)
        for secret in ("TOOL_RESULT_SECRET", "INTERMEDIATE_SECRET", "PROVIDER_SECRET", "FAILED_INPUT", "tool_calls=["):
            self.assertNotIn(secret, encoded)
        history = [(message.role, message.content) for message in messages[2:-1]]
        self.assertEqual(history, [("user", "first"), ("assistant", "final"), ("user", "second"), ("assistant", "second")])
        self.assertEqual(messages[-1].content, "third")

    def test_no_router_unchanged_and_run_policy_not_sticky(self):
        agent = Agent(ScriptedProvider([call(count=2), answer()]), self.tools, AgentConfig())
        self.assertEqual(agent.run("task"), "done")
        self.assertEqual(self.handler.call_count, 2)
        self.handler.reset_mock()
        agent = self.agent("direct_chat", [answer(), call(), answer()])
        agent.run("hello")
        agent.router = router_for("single_tool")
        agent.run("task")
        self.assertEqual(self.handler.call_count, 1)
        self.assertEqual(agent.config.max_turns, 15)


class RouterCLITests(unittest.TestCase):
    """路由命令行行为测试。"""
    def test_one_provider_for_routing_and_execution(self):
        from dlong_agent.cli import main
        cases = [
            ("", "gpt-5.5", "https://api.openai.com/v1", "responses", True),
            ('[model]\nmodel = "unified"\nbase_url = "https://gateway.test/v1"\napi = "chat-completions"\nno_temperature = true',
             "unified", "https://gateway.test/v1", "chat-completions", False),
        ]
        for flags, model, base_url, api, temperature in cases:
            with self.subTest(flags=flags), patch("sys.argv", ["dlong-agent", "hi"]), \
                 patch.dict("os.environ", {"OPENAI_API_KEY": "secret"}, clear=True), cli_config(flags), \
                 patch("dlong_agent.cli.ProviderFactory.create") as factory, \
                 patch("dlong_agent.cli.Agent") as agent, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                agent.return_value.run.return_value = "ok"
                main()
                factory.assert_called_once_with(
                    "openai", model=model, base_url=base_url, api=api,
                    supports_temperature=temperature,
                )
                self.assertIs(agent.call_args.args[0], factory.return_value)
                self.assertIs(agent.call_args.kwargs["router"].provider, factory.return_value)

