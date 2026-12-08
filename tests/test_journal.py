"""测试运行日志的文件写入、内容脱敏、异常记录和关闭行为。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dlong_agent.errors import AgentError
from dlong_agent.model import ChatMessage, LLMResponse, ScriptedProvider
from dlong_agent.orchestration import Agent, AgentConfig, StructuredRouter
from dlong_agent.orchestration.runtime.diagnostics import RunJournal
from dlong_agent.tool import ToolRegistry


class JournalTests(unittest.TestCase):
    """测试类：覆盖JournalTests相关行为。"""
    def test_separate_runs_metadata_only(self):
        """验证隔离、runs、metadata、仅：断言返回值、状态和关键调用参数符合预期。"""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            agent = Agent(ScriptedProvider([ChatMessage('assistant', 'private answer')] * 2),
                          ToolRegistry(), AgentConfig(workspace=root, log_dir=root / 'logs'))
            for _ in range(2):
                self.assertEqual(agent.run('private input'), 'private answer')
            files = list((root / 'logs').glob('*.jsonl'))
            self.assertEqual(len(files), 2)
            for file in files:
                text = file.read_text()
                self.assertNotIn('private input', text)
                self.assertNotIn('private answer', text)
                rows = [json.loads(line) for line in text.splitlines()]
                self.assertEqual(rows[0]['event'], 'task_start')
                self.assertEqual(rows[-1]['event'], 'task_end')
                self.assertEqual([r['seq'] for r in rows], list(range(1, len(rows) + 1)))
                self.assertEqual(file.stat().st_mode & 0o777, 0o600)

    def test_invalid_plan_reason_and_opt_in_raw(self):
        """验证无效、计划、reason、并、opt、in、raw：断言返回值、状态和关键调用参数符合预期。"""
        private = 'private model goal'
        plan = json.dumps({'steps': [{'id': 's', 'goal': private,
                                      'required_tool_group': ['unavailable'], 'depends_on': []}]})
        class Provider:
            """测试类：覆盖Provider相关行为。"""
            def __init__(self):
                """辅助构造或执行__init__所需的测试输入。"""
                self.calls = 0
            def complete_structured(self, messages, *, schema, name):
                """辅助构造或执行complete_structured所需的测试输入。"""
                self.calls += 1
                return LLMResponse(ChatMessage('assistant', '{"route":"complex_plan"}' if name == 'route_decision' else plan))
        for content in (False, True):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                provider = Provider()
                agent = Agent(provider, ToolRegistry(), AgentConfig(workspace=root, log_dir=root / 'logs', log_content=content, max_plan_repairs=0), router=StructuredRouter(provider))
                with self.assertRaisesRegex(AgentError, 'invalid structured plan'):
                    agent.run('private input')
                text = next((root / 'logs').glob('*.jsonl')).read_text()
                self.assertIn('plan requested unavailable tools', text)
                self.assertEqual(private in text, content)
                self.assertEqual(provider.calls, 2)
                rows = [json.loads(line) for line in text.splitlines()]
                failed = next(r for r in rows if r['event'] == 'task_failure')
                self.assertEqual([c['type'] for c in failed['error_chain']], ['AgentError', 'ValueError'])

    def test_redaction_and_bounds(self):
        """验证redaction、并、bounds：断言返回值、状态和关键调用参数符合预期。"""
        with tempfile.TemporaryDirectory() as d, patch.dict('os.environ', {'OPENAI_API_KEY': 'my-secret-key'}):
            journal = RunJournal(Path(d), 'test', content=True)
            journal.record('sample', payload={'nested': {'password': 'bad'}, 'arguments': '{"token":"bad2"}', 'value': 'my-secret-key Bearer abc sk-abcd ' + 'a' * 30000})
            journal.close()
            text = journal.path.read_text()
            for secret in ('my-secret-key', 'bad', 'bad2', 'Bearer abc', 'sk-abcd'):
                self.assertNotIn(secret, text)
            self.assertTrue(json.loads(text)['payload_truncated'])
            self.assertLess(len(text), 96000)

    def test_write_failure_does_not_change_answer(self):
        """验证write、失败、不会、not、change、answer：断言返回值、状态和关键调用参数符合预期。"""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            agent = Agent(ScriptedProvider([ChatMessage('assistant', 'done')]), ToolRegistry(),
                          AgentConfig(workspace=root, log_dir=root / 'logs'))
            with patch('dlong_agent.orchestration.runtime.diagnostics.os.open', side_effect=OSError('disk full')):
                with self.assertLogs('dlong_agent.orchestration.runtime.diagnostics', level='WARNING') as logs:
                    self.assertEqual(agent.run('hello'), 'done')
                self.assertEqual(len(logs.output), 1)
