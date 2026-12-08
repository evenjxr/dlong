import io
import json
import os
import shlex
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from jsonschema.exceptions import SchemaError
from dlong_agent.errors import ToolExecutionError
from dlong_agent.tool import Tool, ToolContext, ToolRegistry, builtin_tools
from dlong_agent.orchestration.runtime.tool_executor import ToolExecutor
from dlong_agent.orchestration.runtime.permissions import ToolPolicy


class ToolSafetyTests(unittest.TestCase):
    """工具参数校验、边界和安全行为测试。"""
    def setUp(self):
        """测试辅助函数。"""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.ctx = ToolContext(self.root)
        self.tools = builtin_tools()
        self.executor = ToolExecutor(self.tools, self.ctx, ToolPolicy())

    def invoke(self, name, **args):
        """调用工具并返回结果。"""
        return self.tools.invoke(name, self.ctx, args)

    def test_schema_validation_before_effects(self):
        """验证模式校验之前副作用，并断言相关结果、异常、预算或副作用符合预期。"""
        for args in ({'path': 'new', 'content': 'x', 'overwrite': 'false'},
                     {'path': 'new', 'content': 'x', 'unexpected': 1},
                     {'path': 'new', 'content': 'x' * 200001}):
            with self.assertRaises(ToolExecutionError):
                self.invoke('write_file', **args)
        self.assertFalse((self.root / 'new').exists())
        for tool, args in [('read_file', {'path': 'new', 'max_chars': True}),
                           ('shell', {'command': 'touch new', 'timeout': True})]:
            with self.assertRaises(ToolExecutionError):
                self.invoke(tool, **args)
        self.assertFalse((self.root / 'new').exists())

    def test_invalid_schema_and_remote_reference(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        registry = ToolRegistry()
        with self.assertRaises(SchemaError):
            registry.register(Tool('bad', '', {'type': 'imaginary'}, lambda c, a: None))
        with self.assertRaises(ValueError):
            registry.register(Tool('bad', '', {'$ref': 'https://example.org/schema'}, lambda c, a: None))
        # Full JSON Schema features, not merely shallow type checking.
        registry.register(Tool('nested', '', {'type': 'object', 'properties': {
            'x': {'allOf': [{'type': 'integer'}, {'minimum': 2}]}}, 'required': ['x']}, lambda c, a: a))
        with self.assertRaises(ToolExecutionError):
            registry.invoke('nested', self.ctx, {'x': 1})

    def test_bounded_read(self):
        """验证有界读取，并断言相关结果、异常、预算或副作用符合预期。"""
        target = self.root / 'data'
        target.write_text('a' * 100)
        class Bounded(io.StringIO):
            """有界读取辅助工具。"""
            def read(inner, size=-1):
                """读取有界数据。"""
                self.assertEqual(size, 11)
                return super().read(size)
        with patch.object(Path, 'open', return_value=Bounded('a' * 100)):
            result = self.invoke('read_file', path='data', max_chars=10)
        self.assertEqual(result['content'], 'a' * 10)
        self.assertTrue(result['truncated'])

    def test_atomic_write_no_clobber_and_replace(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        self.invoke('write_file', path='nested/file', content='original')
        with self.assertRaises(ToolExecutionError):
            self.invoke('write_file', path='nested/file', content='replacement')
        self.assertEqual((self.root / 'nested/file').read_text(), 'original')
        self.invoke('write_file', path='nested/file', content='replacement', overwrite=True)
        self.assertEqual((self.root / 'nested/file').read_text(), 'replacement')
        self.assertFalse(list(self.root.rglob('.dlong-write-*')))

    def test_search_symlinks_exclusions_and_bounds(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        with tempfile.TemporaryDirectory() as outside:
            secret = Path(outside) / 'secret'
            secret.write_text('needle SECRET')
            (self.root / 'escape').symlink_to(secret)
            for name in ('.git', '.venv', '.dlong'):
                (self.root / name).mkdir()
                (self.root / name / 'hidden').write_text('needle SECRET')
            (self.root / 'public').write_text('needle public\n' + 'x' * 300000)
            result = self.invoke('search_files', pattern='needle')
        self.assertEqual([m['path'] for m in result['matches']], ['public'])
        self.assertTrue(result['truncated'])
        self.assertLessEqual(result['scanned_bytes'], result['limits']['max_total_bytes'])

    def shell(self, source, timeout=5):
        """构造 shell 工具配置。"""
        command = shlex.quote(sys.executable) + ' -c ' + shlex.quote(source)
        return self.executor.execute('shell', {'command': command, 'timeout': timeout})

    def test_shell_bounded_capture_and_nonzero(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        result = self.shell("import os; os.write(1,b'x'*1000000); os.write(2,b'y'*1000000); raise SystemExit(7)")
        self.assertFalse(result.ok)
        data = json.loads(result.content)['result']
        self.assertEqual(data['returncode'], 7)
        self.assertEqual(len(data['stdout']), 20000)
        self.assertEqual(len(data['stderr']), 20000)
        self.assertTrue(data['truncated'])

    def test_shell_timeout_kills_children(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        result = self.shell("import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',\"import time,pathlib; time.sleep(0.7); pathlib.Path('escaped-child').write_text('bad')\"]); time.sleep(5)", timeout=0.15)
        self.assertFalse(result.ok)
        data = json.loads(result.content)['result']
        self.assertTrue(data['timed_out'])
        self.assertNotEqual(data['returncode'], 0)
        time.sleep(0.8)
        self.assertFalse((self.root / 'escaped-child').exists())

    def test_custom_returncode_is_not_global_failure(self):
        """验证该测试名称所描述的具体行为，并断言结果、异常、调用次数及副作用符合预期。"""
        self.tools.register(Tool('custom', '', {'type': 'object'}, lambda c, a: {'returncode': 9}))
        self.assertTrue(self.executor.execute('custom', {}).ok)


if __name__ == '__main__':
    unittest.main()
