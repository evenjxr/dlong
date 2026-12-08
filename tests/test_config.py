"""测试配置默认值、环境变量优先级、路径解析、校验错误和命令行行为。"""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from config_support import cli_config
from dlong_agent.cli import main
from dlong_agent.config import load_config
from dlong_agent.errors import ConfigurationError


class ConfigTests(unittest.TestCase):
    """测试类：覆盖ConfigTests相关行为。"""
    def test_empty_file_uses_defaults(self):
        """验证空、文件、使用、defaults：断言返回值、状态和关键调用参数符合预期。"""
        with cli_config() as path:
            config = load_config(path, environ={})
            self.assertEqual(config.provider, "openai")
            self.assertEqual(config.provider_options, {
                "model": "gpt-5.5", "base_url": "https://api.openai.com/v1",
                "api": "responses", "supports_temperature": True,
            })
            self.assertEqual(config.agent.workspace, Path.cwd().resolve())
            self.assertEqual(config.agent.log_dir, Path.cwd().resolve() / ".dlong/logs")
            self.assertEqual(config.agent.session_db, Path.cwd().resolve() / ".dlong/sessions.sqlite3")
            self.assertEqual(config.agent.max_turns, 15)
            self.assertEqual(config.agent.max_plan_repairs, 1)
            self.assertEqual(config.agent.max_tool_calls, 100)
            self.assertEqual(config.agent.max_context_messages, 100)
            self.assertTrue(config.agent.shell_enabled)
            self.assertFalse(config.agent.log_content)
            self.assertFalse(config.verbose)
            self.assertIsNone(config.agent.compact_tool_output_chars)

    def test_explicit_values_and_all_agent_fields(self):
        """验证显式、values、并、全部、agent、字段：断言返回值、状态和关键调用参数符合预期。"""
        text = '''[model]
provider = "openai"
model = "custom"
base_url = "https://explicit.invalid/v1"
api = "chat-completions"
no_temperature = true
[agent]
workspace = "project"
shell_enabled = false
max_turns = 2
max_plan_repairs = 0
max_tool_calls = 0
max_context_messages = 2
compact_tool_output_chars = 100
session_db = "states/sessions.sqlite3"
[logging]
enabled = true
content = true
verbose = true
directory = "logs"
'''
        with cli_config(text) as path:
            (path.parent / "project").mkdir()
            config = load_config(path, environ={"DLONG_MODEL": "ignored", "OPENAI_BASE_URL": "https://ignored.invalid"})
            self.assertEqual(config.provider_options, {"model": "custom", "base_url": "https://explicit.invalid/v1", "api": "chat-completions", "supports_temperature": False})
            agent = config.agent
            self.assertEqual(agent.workspace, path.parent.resolve() / "project")
            self.assertEqual(agent.log_dir, path.parent.resolve() / "logs")
            self.assertEqual(agent.session_db, path.parent.resolve() / "states/sessions.sqlite3")
            self.assertEqual((agent.max_turns, agent.max_plan_repairs, agent.max_tool_calls, agent.max_context_messages, agent.compact_tool_output_chars), (2, 0, 0, 2, 100))
            self.assertFalse(agent.shell_enabled)
            self.assertTrue(agent.log_content)
            self.assertTrue(config.verbose)

    def test_context_and_human_settings(self):
        """上下文、审批与持久化配置传递到 Agent，显式路径以配置目录解析。"""
        with cli_config('''[agent]
input_token_budget = 12000
approval_required_tools = ["shell", "write_file", "send_email"]
review_before_completion = true
session_db = "data/session.sqlite3"
''') as path:
            config = load_config(path, environ={})
            self.assertEqual(config.agent.input_token_budget, 12000)
            self.assertEqual(config.agent.approval_required_tools, {"shell", "write_file", "send_email"})
            self.assertTrue(config.agent.review_before_completion)
            self.assertEqual(config.agent.session_db, path.parent.resolve() / "data/session.sqlite3")
        with cli_config('[agent]\napproval_required_tools = []') as path:
            self.assertEqual(load_config(path, environ={}).agent.approval_required_tools, set())

    def test_disabled_file_log(self):
        """验证禁用、文件、log：断言返回值、状态和关键调用参数符合预期。"""
        with cli_config('[logging]\nenabled = false\ndirectory = "ignored"') as path:
            self.assertIsNone(load_config(path, environ={}).agent.log_dir)

    def test_provider_environment_segregation_and_precedence(self):
        """验证提供商、环境、隔离、并、优先级：断言返回值、状态和关键调用参数符合预期。"""
        for provider, prefix, other, default_model, default_url in (
            ("openai", "OPENAI", "ANTHROPIC", "gpt-5.5", "https://api.openai.com/v1"),
            ("anthropic", "ANTHROPIC", "OPENAI", "claude-sonnet-4-5", "https://api.anthropic.com"),
        ):
            with self.subTest(provider=provider), cli_config(f'[model]\nprovider = "{provider}"') as path:
                env = {other + "_BASE_URL": "https://wrong.invalid", other + "_API_KEY": "do-not-forward"}
                config = load_config(path, environ=env)
                self.assertEqual(config.provider_options["base_url"], default_url)
                self.assertEqual(config.provider_options["model"], default_model)
                self.assertNotIn("api_key", config.provider_options)
                self.assertEqual("api" in config.provider_options, provider == "openai")
                if provider == "anthropic":
                    self.assertEqual(config.provider_options["max_tokens"], 4096)
                env.update(DLONG_BASE_URL="https://shared.invalid", DLONG_MODEL="shared-model")
                self.assertEqual(load_config(path, environ=env).provider_options["base_url"], "https://shared.invalid")
                env[prefix + "_BASE_URL"] = "https://selected.invalid"
                options = load_config(path, environ=env).provider_options
                self.assertEqual(options["base_url"], "https://selected.invalid")
                self.assertEqual(options["model"], "shared-model")

    def test_unknown_type_range_and_provider_errors_before_factory(self):
        """验证未知、类型、范围、并、提供商、错误、之前、工厂：断言返回值、状态和关键调用参数符合预期。"""
        invalid = [
            "unexpected = true", "[unknown]", "agent = 2", '[model]\napi_key = "secret"',
            '[model]\nprovider = "other"', '[model]\nmodel = " "', '[model]\nbase_url = ""',
            '[model]\napi = "messages"', '[model]\nprovider = "anthropic"\napi = "responses"',
            '[model]\nmax_output_tokens = 5', '[model]\nprovider = "anthropic"\nmax_output_tokens = 0',
            '[model]\nmax_output_tokens = true', '[model]\nno_temperature = 1',
            '[agent]\nworkspace = 1', '[agent]\nshell_enabled = "false"',
            '[agent]\nmax_turns = 0', '[agent]\nmax_turns = true', '[agent]\nmax_turns = 1.0',
            '[agent]\nmax_plan_repairs = -1', '[agent]\nmax_tool_calls = -1',
            '[agent]\nmax_context_messages = 1', '[agent]\ncompact_tool_output_chars = 99',
            '[agent]\ninput_token_budget = 255', '[agent]\napproval_required_tools = [1]',
            '[agent]\napproval_required_tools = [""]', '[agent]\nreview_before_completion = 1',
            '[logging]\nenabled = "false"', '[logging]\ncontent = 1', '[logging]\nverbose = 1',
            '[logging]\ndirectory = false', '[logging]\nstate_directory = "old-state"',
            '[agent]\nworkspace = "missing"', '[agent]\nworkspace = "dlong.toml"',
            '[model]\nmodel = "one"\nmodel = "two"', '[logging]\ndirectory = null',
        ]
        for text in invalid:
            with self.subTest(text=text), cli_config(text), patch("sys.argv", ["dlong-agent", "hi"]), patch("dlong_agent.cli.ProviderFactory") as factory, redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as caught:
                main()
            self.assertEqual(caught.exception.code, 1)
            factory.assert_not_called()
            self.assertIn("错误", err.getvalue())
            self.assertNotIn("Traceback", err.getvalue())

    def test_missing_file_and_unreadable_config_are_actionable(self):
        """验证缺失、文件、并、unreadable、config、are、actionable：断言返回值、状态和关键调用参数符合预期。"""
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ConfigurationError, "dlong.toml.*DLONG_CONFIG"):
                load_config(Path(directory) / "missing", environ={})
            with self.assertRaisesRegex(ConfigurationError, "无法读取"):
                load_config(Path(directory), environ={})

    def test_default_discovery_and_relative_env_override(self):
        """验证默认、发现、并、相对、环境、覆盖：断言返回值、状态和关键调用参数符合预期。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "dlong.toml").write_text("")
            (root / "other").mkdir()
            (root / "other" / "custom.toml").write_text('[agent]\nsession_db = "state/sessions.sqlite3"')
            old = Path.cwd()
            try:
                os.chdir(root)
                self.assertEqual(load_config(environ={}).agent.workspace, root)
                config = load_config(environ={"DLONG_CONFIG": "other/custom.toml"})
                self.assertEqual(config.agent.workspace, root)
                self.assertEqual(config.agent.session_db, root / "other/state/sessions.sqlite3")
                self.assertEqual(config.agent.log_dir, root / ".dlong/logs")
            finally:
                os.chdir(old)

    def test_absolute_paths_and_home_expansion(self):
        """验证绝对、路径、并、主目录、展开：断言返回值、状态和关键调用参数符合预期。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with cli_config(f'[agent]\nworkspace = "{root}"\nsession_db = "{root}/state/sessions.sqlite3"\n[logging]\ndirectory = "~/logs"') as path, patch.dict(os.environ, {"HOME": str(root)}):
                config = load_config(path, environ={})
                self.assertEqual(config.agent.workspace, root)
                self.assertEqual(config.agent.log_dir, root / "logs")
                self.assertEqual(config.agent.session_db, root / "state/sessions.sqlite3")

    def test_omitted_model_settings_preserve_environment_defaults(self):
        # The repository's startup config is user-editable, not a test fixture.
        """验证省略、model、设置、保留、环境、defaults：断言返回值、状态和关键调用参数符合预期。"""
        with cli_config('[model]\n[agent]\nworkspace = "."') as path:
            config = load_config(path, environ={"DLONG_MODEL": "existing", "OPENAI_BASE_URL": "https://gateway.invalid/v1"})
            self.assertEqual(config.provider_options["model"], "existing")
            self.assertEqual(config.provider_options["base_url"], "https://gateway.invalid/v1")
            self.assertEqual(config.agent.workspace, path.parent.resolve())

    def test_removed_flags_fail_without_provider(self):
        """验证移除、标志、失败、不含、提供商：断言返回值、状态和关键调用参数符合预期。"""
        for flag in ("--provider", "--model", "--base-url", "--api", "--max-output-tokens", "--no-temperature", "--workspace", "--no-shell", "--max-plan-repairs", "--max-turns", "--max-tool-calls", "--max-context-messages", "--compact-tool-output-chars", "--log-dir", "--no-file-log", "--log-content", "--verbose", "--state-dir", "--config"):
            with self.subTest(flag=flag), patch("sys.argv", ["dlong-agent", flag]), patch("dlong_agent.cli.ProviderFactory") as factory, redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
                main()
            self.assertEqual(caught.exception.code, 2)
            factory.assert_not_called()

    def test_help_without_config_or_provider(self):
        """验证帮助、不含、config、or、提供商：断言返回值、状态和关键调用参数符合预期。"""
        with patch.dict(os.environ, {"DLONG_CONFIG": "/nonexistent/dlong.toml"}), patch("sys.argv", ["dlong-agent", "--help"]), patch("dlong_agent.cli.ProviderFactory") as factory, redirect_stdout(StringIO()) as output, self.assertRaises(SystemExit) as caught:
            main()
        self.assertEqual(caught.exception.code, 0)
        factory.assert_not_called()
        self.assertIn("DLONG_CONFIG", output.getvalue())
        self.assertNotIn("--workspace", output.getvalue())

    def test_no_arguments_starts_interactive_mode(self):
        """验证无、参数、启动、交互、模式：断言返回值、状态和关键调用参数符合预期。"""
        with cli_config(), patch("sys.argv", ["dlong-agent"]), patch("dlong_agent.cli.ProviderFactory"), patch("dlong_agent.cli.Agent") as agent, patch("builtins.input", side_effect=EOFError), redirect_stdout(StringIO()) as output:
            main()
        self.assertIn("interactive mode", output.getvalue())
        agent.return_value.run.assert_not_called()
