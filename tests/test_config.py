"""TOML 配置加载与 CLI 覆盖规则测试。"""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from config_support import cli_config
from dlong_agent.config import AppConfig, load_config
from dlong_agent.utils.errors import ConfigurationError


VALID = """
[model]
provider = "openai"
model = "gpt-5.5"
base_url = "https://api.openai.com/v1"

[session]
workspace = "."
"""


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def write(self, text):
        path = self.root / "dlong.toml"
        path.write_text(text, encoding="utf-8")
        return path

    def test_valid_config_loads(self):
        config = load_config(self.write(VALID))
        self.assertIsInstance(config, AppConfig)
        self.assertEqual(config.provider, "openai")
        self.assertEqual(config.provider_options["model"], "gpt-5.5")
        self.assertEqual(config.session.workspace, self.root.resolve())
        self.assertEqual(
            config.session.session_db, self.root.resolve() / ".dlong" / "sessions.sqlite3"
        )
        self.assertEqual(config.session.log_dir, self.root.resolve() / ".dlong" / "logs")
        self.assertFalse(config.verbose)

    def test_missing_file_is_configuration_error(self):
        with self.assertRaisesRegex(ConfigurationError, "找不到配置文件"):
            load_config(self.root / "missing.toml")

    def test_invalid_toml_is_configuration_error(self):
        with self.assertRaisesRegex(ConfigurationError, "格式无效"):
            load_config(self.write("[model\nbroken"))

    def test_unknown_section_rejected(self):
        with self.assertRaisesRegex(ConfigurationError, "未知配置节"):
            load_config(self.write(VALID + "\n[extra]\nkey = 1\n"))

    def test_unknown_key_rejected(self):
        with self.assertRaisesRegex(ConfigurationError, "未知配置项"):
            load_config(self.write(VALID.replace("[session]", 'secret_key = "x"\n[session]')))

    def test_wrong_type_rejected(self):
        for text in (
            VALID.replace("model = \"gpt-5.5\"", "model = 123"),
            VALID.replace('provider = "openai"', "provider = true"),
            VALID + "\n[logging]\nverbose = \"yes\"\n",
        ):
            with self.subTest(text=text.splitlines()[-1]):
                with self.assertRaisesRegex(ConfigurationError, "类型无效"):
                    load_config(self.write(text))

    def test_range_limits_rejected(self):
        with self.assertRaisesRegex(ConfigurationError, "max_turns"):
            load_config(self.write(VALID + "\n[agent]\nmax_turns = 0\n"))

    def test_provider_must_be_supported(self):
        with self.assertRaisesRegex(ConfigurationError, "provider"):
            load_config(self.write(VALID.replace("openai", "gemini")))

    def test_openai_only_options_validated(self):
        with self.assertRaisesRegex(ConfigurationError, "model.api"):
            load_config(self.write(VALID.replace("[session]", 'api = "bad-api"\n[session]')))
        with self.assertRaisesRegex(ConfigurationError, "max_output_tokens"):
            load_config(
                self.write(VALID.replace("[session]", "max_output_tokens = 512\n[session]"))
            )

    def test_relative_paths_resolved_against_config_directory(self):
        (self.root / "project").mkdir()
        text = VALID.replace('workspace = "."', 'workspace = "project"') + (
            'session_db = "state/db.sqlite3"\n'
        ) + "\n[logging]\ndirectory = \"state/logs\"\n"
        config = load_config(self.write(text))
        self.assertEqual(config.session.workspace, (self.root / "project").resolve())
        # 显式相对路径一律以配置文件目录为基准，不随 workspace 变化。
        self.assertEqual(config.session.session_db, (self.root / "state" / "db.sqlite3").resolve())
        self.assertEqual(config.session.log_dir, (self.root / "state" / "logs").resolve())

    def test_logging_disabled_turns_off_log_dir(self):
        config = load_config(self.write(VALID + "\n[logging]\nenabled = false\n"))
        self.assertIsNone(config.session.log_dir)

    def test_dlong_config_env_selects_file(self):
        path = self.write(VALID)
        with patch.dict("os.environ", {"DLONG_CONFIG": str(path)}):
            config = load_config()
        self.assertEqual(config.provider, "openai")


class CLIOverrideTests(unittest.TestCase):
    def run_main(self, argv, text=VALID):
        from dlong_agent.cli import main
        from dlong_agent.agent.run_state import RunResult
        with cli_config(text), patch("sys.argv", argv), \
                patch("dlong_agent.cli.ProviderFactory") as factory, \
                patch("dlong_agent.cli.SessionAgent") as agent, \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            agent.return_value.start.return_value = RunResult("run", "completed", "ok")
            main()
        return factory, agent

    def test_workspace_override_reaches_session(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory).resolve()
            _, agent = self.run_main(["dlong-agent", "--workspace", str(target), "hi"])
            session = agent.call_args.args[1]
            self.assertEqual(session.workspace, target)

    def test_model_override_reaches_provider(self):
        factory, _ = self.run_main(["dlong-agent", "--model", "fast-model", "hi"])
        factory.return_value.create.assert_called_once_with(
            "openai", model="fast-model", base_url="https://api.openai.com/v1",
            supports_temperature=True, api="responses",
        )

    def test_no_override_uses_config_values(self):
        factory, _ = self.run_main(["dlong-agent", "hi"])
        factory.return_value.create.assert_called_once_with(
            "openai", model="gpt-5.5", base_url="https://api.openai.com/v1",
            supports_temperature=True, api="responses",
        )

    def test_interactive_mode_banner(self):
        from dlong_agent.cli import main
        with cli_config(VALID), patch("sys.argv", ["dlong-agent"]), \
                patch("dlong_agent.cli.ProviderFactory"), \
                patch("dlong_agent.cli.SessionAgent") as agent, \
                patch("builtins.input", side_effect=EOFError), \
                redirect_stdout(StringIO()) as output:
            main()
        self.assertIn("interactive mode", output.getvalue())
        agent.return_value.start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
