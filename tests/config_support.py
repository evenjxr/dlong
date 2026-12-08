"""为 CLI 测试创建真实的临时 TOML 启动配置。"""
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
from unittest.mock import patch


@contextmanager
def cli_config(text="", directory=None):
    """为 CLI 测试创建临时 TOML 配置并设置环境变量。"""
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(directory or temporary) / "dlong.toml"
        path.write_text(text, encoding="utf-8")
        previous = Path.cwd()
        try:
            # CLI 默认把会话库放在 workspace，测试启动目录也应隔离到临时目录。
            os.chdir(path.parent)
            with patch.dict(os.environ, {"DLONG_CONFIG": str(path)}):
                yield path
        finally:
            os.chdir(previous)
