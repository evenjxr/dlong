"""为 CLI 测试创建真实的临时 JSON 启动配置。"""
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
from unittest.mock import patch


@contextmanager
def cli_config(text="", directory=None):
    """为 CLI 测试创建临时 JSON 配置并设置环境变量。"""
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(directory or temporary) / "dlong.toml"
        path.write_text(text, encoding="utf-8")
        previous = Path.cwd()
        try:
            os.chdir(path.parent)
            with patch.dict(os.environ, {"DLONG_CONFIG": str(path)}):
                yield path
        finally:
            os.chdir(previous)
