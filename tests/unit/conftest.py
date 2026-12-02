"""unit 级共享夹具：指向项目真实提示词目录的 Settings。"""


import pytest

from codefix.core.settings import Settings


@pytest.fixture()
def conf() -> Settings:
    """指向项目 config/ 提示词目录的默认配置（供 planner/supervisor 单测）。"""
    from tests.conftest import PROJECT_ROOT

    config = Settings()
    config.config_dir = str(PROJECT_ROOT / "config")
    return config
