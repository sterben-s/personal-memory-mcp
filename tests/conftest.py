"""提供与正式记忆仓隔离的测试配置。"""

from pathlib import Path

import jieba
import pytest

from personal_memory.config import AppConfig, DreamConfig, HarvestConfig


@pytest.fixture(scope="session", autouse=True)
def jieba_session_cache(tmp_path_factory: pytest.TempPathFactory):
    """主进程和子进程共用本轮词典缓存，各用例的虚构仓仍独立。"""
    cache_dir = str(tmp_path_factory.mktemp("jieba-cache"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(jieba.dt, "tmp_dir", cache_dir)
        # Stdio、spawn 和其他独立解释器通过 tempfile 查找词典缓存。
        for name in ("TMPDIR", "TEMP", "TMP"):
            patch.setenv(name, cache_dir)
        jieba.initialize()
        yield


@pytest.fixture
def memory_cfg(tmp_path: Path) -> AppConfig:
    """配置独立临时仓库，不读取本机配置或初始化 Git。"""
    repo = tmp_path / "memory"
    repo.mkdir()
    return AppConfig(
        memory_repo=repo,
        workspace_root=tmp_path,
        dream=DreamConfig(enabled=True, api_key_file=tmp_path / "test-dream-key"),
        harvest=HarvestConfig(
            enabled=True,
            antigravity_dir=tmp_path / "antigravity",
            claude_code_dir=tmp_path / "claude-code",
            claude_cowork_dir=tmp_path / "cowork",
            codex_dir=tmp_path / "codex",
        ),
    )
