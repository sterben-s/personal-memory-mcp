"""提供与正式记忆仓隔离的测试配置。"""

from pathlib import Path

import pytest

from personal_memory.config import AppConfig, DreamConfig, HarvestConfig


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
