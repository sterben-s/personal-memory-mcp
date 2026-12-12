"""验证个人记忆开场快照发布到三端全局规则文件的行为与安全边界。"""

from __future__ import annotations

import json
from pathlib import Path

from personal_memory.cli import main
from personal_memory.config import AppConfig, PublishConfig
from personal_memory.index import rebuild_index
from personal_memory.storage.publish import (
    BEGIN_MARKER,
    END_MARKER,
    publish_memory_snapshot,
)
from personal_memory.storage.repo import init_memory_repo, upsert_project_note, write_episodic_note
from personal_memory.ui.server import save_core


def _make_cfg(tmp_path: Path, *, enabled: bool = True) -> AppConfig:
    repo = tmp_path / "ai-memory"
    ag_dir = tmp_path / "ag" / "rules"
    claude_dir = tmp_path / "claude"
    codex_dir = tmp_path / "codex"
    ag_dir.mkdir(parents=True)
    claude_dir.mkdir(parents=True)
    codex_dir.mkdir(parents=True)
    cfg = AppConfig(
        memory_repo=repo,
        workspace_root=tmp_path / "workspace",
        publish=PublishConfig(
            enabled=enabled,
            antigravity_rule_file=ag_dir / "memory-snapshot.md",
            claude_rule_file=claude_dir / "CLAUDE.md",
            codex_rule_file=codex_dir / "AGENTS.md",
        ),
    )
    init_memory_repo(cfg, init_git=False)
    upsert_project_note(repo, "demo-proj", "示例项目定位", "这是一条项目现况描述。")
    rebuild_index(cfg)
    return cfg


def test_publish_disabled_by_default_does_not_touch_files(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, enabled=False)
    result = publish_memory_snapshot(cfg)
    assert result["status"] == "disabled"
    assert result["updated"] == []
    assert not cfg.publish.antigravity_rule_file.exists()


def test_publish_writes_all_three_clients_and_preserves_existing_rules(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, enabled=True)
    cfg.publish.claude_rule_file.write_text("# Claude 原有规则\n\n保留段落。\n", encoding="utf-8")
    cfg.publish.codex_rule_file.write_text("# Codex 原有规则\n", encoding="utf-8")

    first = publish_memory_snapshot(cfg)
    assert first["status"] == "ok"
    assert len(first["updated"]) == 3
    assert first["errors"] == []

    ag_text = cfg.publish.antigravity_rule_file.read_text(encoding="utf-8")
    claude_text = cfg.publish.claude_rule_file.read_text(encoding="utf-8")
    codex_text = cfg.publish.codex_rule_file.read_text(encoding="utf-8")

    assert BEGIN_MARKER in ag_text and END_MARKER in ag_text
    assert "个人画像与工作背景" in ag_text
    assert "demo-proj" in ag_text
    assert "# Claude 原有规则" in claude_text and "保留段落。" in claude_text
    assert claude_text.count(BEGIN_MARKER) == 1
    assert "# Codex 原有规则" in codex_text and codex_text.count(BEGIN_MARKER) == 1

    # 二次发布内容未变应幂等跳过
    second = publish_memory_snapshot(cfg)
    assert second["updated"] == []
    assert len(second["unchanged"]) == 3


def test_active_but_expired_episodes_are_absent_from_all_three_snapshots(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    old, _ = write_episodic_note(cfg.memory_repo, "旧开标截止通知", "项目临时状态。", valid_until="2000-12-01")
    fresh, _ = write_episodic_note(cfg.memory_repo, "新开标截止通知", "项目临时状态。", valid_until="2099-12-01")
    assert len(publish_memory_snapshot(cfg)["updated"]) == 3
    for path in (cfg.publish.antigravity_rule_file, cfg.publish.claude_rule_file, cfg.publish.codex_rule_file):
        text = path.read_text(encoding="utf-8")
        assert fresh.title in text and old.title not in text


def test_snapshot_omits_expired_project_and_advertises_incremental_reads(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    upsert_project_note(cfg.memory_repo, "retired", "旧项目", "不应进入快照。", valid_until="2000-01-01")
    assert len(publish_memory_snapshot(cfg)["updated"]) == 3
    for path in (cfg.publish.antigravity_rule_file, cfg.publish.claude_rule_file, cfg.publish.codex_rule_file):
        text = path.read_text(encoding="utf-8")
        assert "retired" not in text and "demo-proj" in text
        assert "memory_bootstrap(project_only=True, cwd=" in text
        assert "memory_read(id_or_path=" in text and "offset=match_offset" in text


def test_save_core_in_ui_triggers_snapshot_refresh(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, enabled=True)
    publish_memory_snapshot(cfg)

    save_core(cfg, "preferences.md", "偏好自然、直接、简洁的交流风格。")
    ag_text = cfg.publish.antigravity_rule_file.read_text(encoding="utf-8")
    claude_text = cfg.publish.claude_rule_file.read_text(encoding="utf-8")
    assert "偏好自然、直接、简洁的交流风格。" in ag_text
    assert "偏好自然、直接、简洁的交流风格。" in claude_text
    assert claude_text.count(BEGIN_MARKER) == 1


def test_cli_publish_snapshot_and_missing_dir_skipped(tmp_path: Path, capsys) -> None:
    cfg = _make_cfg(tmp_path, enabled=True)
    missing_codex = tmp_path / "not-installed" / "AGENTS.md"
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        "\n".join(
            [
                "[paths]",
                f'memory_repo = "{cfg.memory_repo.as_posix()}"',
                f'workspace_root = "{cfg.workspace_root.as_posix()}"',
                "[publish]",
                "enabled = true",
                f'antigravity_rule_file = "{cfg.publish.antigravity_rule_file.as_posix()}"',
                f'claude_rule_file = "{cfg.publish.claude_rule_file.as_posix()}"',
                f'codex_rule_file = "{missing_codex.as_posix()}"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    code = main(["--config", str(cfg_file), "publish-snapshot", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert len(payload["updated"]) == 2
    assert any("codex:" in item for item in payload["skipped"])
    assert not missing_codex.exists()
