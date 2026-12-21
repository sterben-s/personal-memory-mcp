"""验证个人记忆开场快照发布到三端全局规则文件的行为与安全边界。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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


@pytest.mark.parametrize("mode", ["core", "light"])
def test_short_snapshot_keeps_rules_and_allows_targeted_reads(tmp_path: Path, mode: str) -> None:
    from personal_memory.mcp_server.tools import memory_bootstrap, memory_read

    cfg = _make_cfg(tmp_path, enabled=False)
    save_core(cfg, "profile.md", "每周三开设木工课。")
    save_core(cfg, "preferences.md", "交接单写清物件数量。")
    save_core(cfg, "decision_style.md", "手工课优先用库存板材。")
    save_core(cfg, "rules.md", "禁止改动借展品的外观。")
    write_episodic_note(cfg.memory_repo, "昨日借用的工具", "羊角锤一把。")
    sources = {p: p.read_bytes() for p in (cfg.memory_repo / "core").glob("*.md")}
    cfg.publish.snapshot_mode = mode
    cfg.publish.enabled = True
    result = publish_memory_snapshot(cfg)
    assert result["snapshot_mode"] == mode and len(result["updated"]) == 3
    for path in (cfg.publish.codex_rule_file, cfg.publish.claude_rule_file, cfg.publish.antigravity_rule_file):
        text = path.read_text(encoding="utf-8").strip()
        assert "禁止改动借展品的外观。" in text and "交接单写清物件数量。" in text
        assert "demo-proj" not in text and "昨日借用的工具" not in text
        assert ("每周三开设木工课" in text) == (mode == "core")
        assert ("手工课优先用库存板材" in text) == (mode == "core")
        assert "project_only=True" in text and "不查" in text and "memory_read" in text
        if mode == "light":
            assert "core/decision_style.md" in text and "core/profile.md" in text
        ascii_count = sum(c.isascii() for c in text)
        assert result["estimated_units"] == len(text) - ascii_count + (ascii_count + 2) // 3
    assert publish_memory_snapshot(cfg)["updated"] == []
    assert "库存板材" in memory_read(cfg, "core/decision_style.md")["content"]
    project = memory_bootstrap(cfg, project="demo-proj", project_only=True)
    assert project["current_project"]["project"] == "demo-proj"
    assert not project["core_summaries"]
    assert all(p.read_bytes() == before for p, before in sources.items())


def test_light_preview_from_config_reports_size_without_publishing(tmp_path: Path, capsys) -> None:
    cfg = _make_cfg(tmp_path)
    source = tmp_path / "config.toml"
    source.write_text(
        f'[paths]\nmemory_repo = "{cfg.memory_repo.as_posix()}"\n'
        f'workspace_root = "{cfg.workspace_root.as_posix()}"\n'
        '[publish]\nenabled = true\nsnapshot_mode = "light"\n'
        f'codex_rule_file = "{cfg.publish.codex_rule_file.as_posix()}"\n'
        f'claude_rule_file = "{cfg.publish.claude_rule_file.as_posix()}"\n'
        f'antigravity_rule_file = "{cfg.publish.antigravity_rule_file.as_posix()}"\n',
        encoding="utf-8",
    )
    assert main(["--config", str(source), "publish-snapshot", "--dry-run", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "dry_run" and result["snapshot_mode"] == "light"
    assert 0 < result["estimated_units"] < 1500
    assert not any(Path(p).exists() for p in result["updated"])


def test_short_snapshot_refuses_incomplete_rules_and_unknown_mode(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, enabled=False)
    save_core(cfg, "rules.md", "请完整保留借展约束。" * 95 + "不得裁切。")
    target = cfg.publish.codex_rule_file
    target.write_text("现有配置", encoding="utf-8")
    for mode in ("light", "core", "typo"):
        cfg.publish.snapshot_mode = mode
        with pytest.raises(ValueError):
            publish_memory_snapshot(cfg, force=True)
        assert target.read_text(encoding="utf-8") == "现有配置"
        assert not cfg.publish.claude_rule_file.exists()


def test_core_snapshot_uses_only_core_files_and_pending_count(tmp_path, monkeypatch):
    from personal_memory.mcp_server import tools
    from personal_memory.storage.publish import render_memory_snapshot

    cfg = _make_cfg(tmp_path, enabled=False)
    cfg.publish.snapshot_mode = "core"
    save_core(cfg, "rules.md", "不可在馆藏原件上打孔。")
    tools.memory_write(cfg, "core", "偏好", "常用纸箱。")
    tools.memory_write(cfg, "episodic", "临时集市", "周六有集市。")
    # 更改文件后不依赖旧索引，也不为同步开场扫描整库。
    (cfg.memory_repo / "core" / "studio.md").write_text("# 手作室\n课程在二楼。", encoding="utf-8")
    monkeypatch.setattr(tools, "sync_index", lambda *_: pytest.fail("核心快照不能同步全库索引"))
    block = render_memory_snapshot(cfg)
    assert "不可在馆藏原件上打孔。" in block and "课程在二楼。" in block
    assert "临时集市" not in block and "demo-proj" not in block
    assert "1 条待审" in block and "常用纸箱" not in block


def test_new_protocol_keeps_simple_tasks_free_and_human_approval():
    from personal_memory.storage.repo import AGENT_PROTOCOL_CONTENT

    assert "简单任务" in AGENT_PROTOCOL_CONTENT and "不查" in AGENT_PROTOCOL_CONTENT
    assert "须调 `memory_read` 读全文" not in AGENT_PROTOCOL_CONTENT
    assert "memory_correct" in AGENT_PROTOCOL_CONTENT and "本机工作台" in AGENT_PROTOCOL_CONTENT
