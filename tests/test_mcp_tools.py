"""验证核心闸门、冷层唤醒、重建、预算和真实 Stdio MCP 往返。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
from contextlib import closing
import sys
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from queue import Queue
from threading import Thread

import pytest
from mcp.types import LATEST_PROTOCOL_VERSION

from personal_memory import cli
from personal_memory.config import AppConfig, HarvestConfig, load_config
from personal_memory.dream import run_decay
from personal_memory.index import get_access_stats, get_document_row, list_core_documents, open_db, record_access, sync_index
from personal_memory.mcp_server.tools import (
    _estimate_tokens,
    memory_bootstrap,
    memory_correct,
    memory_deep_recall,
    memory_proposals,
    memory_read,
    memory_search,
    memory_write,
)
from personal_memory.models import MemoryDocument
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file, serialize_document
from personal_memory.storage.repo import AGENT_PROTOCOL_CONTENT, init_memory_repo, upsert_daily_digest_with_bytes


def test_antigravity_protocol_matches_repo_template() -> None:
    """插件保留初始化协议的完整字节，另外说明增量开场和命中段读取。"""
    repo = Path(__file__).resolve().parents[1]
    rule = repo / "plugins" / "antigravity" / "rules" / "personal-memory.md"
    base = AGENT_PROTOCOL_CONTENT.encode("utf-8")
    raw = rule.read_bytes()
    assert raw.startswith(base) and b"\r" not in raw
    for hint in ("微信工作交接", 'project="wechat-work"', 'project="wechat-personal"', "主动先用 `memory_search`"):
        assert hint in AGENT_PROTOCOL_CONTENT
    extra = raw[len(base):].decode("utf-8")
    assert "memory_bootstrap(project_only=True, cwd=" in extra
    assert "memory_read(id_or_path=" in extra and "offset=match_offset" in extra


def test_v1_index_migration_preserves_existing_rows_fts_and_stats(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    old_rel = "episodic/legacy.md"
    path = cfg.memory_repo / old_rel
    doc = MemoryDocument("legacy", old_rel, "episodic", "候选数据", "迁移检索须继续命中。",
                         valid_until="2099-01-01", related_ids=["related"])
    raw = atomic_write_text(path, serialize_document(doc))
    sync_index(cfg)
    record_access(cfg, doc.id)
    fts_query = "SELECT rowid, doc_id FROM documents_fts WHERE doc_id = ?"
    with closing(sqlite3.connect(cfg.db_path)) as conn, conn:
        before = conn.execute(fts_query, (doc.id,)).fetchall()
        conn.execute("ALTER TABLE documents DROP COLUMN valid_until")
        conn.execute("ALTER TABLE documents DROP COLUMN related_ids_json")
        conn.execute("PRAGMA user_version = 1")
    with open_db(cfg) as conn:
        assert get_document_row(conn, doc.id)["valid_until"] == ""
        assert get_access_stats(conn, doc.id)["hit_count"] == 1
    assert sync_index(cfg)["upserted"] == 0
    with open_db(cfg) as conn:
        row = get_document_row(conn, doc.id)
        assert row["valid_until"] == "2099-01-01" and json.loads(row["related_ids_json"]) == ["related"]
        assert [tuple(record) for record in conn.execute(fts_query, (doc.id,))] == before
        assert get_access_stats(conn, doc.id)["hit_count"] == 1
    assert path.read_bytes() == raw


@pytest.mark.parametrize("deadline", ["2026-2-04", "2026-02-29", "2026-12-04T24:00:00+08:00", "2030-01-01T10:00+07:60", 123])
def test_memory_write_rejects_invalid_deadline_without_writing(memory_cfg: AppConfig, deadline) -> None:
    with pytest.raises(ValueError):
        memory_write(memory_cfg, "episodic", "临时事项", "内容。", valid_until=deadline)
    assert not list(memory_cfg.memory_repo.iterdir())


def test_memory_ttl_filters_bootstrap_and_downranks_search(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    memory_write(cfg, "project", "竞标", "项目现况。", project="bid")
    expired = memory_write(cfg, "episodic", "开标跟踪历史", "竞标跟踪。", 1.0, project="bid", valid_until="2000-01-01")
    fresh = memory_write(cfg, "episodic", "开标跟踪当前", "竞标跟踪。", 0.1, project="bid", valid_until="2099-01-01")
    for project in ("", "bid"):
        data = memory_bootstrap(cfg, project=project)
        recalled = {row["id"] for key in ("recent_highlights", "recent_project_decisions") for row in data[key]}
        assert fresh["id"] in recalled and expired["id"] not in recalled
    new, old = memory_search(cfg, "竞标跟踪", top_k=2)["hits"]
    assert (new["id"], new["valid_until"], new["is_expired"]) == (fresh["id"], "2099-01-01", False)
    assert (old["id"], old["valid_until"], old["is_expired"]) == (expired["id"], "2000-01-01", True)
    assert old["score"] < new["score"] / 3
    assert {row["id"] for row in run_decay(cfg)} == {old["id"]}
    recalled, = memory_deep_recall(cfg, "竞标跟踪")["hits"]
    assert (recalled["id"], recalled["valid_until"], recalled["is_expired"]) == (old["id"], "2000-01-01", True)


def _core_snapshot(repo: Path) -> dict[str, str]:
    """记录核心层的文件名和文件字节哈希。"""
    return {
        path.relative_to(repo).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (repo / "core").rglob("*") if path.is_file()
    }


def _put_archive(cfg: AppConfig, doc_id: str, body: str) -> Path:
    """在临时数据仓准备带稳定 ID 的归档测试文档。"""
    rel = f"archive/{doc_id}.md"
    path = cfg.memory_repo / rel
    doc = MemoryDocument(doc_id, rel, "archive", "冷层记录", body, tier="cold", status="archived")
    atomic_write_text(path, serialize_document(doc))
    return path


def test_estimate_tokens_handles_chinese_ascii_and_json_escaping() -> None:
    """汉字不按 UTF-8 字节计，转义、表情和封装仍留余量。"""
    base = _estimate_tokens({"text": ""})
    assert _estimate_tokens({"text": "汉" * 1200}) == base + 1200
    assert _estimate_tokens({"text": "abc" * 100}) == base + 100
    assert _estimate_tokens({"text": '"' * 300}) == base + 200
    assert _estimate_tokens({"text": "🙂" * 100}) == base + 300


def test_init_seeds_v12_core_and_cowork_config(memory_cfg: AppConfig, tmp_path: Path) -> None:
    """初始化四份种子，并把 Cowork 路径写入生成的 TOML。"""
    cfg = memory_cfg
    cfg.harvest.claude_cowork_dir = tmp_path / "Cowork Logs"
    init_memory_repo(cfg, init_git=False)
    expected = {"profile.md", "preferences.md", "decision_style.md", "rules.md"}
    assert {path.name for path in (cfg.memory_repo / "core").iterdir()} == expected
    for name in expected:
        relative = f"core/{name}"
        seed, _ = parse_markdown_file(cfg.memory_repo / relative, relative, "core")
        assert "在此填写" in seed.body
    rel_path = "core/decision_style.md"
    doc, _ = parse_markdown_file(cfg.memory_repo / rel_path, rel_path, "core")
    assert doc.id == "core_decision_style" and doc.title == "个人决策模型与协作期待"
    assert doc.pinned and doc.tier == "hot" and doc.status == "active"
    config_path = cfg.memory_repo / "config.toml"
    with config_path.open("rb") as stream:
        assert tomllib.load(stream)["harvest"]["sources"]["claude_cowork_dir"] == cfg.harvest.claude_cowork_dir.as_posix()
    assert load_config(config_path, cfg.memory_repo).harvest.claude_cowork_dir == cfg.harvest.claude_cowork_dir


def test_init_preserves_explicit_dream_settings(memory_cfg: AppConfig) -> None:
    """初始化保留显式配置的提供方和连接参数。"""
    cfg = memory_cfg
    cfg.dream.provider = "magpie"
    cfg.dream.base_url = "http://127.0.0.1:8000/v1"
    cfg.dream.model = "fixture-model"
    init_memory_repo(cfg, init_git=False)
    with (cfg.memory_repo / "config.toml").open("rb") as stream:
        dream = tomllib.load(stream)["dream"]
    expected = {
        "provider": "magpie",
        "base_url": "http://127.0.0.1:8000/v1",
        "model": "fixture-model",
        "max_tokens_per_run": 600_000,
        "timeout_seconds": 120,
    }
    assert {field: dream[field] for field in expected} == expected


def test_v15_daily_is_searchable_and_never_enters_bootstrap(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    repo = cfg.memory_repo
    init_memory_repo(cfg, init_git=False)
    day = datetime.now(UTC).date().isoformat()
    daily, path, _ = upsert_daily_digest_with_bytes(repo, day, "demo", "交付插件样例测试清单。")
    episode = memory_write(cfg, "episodic", "固定验收原则", "对照公开的验收项复验出口。")
    hit, = memory_search(cfg, "插件样例测试清单")["hits"]
    assert (hit["id"], hit["bucket"]) == (daily.id, "daily")
    raw = path.read_bytes()
    assert "插件样例测试清单" in memory_read(cfg, daily.id)["content"]
    assert path.read_bytes() == raw
    assert not memory_deep_recall(cfg, "插件样例测试清单")["hits"]
    opening = memory_bootstrap(cfg)
    assert [item["id"] for item in opening["recent_highlights"]] == [episode["id"]]
    assert daily.id not in json.dumps(opening) and "插件样例" not in json.dumps(opening, ensure_ascii=False)


def test_search_budget_defaults_and_overrides(memory_cfg: AppConfig, tmp_path: Path) -> None:
    config = tmp_path / "search.toml"
    atomic_write_text(config, "[search]\ndefault_top_k = 7\n")
    example = Path(__file__).resolve().parents[1] / "config.example.toml"
    for search in (memory_cfg.search, load_config(config, memory_cfg.memory_repo).search,
                   load_config(example, memory_cfg.memory_repo).search):
        assert (search.bootstrap_max_tokens, search.search_max_tokens) == (4000, 2400)
    atomic_write_text(config, "[search]\nbootstrap_max_tokens = 1800\nsearch_max_tokens = 900\n")
    overridden = load_config(config, memory_cfg.memory_repo).search
    assert (overridden.bootstrap_max_tokens, overridden.search_max_tokens) == (1800, 900)


def test_load_cowork_config_defaults_and_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """默认值动态读取 LOCALAPPDATA，缺失时回退，显式配置优先。"""
    config = tmp_path / "config.toml"
    atomic_write_text(config, "[harvest.sources]\n")
    local_data = tmp_path / "Local App Data"
    monkeypatch.setenv("LOCALAPPDATA", str(local_data))
    expected = local_data / "Claude-3p" / "local-agent-mode-sessions"
    assert HarvestConfig().claude_cowork_dir == expected
    assert load_config(config, tmp_path).harvest.claude_cowork_dir == expected
    monkeypatch.delenv("LOCALAPPDATA")
    fallback = Path.home() / "AppData" / "Local" / "Claude-3p" / "local-agent-mode-sessions"
    assert HarvestConfig().claude_cowork_dir == fallback
    assert load_config(config, tmp_path).harvest.claude_cowork_dir == fallback
    override = tmp_path / "Cowork Override"
    value = json.dumps(override.as_posix(), ensure_ascii=False)
    atomic_write_text(config, f"[harvest.sources]\nclaude_cowork_dir = {value}\n")
    assert load_config(config, tmp_path).harvest.claude_cowork_dir == override


def test_bootstrap_prioritizes_complete_core_and_orders_project_decisions(memory_cfg: AppConfig) -> None:
    """核心摘要先于项目，决策按重要性和更新时间取前三条。"""
    cfg = memory_cfg
    init_memory_repo(cfg, init_git=False)
    core_only = memory_bootstrap(cfg)
    core = core_only["core_summaries"]
    expected_ids = ["core_profile", "core_preferences", "core_decision_style", "core_rules"]
    assert [item["id"] for item in core] == expected_ids
    with open_db(cfg) as conn:
        bodies = {row["id"]: row["body"] for row in list_core_documents(conn)}
    assert {item["id"]: item["summary"] for item in core} == bodies
    preferences = bodies["core_preferences"]
    assert all(term in preferences for term in ("在此填写", "回复语言", "常用交付格式", "反馈方式"))
    assert cfg.search.bootstrap_max_tokens == 4000
    assert not core_only["budget_truncated"] and core_only["recent_project_decisions"] == []
    assert _estimate_tokens(core_only) <= cfg.search.bootstrap_max_tokens

    project = memory_write(cfg, "project", "项目背景", "原型验证。", project="roadmap")
    empty = memory_bootstrap(cfg, project="roadmap")
    assert empty["core_summaries"] == core and not empty["budget_truncated"]
    assert empty["current_project"]["id"] == project["id"]
    assert not empty["recent_project_decisions"] and not empty["recent_highlights"]
    assert empty["active_projects"] == []
    assert _estimate_tokens(empty) <= cfg.search.bootstrap_max_tokens
    for name, salience, day, owner, bucket, status in (
        ("highest", 0.95, 1, "roadmap", "episodic", "active"),
        ("tie-new", 0.84, 3, "roadmap", "episodic", "active"),
        ("tie-old", 0.84, 2, "roadmap", "episodic", "active"),
        ("fourth", 0.6, 4, "roadmap", "episodic", "active"),
        ("other", 1.0, 4, "elsewhere", "episodic", "active"),
        ("inactive", 1.0, 4, "roadmap", "episodic", "superseded"),
        ("cold", 1.0, 4, "roadmap", "archive", "archived"),
    ):
        path = f"{bucket}/{name}.md"
        doc = MemoryDocument(name, path, bucket, name, "验证方案。", salience=salience,
                             project=owner, status=status, updated_at=f"2026-11-{day:02d}T08:00:00+08:00")
        atomic_write_text(cfg.memory_repo / path, serialize_document(doc))
    result = memory_bootstrap(cfg, cwd="C:/work/Roadmap", include_projects=False)
    assert result["current_project"]["id"] == project["id"]
    assert result["core_summaries"] == core and result["active_projects"] == []
    assert not result["budget_truncated"] and _estimate_tokens(result) <= cfg.search.bootstrap_max_tokens
    decisions = result["recent_project_decisions"]
    assert [decision["id"] for decision in decisions] == ["highest", "tie-new", "tie-old"]
    assert all(set(decision) == {"id", "title", "salience", "updated_at", "summary"} for decision in decisions)
    assert memory_bootstrap(cfg, project="missing")["recent_project_decisions"] == []

    cfg.search.bootstrap_max_tokens = 300
    compact = memory_bootstrap(cfg, project="roadmap")
    assert [item["id"] for item in compact["core_summaries"]] == expected_ids
    assert compact["budget_truncated"] and not compact["recent_project_decisions"] and not compact["recent_highlights"]
    assert _estimate_tokens(compact) <= cfg.search.bootstrap_max_tokens


def test_mcp_short_project_reads_fall_back_to_legacy_slug_only_without_exact_identity(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    legacy = memory_write(cfg, "project", "兼容范围背景", "旧项目卡。", project="alpha-lab")
    decision = memory_write(cfg, "episodic", "兼容范围决策", "旧项目决策。", project="alpha-lab")
    result = memory_bootstrap(cfg, project=" Alpha Lab ")
    assert result["current_project"]["id"] == legacy["id"]
    assert [row["id"] for row in result["recent_project_decisions"]] == [decision["id"]]
    assert not result["active_projects"]
    assert {hit["id"] for hit in memory_search(cfg, "兼容范围", project="Alpha Lab")["hits"]} == {
        legacy["id"], decision["id"],
    }
    long_name = "Alpha" + " " * 50 + "Lab"
    assert memory_bootstrap(cfg, project=long_name)["current_project"] is None
    assert memory_search(cfg, "兼容范围", project=long_name)["hits"] == []

    exact_decision = memory_write(cfg, "episodic", "兼容范围决策", "精确项目决策。", project="Alpha Lab")
    result = memory_bootstrap(cfg, project="Alpha Lab")
    assert result["current_project"] is not None and result["current_project"]["id"] == legacy["id"]
    assert [row["id"] for row in result["recent_project_decisions"]] == [exact_decision["id"]]

    # 手工精确保留的同名卡与旧 slug 都存在时，只取精确项目卡。
    rel = "projects/exact-short.md"
    exact = MemoryDocument("exact-card", rel, "projects", "独立背景", "精确项目卡。", project="Alpha Lab")
    atomic_write_text(cfg.memory_repo / rel, serialize_document(exact))
    result = memory_bootstrap(cfg, project="Alpha Lab")
    assert result["current_project"]["id"] == exact.id
    assert [row["id"] for row in result["recent_project_decisions"]] == [exact_decision["id"]]
    assert [hit["id"] for hit in memory_search(cfg, "兼容范围", project="Alpha Lab")["hits"]] == [exact_decision["id"]]


def test_mcp_project_reads_match_full_long_project_identity(memory_cfg: AppConfig) -> None:
    prefix = "common-" + "p" * 93
    names = [prefix + "-alpha", prefix + "-beta"]
    records = {}
    for name in names:
        card = memory_write(memory_cfg, "project", "范围核验背景", "检查隔离范围。", project=name)
        decision = memory_write(memory_cfg, "episodic", "范围核验决策", "检查隔离范围。", project=name)
        records[name] = (card["id"], decision["id"])

    for name in names:
        card_id, decision_id = records[name]
        other = next(other for other in names if other != name)
        result = memory_bootstrap(memory_cfg, project=f" {name} ")
        assert (result["current_project"]["project"], result["current_project"]["id"]) == (name, card_id)
        assert [entry["id"] for entry in result["recent_project_decisions"]] == [decision_id]
        assert [entry["project"] for entry in result["active_projects"]] == [other]
        hits = memory_search(memory_cfg, "范围核验", project=name)["hits"]
        assert {hit["id"] for hit in hits} == {card_id, decision_id}
    missing = memory_bootstrap(memory_cfg, project=prefix)
    assert missing["current_project"] is None and not missing["recent_project_decisions"]
    assert memory_search(memory_cfg, "范围核验", project=prefix)["hits"] == []


def test_bootstrap_fits_ten_chinese_projects_and_five_highlights(memory_cfg: AppConfig) -> None:
    """默认预算同时容纳核心、当前项目、决策、其他项目印象与近期标题。"""
    cfg = memory_cfg
    init_memory_repo(cfg, init_git=False)
    core_expected = {}
    core_paths = ("profile.md", "preferences.md", "decision_style.md", "rules.md")
    section = "用户重视实际工作中的判断依据与长期取舍。" * 28
    for name in core_paths:
        rel = f"core/{name}"
        path = cfg.memory_repo / rel
        doc, _ = parse_markdown_file(path, rel, "core")
        doc.body = "## 档案\n\n" + section + "\n\n末段说明。"
        core_expected[doc.id] = doc.body
        if name == "rules.md":
            doc.body += "未经裁剪的超长补充" * 100
            core_expected[doc.id] += "…"
        atomic_write_text(path, serialize_document(doc))
    names = ["记忆", "检索", "文档", "数据", "接口", "质量", "部署", "体验", "知识", "工具"]
    project_slugs = [f"{name}项目" for name in names]
    for idx, slug in enumerate(project_slugs):
        if idx == 1:
            body = "完成基础验证" * 12 + "。后续细节不进项目印象。"
        else:
            body = f"{slug}已完成原型验证，当前重点是简化操作并记录真实反馈。后续细节不进项目印象。"
        memory_write(cfg, "project", f"{slug}背景", body, project=slug)

    reference = datetime.now(UTC).replace(microsecond=0)
    expected_highlights = ["新且重要", "同日高权乙", "同日高权甲", "同日稍低", "较早重要"]
    decision_summary = "先做小样本验证，再决定下一步。" * 7
    for idx, (doc_id, day, salience, owner, status) in enumerate([
        ("决策一", 6, 0.95, 0, "active"), ("决策二", 5, 0.9, 0, "active"), ("决策三", 4, 0.8, 0, "active"),
        ("较早重要", 1, 0.99, 1, "active"), ("新且重要", 9, 0.6, 2, "active"),
        ("同日高权乙", 8, 0.85, 3, "active"), ("同日高权甲", 8, 0.85, 4, "active"),
        ("同日稍低", 8, 0.7, 5, "active"), ("更新但不重要", 11, 0.59, 6, "active"),
        ("过时结论", 12, 1.0, 7, "superseded"),
    ]):
        rel = f"episodic/fixture-{idx}.md"
        body = decision_summary + "补充技术细节" * 45 if owner == 0 else "完整记录供按需读取。" * 20
        doc = MemoryDocument(doc_id, rel, "episodic", f"{doc_id}：回顾方案", body, salience=salience,
                             project=project_slugs[owner], status=status, updated_at=(reference - timedelta(days=12 - day)).isoformat())
        atomic_write_text(cfg.memory_repo / rel, serialize_document(doc))
    _put_archive(cfg, "archived-highlight", "归档记录不进入标题清单。")

    result = memory_bootstrap(cfg, project=project_slugs[0])
    estimated = _estimate_tokens(result)
    print(f"十个项目与五条标题的启动预览：{estimated} estimated tokens")
    assert estimated <= cfg.search.bootstrap_max_tokens == 4000 and not result["budget_truncated"]
    assert {item["id"]: item["summary"] for item in result["core_summaries"]} == core_expected
    assert all(280 < len(item["summary"]) <= 800 for item in result["core_summaries"])
    assert [item["summary"] for item in result["recent_project_decisions"]] == [decision_summary + "…"] * 3
    assert all(len(item["summary"]) <= 140 for item in result["recent_project_decisions"])
    assert result["current_project"]["project"] == project_slugs[0]
    assert [value["id"] for value in result["recent_project_decisions"]] == ["决策一", "决策二", "决策三"]
    assert all(set(item) == {"id", "project", "summary"} for item in result["active_projects"])
    impressions = {item["project"]: item["summary"] for item in result["active_projects"]}
    assert set(impressions) == set(project_slugs[1:])
    assert len(impressions[project_slugs[1]]) == 60 and impressions[project_slugs[1]].endswith("…")
    assert all(len(text) <= 60 and "后续细节" not in text for text in impressions.values())
    highlights = result["recent_highlights"]
    assert [item["id"] for item in highlights] == expected_highlights
    assert all(set(item) == {"id", "title", "project", "updated_at"} for item in highlights)
    assert not ({item["id"] for item in highlights} & {item["id"] for item in result["recent_project_decisions"]})

    no_project = memory_bootstrap(cfg)
    assert no_project["current_project"] is None and not no_project["recent_project_decisions"]
    assert no_project["core_summaries"] == result["core_summaries"]
    assert {item["project"] for item in no_project["active_projects"]} == set(project_slugs)
    assert len(no_project["recent_highlights"]) == 5 and not no_project["budget_truncated"]
    assert _estimate_tokens(no_project) <= cfg.search.bootstrap_max_tokens


def test_bootstrap_highlight_title_is_clipped_to_budget(memory_cfg: AppConfig) -> None:
    """极长标题也不能突破整份启动响应的预算。"""
    cfg = memory_cfg
    cfg.search.bootstrap_max_tokens = 300
    title = "中文长标题" * 120
    note = memory_write(cfg, "episodic", title, "正文不进入标题清单。")
    result = memory_bootstrap(cfg)
    highlight, = result["recent_highlights"]
    assert highlight["id"] == note["id"] and highlight["title"].endswith("…")
    assert title.startswith(highlight["title"].removesuffix("…"))
    assert 0 < len(highlight["title"]) < len(title)
    assert result["budget_truncated"] and _estimate_tokens(result) <= 300


def test_t4_core_write_only_adds_proposal(memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """核心层快照不变，提案来源和待审批状态可追溯。"""
    cfg = memory_cfg
    init_memory_repo(cfg, init_git=False)
    before = _core_snapshot(cfg.memory_repo)
    assert before
    monkeypatch.setenv("PERSONAL_MEMORY_AGENT", "codex")
    queued = memory_write(cfg, "core", "偏好变更", "使用独立审批", tags=["偏好"])
    assert queued["status"] == "queued_for_approval"
    assert re.fullmatch(r"proposals/\d{4}-\d{2}-\d{2}-core-proposal\.md", queued["proposal_path"])
    proposal = (cfg.memory_repo / queued["proposal_path"]).read_text(encoding="utf-8")
    assert all(value in proposal for value in ("偏好变更", "使用独立审批", "`pending`", "codex", "core/decision_style.md"))
    assert _core_snapshot(cfg.memory_repo) == before
    assert memory_bootstrap(cfg)["pending_proposals_count"] == 1
    with pytest.raises(ValueError, match="target"):
        memory_write(cfg, "archive", "非法目标", "无需落盘")


@pytest.mark.parametrize("target", ["inbox", "episodic", "project", "core"])
def test_v14_explicit_write_redacts_text_and_metadata(memory_cfg: AppConfig, target: str) -> None:
    """四种目标的正文、路径、索引及开场均不泄漏调用方传入的凭据。"""
    secret = "sk-" + "FixtureV14_" * 4
    result = memory_write(memory_cfg, target, f"说明 {secret}", f"正文 {secret}",
                          project=f"项目 {secret}", tags=["普通标签", secret], source_agent=secret)
    path = memory_cfg.memory_repo / result["rel_path"]
    raw = path.read_text(encoding="utf-8")
    assert "FixtureV14_" not in raw + path.name + json.dumps(result, ensure_ascii=False)
    assert "说明 [REDACTED:API_KEY]" in raw and "正文 [REDACTED:API_KEY]" in raw
    assert "普通标签" in raw and raw.count("[REDACTED:API_KEY]") >= 4
    if target != "core":
        with open_db(memory_cfg) as conn:
            row = get_document_row(conn, result["id"])
            assert "FixtureV14_" not in json.dumps(dict(row), ensure_ascii=False)
            assert "redacted-" in row["project"].lower() and "[" not in row["project"]
            assert row["source_agent"] == "[REDACTED:API_KEY]"
            assert "[REDACTED:API_KEY]" in json.loads(row["tags_json"])
    assert "FixtureV14_" not in json.dumps(memory_bootstrap(memory_cfg), ensure_ascii=False)


def test_v14_bootstrap_deduplicates_projects_and_recent_highlights(memory_cfg: AppConfig) -> None:
    """按项目根、更新时间与权重选卡，过滤老历史并去重标题。"""
    cfg = memory_cfg
    now = datetime.now(UTC).replace(microsecond=0)
    secret = "sk-" + "BootstrapV14_" * 30
    cfg.workspace_root = Path("C:/fixture/workspace")

    def put(bucket, key, project, *, age=0, salience=0.6, title="标题", body="印象。", meta=None):
        rel = f"{bucket}/{key}.md"
        doc = MemoryDocument(key, rel, bucket, title, body, salience=salience, project=project,
                             updated_at=(now - timedelta(days=age)).isoformat(), extra_meta=meta or {})
        atomic_write_text(cfg.memory_repo / rel, serialize_document(doc))

    put("projects", "current", "mixed-project")
    put("projects", "old-current", "Ｍｉｘｅｄ Project", age=10)
    for idx in range(12):
        put("projects", f"card-{idx}", f"项目{idx}", age=idx // 2, salience=0.6 + 0.1 * (idx % 2),
            body=f"说明 {secret}" if idx == 0 else "印象。")
    put("projects", "duplicate", "项目０", age=5, salience=1.0)
    put("episodic", "main-highlight", "项目0", title=f"初次验证 {secret}")
    put("episodic", "duplicate-highlight", "项目０", age=1, title="初次验证   [REDACTED:API_KEY]")
    put("episodic", "second", "项目1", age=2, title="初次验证 [REDACTED:API_KEY]")
    put("episodic", "old-backfill", "项目2", title="不可抢占近期", salience=1.0, meta={"source_kind": "backfill"})
    put("episodic", "old-by-date", "项目3", age=30, title="历史结论")
    put("episodic", "old-event", "项目4", title="旧事件", meta={"event_time": (now - timedelta(days=20)).isoformat()})

    result = memory_bootstrap(cfg, cwd="C:/fixture/workspace/Mixed Project/src/foo")
    assert result["current_project"]["id"] == "current"
    assert [row["id"] for row in result["active_projects"]] == [f"card-{idx}" for idx in (1, 0, 3, 2, 5, 4, 7, 6, 9, 8)]
    assert [row["id"] for row in result["recent_highlights"]] == ["main-highlight", "second"]
    rendered = json.dumps(result, ensure_ascii=False)
    assert "BootstrapV14" not in rendered and "[REDACTED:API_KEY]" in rendered
    for key in ("main-highlight", "duplicate-highlight", "second"):
        (cfg.memory_repo / f"episodic/{key}.md").unlink()
    assert memory_bootstrap(cfg)["recent_highlights"] == []
    assert memory_bootstrap(cfg, include_projects=False)["recent_highlights"] == []


def test_v14_bootstrap_redacts_legacy_display_fields_but_keeps_locators(memory_cfg: AppConfig) -> None:
    """手工录入的历史元数据也要脱敏，同时不改变 ID 和相对路径。"""
    cfg = memory_cfg
    fixture = "sk-" + "LegacyBootstrap_" * 4

    def put(doc_id: str, bucket: str, project: str) -> str:
        rel = f"{bucket}/{doc_id}.md"
        doc = MemoryDocument(doc_id, rel, bucket, f"标题 {fixture}", f"摘要 {fixture}", project=project)
        atomic_write_text(cfg.memory_repo / rel, serialize_document(doc))
        return rel

    core_path = put("core-fixture", "core", "")
    current_path = put("current-fixture", "projects", fixture)
    put("other-fixture", "projects", f"另一个 {fixture}")
    put("decision-fixture", "episodic", fixture)
    put("highlight-fixture", "episodic", f"另一个 {fixture}")
    result = memory_bootstrap(cfg, project=fixture)
    assert "LegacyBootstrap_" not in json.dumps(result, ensure_ascii=False)
    core, = result["core_summaries"]
    assert (core["id"], core["rel_path"]) == ("core-fixture", core_path)
    assert core["title"] == "标题 [REDACTED:API_KEY]" and core["summary"] == "摘要 [REDACTED:API_KEY]"
    current = result["current_project"]
    assert (current["id"], current["rel_path"]) == ("current-fixture", current_path)
    assert current["project"] == "[REDACTED:API_KEY]"
    decision, = result["recent_project_decisions"]
    active, = result["active_projects"]
    highlight, = result["recent_highlights"]
    assert decision["summary"] == active["summary"] == "摘要 [REDACTED:API_KEY]"
    assert active["project"] == highlight["project"] == "另一个 [REDACTED:API_KEY]"
    assert highlight["title"] == "标题 [REDACTED:API_KEY]"
    assert "LegacyBootstrap_" not in json.dumps(memory_bootstrap(cfg), ensure_ascii=False)


@pytest.mark.parametrize("action", ["supersede", "archive"])
def test_v14_correct_sanitizes_inherited_and_new_metadata(memory_cfg: AppConfig, action: str) -> None:
    """旧文档的继承元数据和文件名也不随更正或归档传播。"""
    cfg = memory_cfg
    secret = "sk-" + "LegacyCorrect_" * 4
    rel = f"episodic/{secret}.md"
    old = MemoryDocument("legacy-correction", rel, "episodic", secret, secret, project=secret,
                         tags=[secret], source_agent=secret)
    atomic_write_text(cfg.memory_repo / rel, serialize_document(old))
    result = memory_correct(cfg, old.id, action, secret, secret, reason=secret, source_agent=secret)
    assert not (cfg.memory_repo / rel).exists()
    assert "LegacyCorrect_" not in json.dumps(result)
    with open_db(cfg) as conn:
        rows = conn.execute("SELECT * FROM documents").fetchall()
        assert len(rows) == (2 if action == "supersede" else 1)
        for row in rows:
            assert "LegacyCorrect_" not in json.dumps(dict(row), ensure_ascii=False)
            assert "LegacyCorrect_" not in (cfg.memory_repo / row["rel_path"]).read_text(encoding="utf-8")
    corrected, _ = parse_markdown_file(cfg.memory_repo / result["rel_path"], result["rel_path"],
                                       "archive" if action == "archive" else "episodic")
    assert corrected.id == old.id and corrected.extra_meta["correction_reason"] == "[REDACTED:API_KEY]"


def test_v14_memory_correct_supersedes_and_archives_without_touching_core(memory_cfg: AppConfig) -> None:
    """更正替代关系、归档原路径和访问统计，禁止直接改核心。"""
    cfg = memory_cfg
    init_memory_repo(cfg, init_git=False)
    before = _core_snapshot(cfg.memory_repo)
    with pytest.raises(ValueError, match="提案审批"):
        memory_correct(cfg, "core/preferences.md", "archive")
    with pytest.raises(ValueError, match="提案审批"):
        memory_correct(cfg, "core_preferences", "supersede", replacement_content="禁止落盘")
    assert _core_snapshot(cfg.memory_repo) == before

    old = memory_write(cfg, "episodic", "旧结论", "原方案采用旧办法。", project="fixture")
    assert record_access(cfg, old["id"]) == 1
    secret = "sk-" + "CorrectV14_" * 4
    result = memory_correct(cfg, old["id"], "supersede", f"新结论 {secret}", f"验证更新后 {secret}", reason=secret)
    assert result["status"] == "superseded"
    replacement, _ = parse_markdown_file(cfg.memory_repo / result["replacement_rel_path"], result["replacement_rel_path"], "episodic")
    assert replacement.supersedes == [old["id"]] and secret not in replacement.title + replacement.body
    assert old["id"] not in [hit["id"] for hit in memory_search(cfg, "旧结论")["hits"]]
    archived = memory_correct(cfg, result["replacement_rel_path"], "archive")
    assert re.fullmatch(r"archive/\d{4}-\d{2}/[^/]+\.md", archived["rel_path"])
    assert not (cfg.memory_repo / result["replacement_rel_path"]).exists()
    with open_db(cfg) as conn:
        row = get_document_row(conn, archived["id"])
        assert (row["status"], row["tier"], row["bucket"]) == ("archived", "cold", "archive")
        assert get_access_stats(conn, old["id"])["hit_count"] == 1
    assert archived["id"] in [hit["id"] for hit in memory_deep_recall(cfg, "新结论")["hits"]]


def test_correct_project_keeps_identity_history_and_bootstrap(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    card = memory_write(cfg, "project", "北港计划", "历史决定走水路。", project="north", valid_until="2099-09-09")
    fixed = memory_correct(cfg, card["id"], "supersede", new_content="改走铁路。", reason="水位变化")
    assert fixed["replacement_id"] == card["id"] and fixed["replacement_rel_path"] == card["rel_path"]
    read = memory_read(cfg, card["id"])
    assert (read["bucket"], read["status"], read["valid_until"]) == ("projects", "active", "2099-09-09")
    assert "历史决定走水路" in read["content"] and "改走铁路" in read["content"]
    current = memory_bootstrap(cfg, project="north", project_only=True)["current_project"]
    assert current["id"] == card["id"] and "改走铁路" in current["summary"]
    assert [hit["id"] for hit in memory_search(cfg, "改走铁路", project="north")["hits"]] == [card["id"]]


def test_correct_episode_keeps_expiry_and_links_unless_overridden(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    linked = memory_write(cfg, "episodic", "依据", "场地限制")
    old = memory_write(cfg, "episodic", "旧决定", "室外", valid_until="2001-02-03", project="north",
                       related_ids=[linked["id"]])
    fixed = memory_correct(cfg, old["id"], "supersede", replacement_content="室内")
    rel = fixed["replacement_rel_path"]
    doc, _ = parse_markdown_file(cfg.memory_repo / rel, rel, "episodic")
    assert doc.valid_until == "2001-02-03" and doc.related_ids == [linked["id"]]
    assert not memory_bootstrap(cfg, project="north", project_only=True)["recent_project_decisions"]
    fresh = memory_correct(cfg, doc.id, "supersede", replacement_content="不限场地", valid_until="")
    assert memory_read(cfg, fresh["replacement_id"])["valid_until"] == ""


@pytest.mark.parametrize("explicit", [False, True])
def test_correct_episode_preserves_resolved_body_links(memory_cfg: AppConfig, explicit: bool) -> None:
    cfg = memory_cfg
    anchor = memory_write(cfg, "episodic", "锚点卡", "依据")
    other = memory_write(cfg, "episodic", "额外依据", "仅显式关联")
    old = memory_write(cfg, "episodic", "旧卡", "[[锚点卡]] [[锚点卡|依据]] [[旧卡]] [[不存在]]",
                       related_ids=[other["id"], anchor["id"]] if explicit else [], valid_until="2099-01-01")
    memory_write(cfg, "episodic", "反链", "[[旧卡]]")
    expected = {anchor["id"], other["id"]} if explicit else {anchor["id"]}
    assert {link["id"] for link in memory_read(cfg, old["id"])["links"]["outgoing"]} == expected
    fixed = memory_correct(cfg, old["id"], "supersede", new_content="修订后不重复写链接。")
    rel = fixed["replacement_rel_path"]
    doc, _ = parse_markdown_file(cfg.memory_repo / rel, rel, "episodic")
    assert set(doc.related_ids) == expected and len(doc.related_ids) == len(expected)
    assert doc.valid_until == "2099-01-01" and doc.supersedes == [old["id"]]
    assert {link["id"] for link in memory_read(cfg, doc.id)["links"]["outgoing"]} == expected


def test_bootstrap_monthly_source_uses_same_slug_fallback_as_search(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    shared = MemoryDocument("shared", "episodic/shared.md", "episodic", "月梦归纳", "北岸泊位",
                            source_agent="monthly-dream", extra_meta={"source_projects": ["mixed-project", "zeta"]})
    atomic_write_text(cfg.memory_repo / shared.rel_path, serialize_document(shared))
    boot = memory_bootstrap(cfg, project=" Mixed Project ", project_only=True)
    assert [item["id"] for item in boot["recent_project_decisions"]] == ["shared"]
    exact = memory_write(cfg, "episodic", "独立决定", "南岸泊位", project="Mixed Project")
    boot = memory_bootstrap(cfg, project="Mixed Project", project_only=True)
    assert [item["id"] for item in boot["recent_project_decisions"]] == [exact["id"]]


def test_bootstrap_follows_project_merge_and_keeps_source_decisions(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    old = memory_write(cfg, "project", "旧名", "北区", project="north")
    main = memory_write(cfg, "project", "主卡", "新港区", project="port")
    rel = old["rel_path"]
    doc, _ = parse_markdown_file(cfg.memory_repo / rel, rel, "projects")
    doc.status = "superseded"
    doc.extra_meta.update(superseded_by=main["id"], superseded_by_path=main["rel_path"])
    atomic_write_text(cfg.memory_repo / rel, serialize_document(doc))
    episode = memory_write(cfg, "episodic", "北区经验", "旧名下的决定", project="north")
    shared = MemoryDocument("shared", "episodic/shared.md", "episodic", "合并经验", "北岸泊位",
                            extra_meta={"source_projects": ["east", "north"]})
    atomic_write_text(cfg.memory_repo / shared.rel_path, serialize_document(shared))
    boot = memory_bootstrap(cfg, project="north")
    assert boot["current_project"]["id"] == main["id"] and not boot["active_projects"]
    decisions = {row["id"]: row for row in boot["recent_project_decisions"]}
    assert set(decisions) == {episode["id"], "shared"}
    assert decisions["shared"]["source_projects"] == ["east", "north"]
    assert memory_bootstrap(cfg, project="north", project_only=True)["current_project"] == boot["current_project"]


def test_v14_memory_proposals_resolve_entries_and_refresh_index(memory_cfg: AppConfig) -> None:
    """同文件中两条提案分别批准和拒绝，计数逐条归零。"""
    cfg = memory_cfg
    init_memory_repo(cfg, init_git=False)
    a = memory_write(cfg, "core", "同意样例", "候选倾向。")
    b = memory_write(cfg, "core", "拒绝样例", "不应写入核心。")
    assert a["proposal_path"] == b["proposal_path"]
    listed = memory_proposals(cfg, "list")
    assert listed["pending_count"] == memory_bootstrap(cfg)["pending_proposals_count"] == 2
    proposals = {item["title"]: item["proposal_id"] for item in listed["proposals"]}
    approved = memory_proposals(cfg, "approve", proposals["同意样例"], "批准后按中文要点交付。")
    assert approved["status"] == "approved"
    assert approved["publish_status"] == "disabled" and approved["publish_errors"] == []
    assert approved["git_status"] == "skipped" and approved["git_commit_sha"] is None
    with open_db(cfg) as conn:
        assert "批准后按中文要点交付" in get_document_row(conn, "core_preferences")["body"]
    assert memory_bootstrap(cfg)["pending_proposals_count"] == 1
    assert memory_proposals(cfg, "reject", proposals["拒绝样例"])["status"] == "rejected"
    assert memory_proposals(cfg, "list")["proposals"] == []
    assert memory_bootstrap(cfg)["pending_proposals_count"] == 0


@pytest.mark.parametrize("with_edit", [False, True])
def test_v14_legacy_proposal_list_and_approval_redact_text(memory_cfg: AppConfig, with_edit: bool) -> None:
    """模拟旧提案文件，列表与实际批准后的核心正文和索引均脱敏。"""
    cfg = memory_cfg
    init_memory_repo(cfg, init_git=False)
    result = memory_write(cfg, "core", "历史标题 LEGACY_TITLE", "历史建议 LEGACY_CONTENT")
    path = cfg.memory_repo / result["proposal_path"]
    original = path.read_text(encoding="utf-8")
    secret = "sk-" + "LegacyProposal_" * 4
    raw = original.replace("LEGACY_TITLE", secret).replace("LEGACY_CONTENT", secret)
    raw, count = re.subn(r"(?m)^- \*\*原因\*\*：.*$", f"- **原因**：历史依据 {secret}", raw)
    assert count == 1
    atomic_write_text(path, raw)

    listed = memory_proposals(cfg, "list")
    proposal, = listed["proposals"]
    assert secret not in json.dumps(listed, ensure_ascii=False)
    assert proposal["title"] == "历史标题 [REDACTED:API_KEY]"
    assert proposal["reason"] == "历史依据 [REDACTED:API_KEY]"
    assert "历史建议 [REDACTED:API_KEY]" in proposal["suggested_markdown"]
    kwargs = {"edited_content": f"编辑建议 {secret}"} if with_edit else {}
    approved = memory_proposals(cfg, "approve", proposal["proposal_id"], **kwargs)
    assert approved["status"] == "approved" and secret not in json.dumps(approved, ensure_ascii=False)
    assert memory_proposals(cfg, "list")["pending_count"] == 0
    prefix = "编辑建议" if with_edit else "历史建议"
    merged = (cfg.memory_repo / approved["target_path"]).read_text(encoding="utf-8")
    assert secret not in merged and f"{prefix} [REDACTED:API_KEY]" in merged
    with open_db(cfg) as conn:
        row = get_document_row(conn, "core_preferences")
        assert secret not in row["body"] and f"{prefix} [REDACTED:API_KEY]" in row["body"]


def test_long_hit_read_and_resume_by_character(memory_cfg: AppConfig) -> None:
    body = "历史说明。" * 1400 + "\n\n最终决定采用雪松协议。\n\n" + "后续说明。" * 1300
    doc = MemoryDocument("long", "episodic/long.md", "episodic", "长卡", body, source_agent="fixture",
                         valid_until="2099-01-01", extra_meta={"event_time": "2024-06-01T12:00:00+08:00"})
    path = memory_cfg.memory_repo / doc.rel_path
    raw = atomic_write_text(path, serialize_document(doc))
    hit, = memory_search(memory_cfg, "雪松协议")["hits"]
    assert "雪松协议" in hit["snippet"] and "雪松协议" in hit["matched_excerpt"]
    assert hit["match_offset"] == body.index("雪松协议") and hit["updated_at"] == doc.updated_at
    assert hit["match_reason"] == "正文段落"
    first = memory_read(memory_cfg, doc.id)
    assert first["offset"] == 0 and first["truncated"] and 0 < first["next_offset"] <= 6000
    part = memory_read(memory_cfg, doc.id, offset=hit["match_offset"])
    assert part["offset"] == body.index("最终决定") and part["content"].startswith("最终决定采用雪松协议。")
    assert part["truncated"] and len(part["content"]) <= 6000 and part["total_chars"] == len(body)
    assert part["source"] == "fixture" and part["event_date"] == "2024-06-01"
    assert part["valid_until"] == "2099-01-01" and part["body_hash"] == first["body_hash"]
    assert hashlib.sha256(body.encode()).hexdigest().startswith(part["body_hash"]) and part["body_hash"]
    cursor = 0
    while cursor < len(body):
        page = memory_read(memory_cfg, doc.id, offset=cursor)
        assert page["offset"] == cursor and len(page["content"]) <= 6000
        if not page["truncated"]:
            assert page["next_offset"] is None and page["content"] == body[cursor:]
            break
        end = page["next_offset"]
        assert cursor < end < len(body) and page["content"].startswith(body[cursor:end].rstrip())
        cursor = end
    assert path.read_bytes() == raw


def test_project_only_without_card_prioritizes_current_correction(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    init_memory_repo(cfg, init_git=False)
    memory_write(cfg, "project", "旁支", "不应出现", project="elsewhere")
    memory_write(cfg, "episodic", "别处决定", "不应出现", project="elsewhere")
    memory_write(cfg, "episodic", "过期", "已失效", 1, project="demo", valid_until="2000-01-01")
    for i in range(4):
        old = MemoryDocument(f"old{i}", f"episodic/old{i}.md", "episodic", "早期高分", "历史", project="demo",
                             salience=1.0, updated_at="2001-01-01T00:00:00+08:00", extra_meta={"source_kind": "backfill"})
        atomic_write_text(cfg.memory_repo / old.rel_path, serialize_document(old))
    original = memory_write(cfg, "episodic", "旧决定", "采用甲", 0.2, project="demo")
    fix = memory_correct(cfg, original["id"], "supersede", "更正", "采用乙")
    full = memory_bootstrap(cfg, project="demo")
    assert full["current_project"] is None and full["recent_project_decisions"]
    assert full["project_match_source"] == "explicit" and full["core_summaries"]
    data = memory_bootstrap(cfg, cwd=str(cfg.workspace_root / "demo" / "src"), project_only=True)
    assert (data["resolved_project"], data["project_match_source"]) == ("demo", "cwd")
    assert data["recent_project_decisions"][0]["id"] == fix["replacement_id"]
    assert all(item["title"] != "过期" for item in data["recent_project_decisions"])
    assert not data["core_summaries"] and not data["recent_highlights"] and not data["active_projects"]
    empty = memory_bootstrap(cfg, project_only=True)
    assert empty["project_match_source"] == "none" and not empty["recent_project_decisions"]


def test_bootstrap_protects_current_card_and_decision_under_pressure(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    cfg.search.bootstrap_max_tokens = 1000
    for name in ("profile", "preferences", "decision_style", "rules"):
        doc = MemoryDocument(f"core_{name}", f"core/{name}.md", "core", name, "重要内容" * 200)
        atomic_write_text(cfg.memory_repo / doc.rel_path, serialize_document(doc))
    card = memory_write(cfg, "project", "现况", "进行中", project="demo")
    decision = memory_write(cfg, "episodic", "新决定", "改用离线版", project="demo")
    result = memory_bootstrap(cfg, project="demo")
    assert result["current_project"]["id"] == card["id"]
    assert result["recent_project_decisions"][0]["id"] == decision["id"]
    assert len(result["core_summaries"]) == 4 and result["budget_truncated"]
    assert "core_summaries" in result["truncated_sections"] and _estimate_tokens(result) <= 1000
    delta = memory_bootstrap(cfg, project="demo", project_only=True)
    assert delta["current_project"] == result["current_project"] and not delta["truncated_sections"]


def test_expired_project_is_not_in_bootstrap(memory_cfg: AppConfig) -> None:
    memory_write(memory_cfg, "project", "停用", "过期状态", project="retired", valid_until="2000-01-01")
    memory_write(memory_cfg, "episodic", "仍有效", "长期教训", project="retired")
    assert not memory_bootstrap(memory_cfg)["active_projects"]
    data = memory_bootstrap(memory_cfg, project="retired")
    assert data["current_project"] is None and data["recent_project_decisions"][0]["title"] == "仍有效"


def test_cold_project_scope(memory_cfg: AppConfig) -> None:
    for project in ("alpha", "alpha-copy"):
        doc = MemoryDocument(project, f"archive/{project}.md", "archive", "北岸方案", "冷库经验",
                             project=project, status="archived", tier="cold")
        atomic_write_text(memory_cfg.memory_repo / doc.rel_path, serialize_document(doc))
    assert len(memory_deep_recall(memory_cfg, "北岸方案")["hits"]) == 2
    hit, = memory_deep_recall(memory_cfg, "北岸方案", project="alpha")["hits"]
    assert hit["project"] == "alpha" and not memory_deep_recall(memory_cfg, "北岸方案", project="other")["hits"]


def test_restore_custom_project_card_preserves_original_path_and_bootstrap(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    card = MemoryDocument("custom-pier", "projects/north-pier.md", "projects", "北港", "沿岸泊位", project="pier")
    atomic_write_text(cfg.memory_repo / card.rel_path, serialize_document(card))
    archived = memory_correct(cfg, card.id, "archive")
    assert memory_read(cfg, archived["rel_path"])["archived"]
    restored = memory_read(cfg, card.id, restore=True)
    assert restored["rel_path"] == card.rel_path and restored["bucket"] == "projects"
    assert memory_bootstrap(cfg, project="pier", project_only=True)["current_project"]["id"] == card.id
    assert not memory_read(cfg, card.id, restore=True)["reactivated"]


@pytest.mark.parametrize("failure", ["index", "commit", "new_edited", "archive_occupied"])
def test_failed_restore_rolls_back_only_own_bytes(memory_cfg: AppConfig, monkeypatch, failure: str) -> None:
    from personal_memory.mcp_server import tools

    cfg = memory_cfg
    card = memory_write(cfg, "project", "北港", "冷卡原始记录", project="port")
    archived = memory_correct(cfg, card["id"], "archive")
    cold = cfg.memory_repo / archived["rel_path"]
    active = cfg.memory_repo / card["rel_path"]
    before = cold.read_bytes()
    assert memory_read(cfg, card["id"])["hit_count"] == 1
    index_file = tools._index_file

    def fail_after_move(conn, path, rel, bucket):
        assert path == active and active.exists() and not cold.exists()
        if failure == "commit":
            index_file(conn, path, rel, bucket)
            # 真实 SQLite 提交时触发延期外键检查，事务内的建表也随之撤销。
            conn.execute("CREATE TABLE invalid_ref (ref TEXT REFERENCES documents(id) DEFERRABLE INITIALLY DEFERRED)")
            conn.execute("INSERT INTO invalid_ref VALUES ('missing')")
            return
        if failure == "new_edited":
            active.write_bytes(b"external active draft\n")
        if failure == "archive_occupied":
            cold.write_bytes(b"external archive draft\n")
        raise OSError("index write failed")

    monkeypatch.setattr(tools, "_index_file", fail_after_move)
    with pytest.raises(sqlite3.IntegrityError if failure == "commit" else OSError):
        memory_read(cfg, archived["rel_path"], restore=True)
    with open_db(cfg) as conn:
        assert get_document_row(conn, card["id"])["rel_path"] == archived["rel_path"]
        stats = get_access_stats(conn, card["id"])
        assert stats["hit_count"] == 1 and not stats["reactivated_at"]
    if failure == "new_edited":
        assert active.read_bytes() == b"external active draft\n"
    elif failure == "archive_occupied":
        assert cold.read_bytes() == b"external archive draft\n" and active.exists()
    else:
        assert cold.read_bytes() == before and not active.exists()
        assert memory_read(cfg, card["id"])["archived"]


def _duplicate_archive(cfg: AppConfig) -> tuple[str, Path, Path]:
    card = memory_write(cfg, "project", "北港", "旧记录", project="port")
    archived = memory_correct(cfg, card["id"], "archive")
    cold = cfg.memory_repo / archived["rel_path"]
    active = cfg.memory_repo / card["rel_path"]
    other = MemoryDocument(card["id"], card["rel_path"], "projects", "北港", "独立改稿", project="port")
    atomic_write_text(active, serialize_document(other))
    os.utime(cold, (1000, 1000))
    return card["id"], cold, active


def test_explicit_archive_path_reports_duplicate_id_without_touching_files(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    doc_id, cold, active = _duplicate_archive(cfg)
    before = (cold.read_bytes(), active.read_bytes())
    with pytest.raises(ValueError, match="冲突"):
        memory_read(cfg, cold.relative_to(cfg.memory_repo).as_posix().replace("/", "\\"))
    with pytest.raises(ValueError, match="冲突"):
        memory_read(cfg, doc_id, restore=True)
    assert (cold.read_bytes(), active.read_bytes()) == before
    assert memory_read(cfg, doc_id)["content"] == "独立改稿"


def test_newer_archive_rejects_duplicate_on_plain_read(memory_cfg: AppConfig) -> None:
    doc_id, cold, active = _duplicate_archive(memory_cfg)
    os.utime(active, (1000, 1000))
    os.utime(cold, (2000, 2000))
    before = cold.read_bytes(), active.read_bytes()
    for ref in (cold.relative_to(memory_cfg.memory_repo).as_posix(), doc_id):
        with pytest.raises(ValueError, match="冷热两层存在同 ID 原件冲突"):
            memory_read(memory_cfg, ref)
    assert (cold.read_bytes(), active.read_bytes()) == before


def test_t5_cold_recall_and_reactivation(memory_cfg: AppConfig) -> None:
    """冷层只在穿透查询命中，显式恢复才迁移，保留既有访问统计。"""
    cfg = memory_cfg
    doc_id = "archived_labels"
    old = _put_archive(cfg, doc_id, "终端标签打印离线队列，适合冷层穿透测试。")
    term = "标签打印"
    assert memory_search(cfg, term)["hits"] == []
    recall = memory_deep_recall(cfg, term)
    assert [(hit["id"], hit["bucket"]) for hit in recall["hits"]] == [(doc_id, "archive")]
    assert "memory_read" in recall["hint"]
    assert record_access(cfg, doc_id) == 1

    preview = memory_read(cfg, f"archive\\{old.name}")
    assert preview["archived"] is True and preview["reactivated"] is False
    assert preview["hit_count"] == 2 and term in preview["content"] and old.exists()
    assert not memory_search(cfg, term)["hits"]
    with open_db(cfg) as conn:
        assert not get_access_stats(conn, doc_id)["reactivated_at"]
    response = memory_read(cfg, doc_id, restore=True)
    assert response["id"] == doc_id and not response["archived"]
    assert response["reactivated"] and response["hit_count"] == 3
    assert (response["bucket"], response["tier"], response["status"]) == ("episodic", "warm", "active")
    assert term in response["content"] and not old.exists()
    destination = cfg.memory_repo / response["rel_path"]
    assert destination == cfg.memory_repo / "episodic" / old.name
    moved, _ = parse_markdown_file(destination, response["rel_path"], "episodic")
    assert (moved.id, moved.tier, moved.status) == (doc_id, "warm", "active")
    with open_db(cfg) as conn:
        assert get_document_row(conn, f"archive/{old.name}") is None
        assert get_document_row(conn, doc_id)["rel_path"] == response["rel_path"]
        stat = get_access_stats(conn, doc_id)
        assert stat["hit_count"] == 3 and stat["reactivated_at"] and stat["last_accessed"]
    assert [hit["id"] for hit in memory_search(cfg, term)["hits"]] == [doc_id]
    assert not memory_deep_recall(cfg, term)["hits"]
    assert not memory_read(cfg, doc_id)["reactivated"]


def test_t7_cli_rebuild_restores_count_and_ranked_results(
    memory_cfg: AppConfig, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """移除 SQLite 主文件和侧车后，从 Markdown 重建相同的查询结果。"""
    monkeypatch.delenv("PERSONAL_MEMORY_CONFIG", raising=False)
    cfg = memory_cfg
    for target, title in (("inbox", "SQLite WAL 碎片"), ("episodic", "SQLite WAL 经验"), ("project", "SQLite WAL 背景")):
        memory_write(cfg, target, title, "SQLite WAL 可同时服务读写请求。", project="audit")
    _put_archive(cfg, "wal_old", "SQLite WAL 旧版结论。")
    expected_search = memory_search(cfg, "SQLite WAL")
    expected_archive = memory_deep_recall(cfg, "SQLite WAL")
    assert expected_search["hits"] and expected_archive["hits"]
    expected_count = sync_index(cfg)["total"]
    assert expected_count == 4
    for suffix in ("-wal", "-shm", ""):
        cfg.db_path.with_name(cfg.db_path.name + suffix).unlink(missing_ok=True)
    assert not cfg.db_path.exists()
    assert cli.main(["--repo", str(cfg.memory_repo), "rebuild-index"]) == 0
    assert f"total={expected_count}" in capsys.readouterr().out
    assert memory_search(cfg, "SQLite WAL") == expected_search
    assert memory_deep_recall(cfg, "SQLite WAL") == expected_archive
    with open_db(cfg) as conn:
        assert conn.execute("SELECT count(*) FROM documents").fetchone()[0] == expected_count


def test_tiny_search_budget_keeps_anchor_without_misleading_prefix(memory_cfg: AppConfig) -> None:
    body = "前" * 18 + "雪松协议" + "后" * 8
    doc = MemoryDocument("a", "episodic/a.md", "episodic", "样例", body)
    atomic_write_text(memory_cfg.memory_repo / doc.rel_path, serialize_document(doc))
    full = memory_search(memory_cfg, "雪松协议")
    # 分别覆盖只剩两个字符给原文片段、连兼容摘要也需要缩短的预算。
    for limit in (157, _estimate_tokens(full) - len(body) + 2):
        memory_cfg.search.search_max_tokens = limit
        result = memory_search(memory_cfg, "雪松协议")
        assert result["budget_truncated"] and _estimate_tokens(result) <= limit
        hit, = result["hits"]
        assert hit["match_offset"] == 18 and "雪松协议" in hit["snippet"]
        excerpt = hit["matched_excerpt"]
        assert not excerpt or (excerpt in body and "雪松协议" in excerpt)


def test_compact_budgets_snippets_and_paragraph_boundary(memory_cfg: AppConfig) -> None:
    """超量内容在序列化预算和正文段落限制下截断。"""
    cfg = memory_cfg
    cfg.search.bootstrap_max_tokens = 620
    cfg.search.search_max_tokens = 700
    cfg.search.snippet_max_chars = 42
    memory_write(cfg, "project", "当前项目背景", "简洁项目摘要", project="Audit Client")
    for idx in range(8):
        rel = f"core/c{idx}.md"
        doc = MemoryDocument(f"c{idx}", rel, "core", "共同主题", "预算校验" * 25, tier="hot")
        atomic_write_text(cfg.memory_repo / rel, serialize_document(doc))
        _put_archive(cfg, f"old{idx}", "预算校验" * 25)
        memory_write(cfg, "inbox", f"预算校验条目 {idx}", "包含片段和多条命中。" * 30)
    bootstrap = memory_bootstrap(cfg, cwd="C:\\workspace\\Audit Client\\")
    assert bootstrap["current_project"]["project"] == "audit-client" and bootstrap["recent_project_decisions"] == []
    assert bootstrap["budget_truncated"] and "core_summaries" in bootstrap["truncated_sections"]
    assert {item["id"] for item in bootstrap["core_summaries"]} == {f"c{idx}" for idx in range(8)}
    assert _estimate_tokens(bootstrap) <= cfg.search.bootstrap_max_tokens
    assert memory_bootstrap(cfg, project="audit-client", include_projects=False)["active_projects"] == []

    for result in (memory_search(cfg, "预算校验", top_k=20), memory_deep_recall(cfg, "预算校验", top_k=20)):
        assert result["budget_truncated"] and result["hits"]
        assert result["total_returned"] == len(result["hits"])
        assert _estimate_tokens(result) <= cfg.search.search_max_tokens
        assert all(len(hit["snippet"]) <= cfg.search.snippet_max_chars for hit in result["hits"])
    query = ('"\\\n长查询' * 200)
    echoed = memory_search(cfg, query, top_k=0)
    assert echoed["budget_truncated"] and query.startswith(echoed["query"])
    assert _estimate_tokens(echoed) <= cfg.search.search_max_tokens

    first_paragraph = "段落一" * 1200
    written = memory_write(cfg, "episodic", "大正文", first_paragraph + "\n\n" + "段落二" * 1200)
    response = memory_read(cfg, written["id"])
    assert len(response["content"]) <= 6000
    assert response["content"].startswith(first_paragraph + "\n\n[")
    assert "段落二" not in response["content"] and written["rel_path"] in response["content"]
    oversized = memory_write(cfg, "episodic", "无分段正文", "字" * 6100)
    assert len(memory_read(cfg, oversized["id"])["content"]) <= 6000


def test_doctor_does_not_write_and_hides_secret(
    memory_cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """体检仅监测配置和索引状态，不输出密钥材料或创建 SQLite 侧车。"""
    cfg = memory_cfg
    monkeypatch.delenv("PERSONAL_MEMORY_CONFIG", raising=False)
    monkeypatch.setenv("MEMORY_DOCTOR_FAKE_KEY", "fixture-only-value")
    conf = tmp_path / "doctor.toml"
    conf.write_text('[dream]\napi_key_env = "MEMORY_DOCTOR_FAKE_KEY"\n', encoding="utf-8")
    base = ["--config", str(conf), "--repo", str(cfg.memory_repo)]
    assert cli.main([*base, "init", "--no-git"]) == 0
    capsys.readouterr()
    before = {
        path.relative_to(cfg.memory_repo): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in cfg.memory_repo.rglob("*") if path.is_file()
    }
    assert cli.main([*base, "doctor"]) == 0
    captured = capsys.readouterr()
    assert "已配置" in captured.out and "fixture-only-value" not in captured.out + captured.err
    assert before == {
        path.relative_to(cfg.memory_repo): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in cfg.memory_repo.rglob("*") if path.is_file()
    }
    atomic_write_text(cfg.memory_repo / "core" / "preferences.md", "新内容尚未进入索引。")
    assert cli.main([*base, "doctor"]) == 1
    assert "不一致" in capsys.readouterr().out


@pytest.mark.slow
def test_stdio_mcp_registers_and_calls_seven_tools(memory_cfg: AppConfig, tmp_path: Path) -> None:
    """从仓外启动 Stdio 进程，逐行验证真实 JSON-RPC 握手与字典结果。"""
    config = tmp_path / "stdio.toml"
    config.write_text(f'[paths]\nmemory_repo = {json.dumps(memory_cfg.memory_repo.as_posix(), ensure_ascii=False)}\n', encoding="utf-8")
    env = {**os.environ, "PERSONAL_MEMORY_CONFIG": str(config), "PERSONAL_MEMORY_AGENT": "antigravity"}
    env.pop("PERSONAL_MEMORY_REPO", None)
    responses: Queue[str] = Queue()
    request_number = 0
    with subprocess.Popen(
        [sys.executable, "-B", "-m", "personal_memory.cli", "serve"], cwd=tmp_path, env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8",
    ) as process:
        assert process.stdin is not None and process.stdout is not None and process.stderr is not None

        def collect_stdout() -> None:
            """读取每一行，连同任何协议外输出一起验证。"""
            for line in process.stdout:
                responses.put(line)
            responses.put("")

        reader = Thread(target=collect_stdout, daemon=True)
        reader.start()

        def send(method: str, params: dict | None = None, notification: bool = False) -> dict:
            """发起单个 JSON-RPC 方法，通知无需等待结果。"""
            nonlocal request_number
            request = {"jsonrpc": "2.0", "method": method}
            if params is not None:
                request["params"] = params
            if not notification:
                request_number += 1
                request["id"] = request_number
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()
            if notification:
                return {}
            line = responses.get(timeout=20)
            assert line, "服务器在响应前关闭了 stdout"
            reply = json.loads(line)
            assert reply["id"] == request_number and "error" not in reply, reply
            return reply["result"]

        try:
            initialized = send("initialize", {
                "protocolVersion": LATEST_PROTOCOL_VERSION, "capabilities": {},
                "clientInfo": {"name": "stdio-test", "version": "1"},
            })
            assert initialized["serverInfo"]["name"] == "personal-memory"
            send("notifications/initialized", notification=True)
            listed = send("tools/list")["tools"]
            assert {tool["name"] for tool in listed} == {
                "memory_bootstrap", "memory_deep_recall", "memory_read", "memory_search", "memory_write",
                "memory_correct", "memory_proposals",
            }
            assert "本地工作台" in next(tool["description"] for tool in listed if tool["name"] == "memory_proposals")
            search_description = next(tool["description"] for tool in listed if tool["name"] == "memory_search")
            assert "完整项目" in search_description and "旧 slug" in search_description and "加权" not in search_description
            for hint in ("微信工作交接", 'project="wechat-work"', 'project="wechat-personal"', "主动先查"):
                assert hint in search_description
                assert hint in initialized["instructions"]
            assert all(tool["outputSchema"]["type"] == "object" for tool in listed)
            schemas = {tool["name"]: tool["inputSchema"]["properties"] for tool in listed}
            assert schemas["memory_bootstrap"]["project_only"]["default"] is False
            assert schemas["memory_read"]["offset"]["default"] == 0
            assert schemas["memory_read"]["restore"]["default"] is False
            assert schemas["memory_read"]["restore"]["type"] == "boolean"
            assert "project" in schemas["memory_deep_recall"]

            def call(name: str, arguments: dict) -> dict:
                """验证结构化响应与文本兼容响应内容一致。"""
                result = send("tools/call", {"name": name, "arguments": arguments})
                assert not result.get("isError"), result
                text = result["content"][0]["text"]
                assert json.loads(text) == result["structuredContent"]
                assert text == json.dumps(result["structuredContent"], ensure_ascii=False, separators=(",", ":"))
                return result["structuredContent"]

            assert call("memory_bootstrap", {})["pending_proposals_count"] == 0
            # 一次真实协议调用包含原任务和下一步线索。无参数的普通查找仍走既有路径。
            seed = call("memory_write", {"target": "episodic", "title": "货运", "content": "包装防潮要求用密封罐。"})
            focused = call("memory_search", {"query": "春茶装车", "next_step": "包装防潮要求"})
            assert [item["id"] for item in focused["hits"]] == [seed["id"]]
            assert "密封罐" in focused["hits"][0]["snippet"]
            assert call("memory_search", {"query": "春茶装车", "next_step": "包装防潮要求",
                                          "subject": "咖啡"})["hits"] == []
            note = call("memory_write", {"target": "inbox", "title": "真实协议测试", "content": "端到端探活",
                                         "valid_until": "2099-08-20T09:00:00+08:00"})
            hit, = call("memory_search", {"query": "端到端探活"})["hits"]
            assert hit["id"] == note["id"] and hit["valid_until"] == "2099-08-20T09:00:00+08:00"
            assert call("memory_read", {"id_or_path": note["id"]})["hit_count"] == 1
            assert not call("memory_deep_recall", {"query": "端到端探活"})["hits"]
            assert call("memory_proposals", {"action": "list"})["pending_count"] == 0
            moved = call("memory_correct", {"id_or_path": note["id"], "action": "archive"})
            assert moved["status"] == "archived"
            persisted, _ = parse_markdown_file(memory_cfg.memory_repo / moved["rel_path"], moved["rel_path"], "archive")
            assert persisted.source_agent == "antigravity"
            assert call("memory_read", {"id_or_path": note["id"]})["archived"]
            assert call("memory_read", {"id_or_path": note["id"], "restore": True})["reactivated"]

            doc_id, cold, active = _duplicate_archive(memory_cfg)
            before = (cold.read_bytes(), active.read_bytes())
            for newest, older in ((active, cold), (cold, active)):
                os.utime(older, (1000, 1000))
                os.utime(newest, (2000, 2000))
                for ref in (cold.relative_to(memory_cfg.memory_repo).as_posix(), doc_id):
                    result = send("tools/call", {"name": "memory_read", "arguments": {"id_or_path": ref, "restore": True}})
                    assert result.get("isError"), result
                    message = result["content"][0]["text"]
                    assert all(word in message for word in ("冷热", "同 ID", "冲突", "人工")), message
                    assert (cold.read_bytes(), active.read_bytes()) == before
            process.stdin.close()
            assert process.wait(timeout=10) == 0
            reader.join(timeout=5)
            assert not reader.is_alive()
            assert responses.get_nowait() == "" and responses.empty()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)
