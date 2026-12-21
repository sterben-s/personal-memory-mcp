"""验证月梦、项目活跃度、报告和 Windows 任务预览。"""

from datetime import datetime, timedelta
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from personal_memory import cli
from personal_memory.config import AppConfig
from personal_memory.dream import DreamLock, MockLLMClient
from personal_memory.dream.monthly import run_monthly_dream
from personal_memory.index import open_db, record_access, sync_index
from personal_memory.mcp_server.tools import memory_search
from personal_memory.models import CHINA_TZ
from personal_memory.storage.git_ops import git_worktree_status, run_git
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file, serialize_document
from personal_memory.storage.repo import (
    append_core_proposal, init_memory_repo, list_pending_proposals, upsert_project_note, write_episodic_note_with_bytes,
)
from personal_memory.ui.server import search_docs
from test_ui_server import LiveServer

_NOW = datetime(2031, 5, 20, 15, tzinfo=CHINA_TZ)
_MONTH = {"monthly_narrative": "月初完成离线测试，随后把验证步骤整理给下一组维护人员。" * 16, "project_merges": []}
_COMPACT = {"title": "合并交付习惯", "reason": "去掉重复示例。", "compacted_markdown": "- 使用虚构样本验证离线交付。", "removed_notes": []}


@pytest.fixture
def cfg(tmp_path):
    config = AppConfig(memory_repo=tmp_path / "memory", workspace_root=tmp_path)
    init_memory_repo(config, init_git=False)
    return config


def _project(cfg, slug, keyword, age):
    doc, path = upsert_project_note(cfg.memory_repo, slug, keyword, f"{keyword}使用合成样本。")
    doc.updated_at = (_NOW - timedelta(days=age)).isoformat()
    atomic_write_text(path, serialize_document(doc))
    return doc, path


def _episode(cfg, name, age, project="sample", *, valid_until=""):
    occurred = _NOW - timedelta(days=age)
    return write_episodic_note_with_bytes(cfg.memory_repo, name, "合成材料用于离线验证。", project=project,
                                        timestamp=occurred.isoformat(), valid_until=valid_until)[:2]


def _core(cfg, name):
    rel = f"core/{name}"
    path = cfg.memory_repo / rel
    doc, _ = parse_markdown_file(path, rel, "core")
    doc.body = "- 对外示例全部采用合成样本。\n" * 72
    atomic_write_text(path, serialize_document(doc))


def _merged(*docs):
    return {"merged_episodic": [{"title": "复用离线样本", "content": "用合成样本复现同一类离线约束。",
                                "supersedes_ids": [doc.id for doc in docs]}]}


@pytest.mark.slow
def test_monthly_combines_cross_week_episodes_and_project_aliases_and_proposes_core(cfg, monkeypatch):
    repo = cfg.memory_repo
    first, first_path = _episode(cfg, "窗口第一天", 30)
    second, second_path = _episode(cfg, "已结束的最近一天", 1, project="sample-alias")
    outside, outside_path = _episode(cfg, "窗口之外", 31)
    today, today_path = _episode(cfg, "还未结束的当天", 0)
    main, main_path = _project(cfg, "sample", "示例主项目", 40)
    alias, alias_path = _project(cfg, "sample-alias", "示例分身", 50)
    dormant, dormant_path = _project(cfg, "dormant", "休眠项目", 31)
    read_recently, read_path = _project(cfg, "read", "已读项目", 70)
    hit, hit_path = _project(cfg, "hit", "圆锥梭织", 46)
    web_hit, web_hit_path = _project(cfg, "web-hit", "斑纹纸鸢", 80)
    boundary, boundary_path = _project(cfg, "boundary", "三十天边界", 30)
    _core(cfg, "preferences.md")
    _core(cfg, "decision_style.md")
    _core(cfg, "rules.md")
    append_core_proposal(repo, "已有精简", "- 用合成样本。", target_file="decision_style.md", mode="rewrite")
    append_core_proposal(repo, "已有补充", "- 交付前核对样本范围。", target_file="rules.md")
    core_before = {path: path.read_bytes() for path in (repo / "core").glob("*.md")}
    unchanged = {path: path.read_bytes() for path in (outside_path, today_path, dormant_path, read_path, hit_path, web_hit_path, boundary_path)}
    init_memory_repo(cfg, init_git=True)
    sync_index(cfg)
    from personal_memory.index import indexer

    monkeypatch.setattr(indexer, "now_iso", lambda: (_NOW - timedelta(days=3)).isoformat())
    record_access(cfg, read_recently.id)
    assert hit.id in {row["id"] for row in memory_search(cfg, "圆锥梭织")["hits"]}
    assert web_hit.id in {row["id"] for row in search_docs(cfg, "斑纹纸鸢")["items"]}
    with open_db(cfg) as conn:
        assert dict(conn.execute("SELECT doc_id, last_hit FROM project_search_hits")) == {
            hit.id: (_NOW - timedelta(days=3)).isoformat(), web_hit.id: (_NOW - timedelta(days=3)).isoformat(),
        }
    assert not git_worktree_status(repo)
    atomic_write_text(repo / "inbox/backfill/fixture.md", "未处理的虚构片段。")
    overview = {**_MONTH, "project_merges": [{"primary_id": main.id, "secondary_ids": [alias.id],
                "title": "统一项目", "content": "保留两份项目卡中的离线约束。", "reason": "归属同一交付工程。"}]}
    client = MockLLMClient([(_merged(first, second), 80), (overview, 100), (_COMPACT, 50)])
    result = run_monthly_dream(cfg, now=_NOW, llm_client=client)

    assert result["status"] == "success", result
    assert (result["window_start"], result["window_end"]) == ("2031-04-20", "2031-05-19")
    assert result["preview"]["active_episodic"] == 2
    assert result["model_calls"] == 3 and result["tokens_used"] == 230
    assert [row["project_id"] for row in result["archive_suggestions"]] == [dormant.id]
    merged, = result["episodic_merges"]
    doc, _ = parse_markdown_file(repo / merged["path"], merged["path"], "episodic")
    assert doc.project == "" and doc.source_agent == "monthly-dream" and doc.supersedes == [first.id, second.id]
    at_model = json.loads(client.calls[0][1])["episodic"]
    assert {row["id"] for row in at_model} == {first.id, second.id} and {outside.id, today.id}.isdisjoint(row["id"] for row in at_model)
    for source, path in [(first, first_path), (second, second_path)]:
        old, _ = parse_markdown_file(path, source.rel_path, "episodic")
        assert old.status == "superseded" and old.body == source.body and old.extra_meta["superseded_by"] == doc.id
    primary, _ = parse_markdown_file(main_path, main.rel_path, "projects")
    secondary, _ = parse_markdown_file(alias_path, alias.rel_path, "projects")
    assert alias.id in primary.supersedes and secondary.status == "superseded"
    assert secondary.extra_meta["superseded_by_path"] == main.rel_path
    assert all(path.read_bytes() == raw for path, raw in {**unchanged, **core_before}.items())
    pending = list_pending_proposals(repo)
    assert {(row["target_file"], row["mode"]) for row in pending} == {
        ("preferences.md", "rewrite"), ("decision_style.md", "rewrite"), ("rules.md", "append"),
    }
    assert len(result["core_compactions"]) == 1 and result["core_compactions"][0]["target_file"] == "preferences.md"
    assert result["git_commit_sha"] and "inbox/backfill/fixture.md" in git_worktree_status(repo)
    names = run_git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", "-z", "HEAD").stdout
    changed = set(names.rstrip("\0").split("\0"))
    assert changed == {doc.rel_path, first.rel_path, second.rel_path, main.rel_path, alias.rel_path, result["core_compactions"][0]["path"]}

    day = _NOW.date().isoformat()
    atomic_write_text(repo / "logs" / f"{day}-weekly-dream-report.md", "# 周梦\n")
    atomic_write_text(repo / "logs" / f"{day}-dream-report.md", "# 晨报\n")
    assert result["report_path"] == f"logs/{day}-monthly-dream-report.md"
    with LiveServer(cfg) as server:
        reports = server.get("/api/reports")["reports"]
        opened = server.get(f"/api/report?date={day}&kind=monthly")
        assert [row["kind"] for row in reports] == ["monthly", "weekly", "daily"]
        assert opened["kind"] == "monthly"
        assert "建议归档的低活跃项目清单" in opened["content"] and "休眠项目" in opened["content"]
        assert "本月主线" in opened["content"] and "核心精简提案" in opened["content"]
        assert "decision_style.md：已有待审整篇替换提案" in opened["content"]
        assert "rules.md：已有待审追加提案，请先审批后再精简。" in opened["content"]


def test_monthly_cross_project_merge_records_sorted_unique_origins(cfg):
    first, _ = _episode(cfg, "首轮", 25, project="zeta")
    second, _ = _episode(cfg, "复核", 14, project="alpha")
    third, _ = _episode(cfg, "复用", 1, project="zeta")
    client = MockLLMClient([(_merged(first, second, third), 5), (_MONTH, 5)])
    result = run_monthly_dream(cfg, now=_NOW, llm_client=client)
    merged, = result["episodic_merges"]
    rel = merged["path"]
    card, _ = parse_markdown_file(cfg.memory_repo / rel, rel, "episodic")
    assert card.project == "" and card.extra_meta["source_projects"] == ["alpha", "zeta"]


@pytest.mark.parametrize("case", ["same-week", "different-deadlines"])
def test_monthly_rejects_ineligible_episode_merge(cfg, case):
    first, path = _episode(cfg, "第一张", 15)
    other, _ = _episode(cfg, "第二张", 14 if case == "same-week" else 1,
                        valid_until="2031-05-30" if case == "different-deadlines" else "")
    _episode(cfg, "跨周参考", 25)
    original = path.read_bytes()
    report = run_monthly_dream(cfg, now=_NOW, llm_client=MockLLMClient([(_merged(first, other), 5), (_MONTH, 5)]))
    assert report["status"] == "partial" and report["episodic_merges"] == []
    assert path.read_bytes() == original


def test_monthly_preview_is_readonly_and_cli_returns_one_on_lock(cfg, capsys, monkeypatch):
    from personal_memory.dream import monthly

    _core(cfg, "rules.md")
    _core(cfg, "preferences.md")
    _episode(cfg, "一周前", 8)
    _episode(cfg, "两周前", 15)
    repo = cfg.memory_repo
    append_core_proposal(repo, "已有补充", "- 交付前核对样本范围。", target_file="rules.md")
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in repo.rglob("*") if p.is_file()}
    client = MockLLMClient([])
    result = run_monthly_dream(cfg, days=21, now=_NOW, dry_run=True, llm_client=client)
    assert result["status"] == "dry_run" and result["model_calls"] == 0 and not client.calls
    assert result["preview"]["core_compaction_candidates"] == 1 and result["report_path"] is None
    assert (result["window_start"], result["window_end"]) == ("2031-04-29", "2031-05-19")
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in repo.rglob("*") if p.is_file()}
    received = []

    def run(config, **kwargs):
        received.append(kwargs)
        return run_monthly_dream(config, now=_NOW, **kwargs)

    monkeypatch.setattr(monthly, "run_monthly_dream", run)
    with DreamLock(repo):
        assert cli.main(["--repo", str(repo), "monthly-dream", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "locked"
    assert received == [{"days": 30, "dry_run": False, "wait_lock_seconds": 0}]


@pytest.mark.skipif(shutil.which("powershell.exe") is None, reason="Windows PowerShell required")
def test_register_tasks_dry_run_and_launcher_support_four_cadences():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(scripts / "register_dream_task.ps1")]

    def preview(action, *options):
        return subprocess.run([*command, "-Action", action, "-DryRun", *options], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", check=True, timeout=25).stdout

    default = preview("Register")
    assert "Daily (local time) 09:00, 12:00, 15:00, 18:00, 21:00, 00:00" in default
    assert "Daily (local time) 01:00" in default
    assert "Weekly (local time) Saturday 13:00" in default
    assert "Monthly (local time) day 20 15:00, native calendar trigger" in default
    assert default.count("StartWhenAvailable=True") == 4 and default.count("RestartCount=3 / 5m") == 3
    custom = preview("Register", "-TaskPrefix", "Sandbox", "-WeeklyDay", "Tuesday", "-WeeklyTime", "07:45",
                     "-MonthlyDay", "31", "-MonthlyTime", "18:10")
    assert "Weekly (local time) Tuesday 07:45" in custom and "Monthly (local time) day 31 18:10" in custom
    for action in ("Status", "Unregister"):
        plan = preview(action, "-TaskPrefix", "Sandbox")
        assert all(f"Task: \\Sandbox-{name}" in plan for name in ("DaytimeHarvest", "NightlyDream", "WeeklyDream", "MonthlyDream"))
    wrapper = (scripts / "run_dream_hidden.vbs").read_text(encoding="ascii")
    assert all(command in wrapper for command in ("weekly-dream --days 7 --wait-lock 120", "monthly-dream --days 30 --wait-lock 120"))
