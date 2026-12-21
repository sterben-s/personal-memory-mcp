"""用隔离数据仓验证核心精简、审批和快照。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from personal_memory import cli
from personal_memory.config import AppConfig
from personal_memory.dream import DreamLock, MockLLMClient
from personal_memory.dream.compact import run_core_compaction
from personal_memory.dream.weekly import run_weekly_dream
from personal_memory.mcp_server.tools import CORE_SUMMARY_MAX_CHARS, memory_bootstrap, memory_proposals
from personal_memory.models import CHINA_TZ
from personal_memory.storage.git_ops import git_worktree_status, run_git
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file, serialize_document
from personal_memory.storage.repo import (
    StaleCoreProposalError, append_core_proposal, init_memory_repo, list_core_proposals, resolve_core_proposal,
)
from test_ui_server import LiveServer, UI_HEADER

_BODY = "## 交付偏好\n\n" + "- 实验项目的示例数据使用虚构内容，尽量让验证能够在离线环境复现。\n" * 32
_SHORT = "## 交付偏好\n\n- 使用虚构数据，保留离线复现条件。"
_RESPONSE = {"title": "归并交付偏好", "reason": "合并同义条目。", "compacted_markdown": _SHORT, "removed_notes": []}
_FILENAME = "preferences.md"
_REL = f"core/{_FILENAME}"
_NOW = datetime(2031, 4, 12, 12, tzinfo=CHINA_TZ)


@pytest.fixture
def cfg(tmp_path: Path) -> AppConfig:
    config = AppConfig(memory_repo=tmp_path / "memory", workspace_root=tmp_path)
    config.dream.enabled = True
    init_memory_repo(config, init_git=False)
    return config


def _set_body(cfg: AppConfig, body: str = _BODY, rel: str = _REL) -> bytes:
    path = cfg.memory_repo / rel
    doc, _ = parse_markdown_file(path, rel, "core")
    doc.body = body
    doc.extra_meta["fixture_note"] = "离线验证"
    doc.updated_at = _NOW.isoformat()
    return atomic_write_text(path, serialize_document(doc))


def _client() -> MockLLMClient:
    return MockLLMClient([(_RESPONSE, 66)])


@pytest.mark.parametrize("edited", ["", "### 手工精简\n\n- 每场使用独立样本。"])
def test_rewrite_preserves_frontmatter_and_exact_written_bytes(cfg, edited):
    _set_body(cfg)
    repo = cfg.memory_repo
    before, _ = parse_markdown_file(repo / _REL, _REL, "core")
    proposal = append_core_proposal(repo, "精简", _SHORT, mode="rewrite")
    assert "整篇精简替换" in proposal.read_text(encoding="utf-8")
    pending, = list_core_proposals(repo)
    assert pending["mode"] == "rewrite"
    written, paths = {}, []
    result = resolve_core_proposal(repo, pending["proposal_id"], "approve", edited,
                                   written_paths=paths, written_blobs=written)
    assert result["status"] == "approved"
    assert paths == [_REL, proposal.relative_to(repo).as_posix()]
    assert written == {rel: (repo / rel).read_bytes() for rel in paths}
    after, _ = parse_markdown_file(repo / _REL, _REL, "core")
    assert after.body == (edited or _SHORT)
    assert after.updated_at != before.updated_at
    assert {**after.to_frontmatter(), "updated_at": before.updated_at} == before.to_frontmatter()
    assert list_core_proposals(repo) == []


def test_append_without_mode_and_invalid_new_mode(cfg):
    repo = cfg.memory_repo
    baseline, _ = parse_markdown_file(repo / _REL, _REL, "core")
    with pytest.raises(ValueError, match="append 或 rewrite"):
        append_core_proposal(repo, "无效", "示例", mode="replace")
    path = append_core_proposal(repo, "兼容", "保留本地样本。")
    atomic_write_text(path, path.read_text(encoding="utf-8").replace("- **合并模式**：追加\n", ""))
    entry, = memory_proposals(cfg, "list")["proposals"]
    assert entry["mode"] == "append"
    assert memory_proposals(cfg, "approve", entry["proposal_id"])["status"] == "approved"
    doc, _ = parse_markdown_file(repo / _REL, _REL, "core")
    assert doc.body == f"{baseline.body}\n\n- 保留本地样本。"


def test_compaction_preview_filter_force_and_deduplication(cfg, capsys):
    original = _set_body(cfg)
    repo = cfg.memory_repo
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in repo.rglob("*") if path.is_file()}
    client = _client()
    dry = run_core_compaction(cfg, dry_run=True, llm_client=client)
    assert dry["status"] == "dry_run" and dry["model_calls"] == 0
    assert [item["target_file"] for item in dry["checks"] if item["status"] == "candidate"] == [_FILENAME]
    assert before == {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in repo.rglob("*") if path.is_file()}
    assert cli.main(["--repo", str(repo), "compact-core", "--dry-run", "--file", "rules.md", "--file", "profile.md", "--json"]) == 0
    assert '"target_file": "rules.md"' in capsys.readouterr().out
    assert run_core_compaction(cfg, threshold_chars=20_000, llm_client=client)["model_calls"] == 0
    result = run_core_compaction(cfg, threshold_chars=20_000, target_files=[_FILENAME], llm_client=client)
    assert result["status"] == "success" and result["tokens_used"] == 66
    generated, = result["proposals"]
    assert (generated["current_chars"], generated["suggested_chars"]) == (len(_BODY.strip()), len(_SHORT))
    assert (repo / _REL).read_bytes() == original
    assert result["model_calls"] == 1
    duplicate = run_core_compaction(cfg, llm_client=client)
    assert duplicate["model_calls"] == 0
    assert duplicate["proposals"] == []
    assert "已有待审" in next(row for row in duplicate["checks"] if row["target_file"] == _FILENAME)["reason"]
    assert len(list_core_proposals(repo)) == 1


@pytest.mark.parametrize("dry_run", [True, False])
def test_compaction_skips_pending_append_and_keeps_other_targets(cfg, dry_run):
    repo = cfg.memory_repo
    _set_body(cfg)
    _set_body(cfg, rel="core/rules.md")
    append_core_proposal(repo, "待审补充", "每次演示保留原样本。", target_file=_FILENAME)
    client = _client()

    result = run_core_compaction(cfg, dry_run=dry_run, llm_client=client)

    assert result["status"] == ("dry_run" if dry_run else "success")
    checks = {row["target_file"]: row for row in result["checks"]}
    assert checks[_FILENAME]["status"] == "skipped"
    assert checks[_FILENAME]["reason"] == "已有待审追加提案，请先审批后再精简。"
    assert checks[_FILENAME]["body_chars"] == len(_BODY.strip())
    assert checks["rules.md"]["status"] == ("candidate" if dry_run else "planned")
    assert result["model_calls"] == (0 if dry_run else 1)
    assert [row["target_file"] for row in result["proposals"]] == ([] if dry_run else ["rules.md"])


def test_compaction_pending_append_does_not_hide_broken_frontmatter(cfg):
    repo = cfg.memory_repo
    atomic_write_text(repo / _REL, f"---\ntitle: [\n---\n\n{_BODY}")
    append_core_proposal(repo, "待审补充", "每次演示保留原样本。", target_file=_FILENAME)

    result = run_core_compaction(cfg, target_files=[_FILENAME], llm_client=MockLLMClient([]))

    check, = result["checks"]
    assert check["status"] == "failed" and "Frontmatter" in check["reason"]
    assert result["status"] == "failed" and result["model_calls"] == 0
    assert result["proposals"] == []


@pytest.mark.parametrize("raw", [
    {**_RESPONSE, "compacted_markdown": "\n  "},
    {**_RESPONSE, "compacted_markdown": _BODY},
    {**_RESPONSE, "compacted_markdown": "句" * (CORE_SUMMARY_MAX_CHARS + 1)},
    '{"title":"第一次", "title":"重复键"}',
])
def test_invalid_model_result_is_not_written(cfg, raw):
    original = _set_body(cfg)
    result = run_core_compaction(cfg, llm_client=MockLLMClient([(raw, 20)]))
    assert result["status"] == "failed" and result["model_calls"] == 1
    assert result["proposals"] == [] and list_core_proposals(cfg.memory_repo) == []
    assert (cfg.memory_repo / _REL).read_bytes() == original


def test_generated_rewrite_cannot_overwrite_a_newer_body(cfg):
    _set_body(cfg)
    assert run_core_compaction(cfg, llm_client=_client())["status"] == "success"
    pending, = list_core_proposals(cfg.memory_repo)
    updated = _set_body(cfg, _BODY + "最新改动。")
    with pytest.raises(StaleCoreProposalError, match="已变化"):
        memory_proposals(cfg, "approve", pending["proposal_id"])
    assert (cfg.memory_repo / _REL).read_bytes() == updated
    assert list_core_proposals(cfg.memory_repo)[0]["status"] == "pending"


def test_rewrite_restores_core_if_status_write_fails(cfg, monkeypatch):
    from personal_memory.storage import repo as storage

    original = _set_body(cfg)
    path = append_core_proposal(cfg.memory_repo, "精简", _SHORT, mode="rewrite")
    pending, = list_core_proposals(cfg.memory_repo)

    def fail_status(target, text):
        if target == path:
            raise PermissionError("模拟写入共享文件失败")
        return atomic_write_text(target, text)

    monkeypatch.setattr(storage, "atomic_write_text", fail_status)
    with pytest.raises(PermissionError):
        resolve_core_proposal(cfg.memory_repo, pending["proposal_id"], "approve")
    assert (cfg.memory_repo / _REL).read_bytes() == original
    assert list_core_proposals(cfg.memory_repo)[0]["status"] == "pending"


@pytest.mark.slow
def test_compaction_lock_dirty_path_and_data_only_snapshot(cfg):
    original = _set_body(cfg)
    repo = cfg.memory_repo
    init_memory_repo(cfg, init_git=True)
    with DreamLock(repo):
        assert run_core_compaction(cfg, llm_client=_client())["status"] == "locked"
    assert list_core_proposals(repo) == []
    day_path = append_core_proposal(repo, "尚未提交", "一条虚构偏好。", target_file="rules.md")
    rel = day_path.relative_to(repo).as_posix()
    blocked = run_core_compaction(cfg, llm_client=_client())
    assert blocked["status"] == "failed" and blocked["model_calls"] == 0
    run_git(repo, "add", "--", rel)
    run_git(repo, "commit", "-m", "虚构提案基线")
    atomic_write_text(repo / "unrelated.md", "另一个流程的新增文件。")
    run_git(repo, "add", "--", "unrelated.md")
    result = run_core_compaction(cfg, llm_client=_client())
    assert result["status"] == "success" and result["git_commit_sha"]
    assert run_git(repo, "show", "--format=", "--name-only", "HEAD").stdout.strip() == rel
    assert "unrelated.md" in git_worktree_status(repo)
    assert (repo / _REL).read_bytes() == original


@pytest.mark.parametrize("remaining", [True, False])
def test_weekly_reuses_its_model_and_remaining_budget(cfg, remaining):
    original = _set_body(cfg)
    overview = {"weekly_narrative": "本周完成离线环境的验证并保留现场条件。" * 24,
                "project_merges": [], "project_updates": [], "core_proposals": []}
    spent = 100 if remaining else cfg.dream.max_tokens_per_run - 50
    client = MockLLMClient([(overview, spent), (_RESPONSE, 66)])
    report = run_weekly_dream(cfg, llm_client=client, now=_NOW)
    assert report["model_calls"] == (2 if remaining else 1)
    assert report["tokens_used"] == spent + (66 if remaining else 0)
    log = cfg.memory_repo / report["report_path"]
    if remaining:
        assert report["status"] == "success"
        assert report["core_compactions"][0]["mode"] == "rewrite"
        assert list_core_proposals(cfg.memory_repo)[0]["mode"] == "rewrite"
        assert f"{len(_BODY.strip())} → {len(_SHORT)} 字" in log.read_text(encoding="utf-8")
    else:
        assert report["status"] == "partial" and report["core_compactions"] == []
        assert "剩余模型预算不足" in log.read_text(encoding="utf-8")
    assert (cfg.memory_repo / _REL).read_bytes() == original


@pytest.mark.slow
def test_http_core_waterline_and_rewrite_approval(cfg):
    _set_body(cfg)
    init_memory_repo(cfg, init_git=True)
    generated = run_core_compaction(cfg, llm_client=_client())
    assert generated["git_commit_sha"]
    with LiveServer(cfg) as server:
        core = server.get(f"/api/core/{_FILENAME}")
        assert (core["body_chars"], core["bootstrap_limit"], core["over_budget"]) == (len(_BODY.strip()), 800, True)
        proposal, = server.get("/api/proposals")["proposals"]
        assert (proposal["mode"], proposal["current_chars"], proposal["suggested_chars"]) == ("rewrite", len(_BODY.strip()), len(_SHORT))
        url = f"/api/proposals/{proposal['proposal_id']}/approve"
        status, _, _ = server.request("POST", url, {"content": "   "}, headers=UI_HEADER)
        assert status == 400
        result = server.post(url, {"content": "- 验收记录保留 🧪 样本。"})
        assert result["mode"] == "rewrite" and result["status"] == "approved"
        core = server.get(f"/api/core/{_FILENAME}")
        assert core["body"] == "- 验收记录保留 🧪 样本。"
        assert core["body_chars"] == len(core["body"]) and not core["over_budget"]
        assert server.get("/api/proposals")["proposals"] == []
    assert set(run_git(cfg.memory_repo, "show", "--format=", "--name-only", "HEAD").stdout.split()) == {_REL, result["proposal_path"]}
    assert memory_bootstrap(cfg)["pending_proposals_count"] == 0
