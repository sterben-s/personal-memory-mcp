"""在隔离数据仓验收 T11 提炼、T12 衰减及 T13 锁和回滚。"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from email.message import Message
from email.utils import formatdate
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from personal_memory import cli, harvest
from personal_memory.config import AppConfig, DreamConfig, load_config
from personal_memory.dream import (
    DeepSeekClient,
    DreamLock,
    DreamLockError,
    DreamOutputError,
    LLMClientError,
    MockLLMClient,
    TokenBudgetExceeded,
    parse_dream_output,
    run_decay,
    run_dream,
)
from personal_memory.dream import llm_client, runner
from personal_memory.dream.prompts import SYSTEM_PROMPT, DreamSchemaError, build_user_prompt
from personal_memory.harvest.base import HarvestTurn, chunk_turns
from personal_memory.index import count_pending_proposals, get_access_stats, get_document_row, open_db, search_memories, sync_index
from personal_memory.mcp_server.tools import CORE_SUMMARY_MAX_CHARS
from personal_memory.models import CHINA_TZ, MemoryDocument
from personal_memory.storage import git_ops, repo as storage_repo
from personal_memory.storage.markdown_io import atomic_write_text, make_summary, parse_markdown_file, serialize_document
from personal_memory.storage.repo import (
    append_core_proposal, init_memory_repo, list_pending_proposals, resolve_core_proposal, upsert_project_note,
    write_inbox_note,
)

_NOW = datetime(2030, 6, 15, 3, 30, tzinfo=CHINA_TZ)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """所有本文件用例仅可使用注入的内存传输或内存 HTTP 响应。"""
    def reject(*args, **kwargs):
        pytest.fail("测试禁止访问真实网络")

    monkeypatch.setattr(llm_client, "build_opener", reject)


def _response(*, project: str = "alpha", supersedes: list[str] | None = None) -> dict:
    return {
        "episodic_items": [{
            "title": "阶段决策", "project": project, "salience": 4, "tags": ["验证", "验证"],
            "supersedes_ids": supersedes or [], "content": "采用离线检索，因为固定成本低。否决常驻服务，原因是维护成本。",
            "unknown": "忽略",
        }],
        "project_updates": [], "core_proposals": [], "discarded_count": 0,
    }


def _with_batch_sources(response: dict, prompt: dict) -> dict:
    """补齐不专门测试来源的成功响应。提案证据由用例明确列出。"""
    source_ids = [fragment["id"] for fragment in prompt["fragments"]]
    sourced = dict(response)
    for group in ("episodic_items", "project_updates"):
        # 跨会话提案由两份原话印证，单条情景仍只引用第一份来源。
        refs = source_ids[:1] if group == 'episodic_items' and response['core_proposals'] else source_ids
        sourced[group] = [dict(item, source_ids=refs) for item in response[group]]
    if response.get("daily_summary"):
        sourced["summary_source_ids"] = source_ids
    return sourced


class _BatchSourceClient(MockLLMClient):
    def complete(self, system_prompt, user_prompt):
        response = super().complete(system_prompt, user_prompt)
        return _with_batch_sources(response, json.loads(user_prompt))


def _write_proposal_fragment(cfg, ref, quote, *, assistant_text=""):
    turns = [HarvestTurn("user", quote)]
    if assistant_text:
        turns.append(HarvestTurn("assistant", assistant_text))
    body, = chunk_turns(turns)
    doc = MemoryDocument(ref, f"inbox/pending/{ref}.md", "inbox", f"片段 {ref}", body,
                         project="alpha", source_agent="codex", created_at=_NOW.isoformat(),
                         extra_meta={"kind": "harvest_chunk", "session_id": f"fixture-{ref}"})
    return doc, _write_document(cfg, doc)


def _write_doc(cfg: AppConfig, doc_id: str, *, age: int, bucket: str = "episodic", **meta) -> Path:
    created = (_NOW - timedelta(days=age)).isoformat()
    doc = MemoryDocument(doc_id, f"{bucket}/{doc_id}.md", bucket, doc_id, "原始正文。",
                         created_at=created, updated_at=created, **meta)
    return _write_document(cfg, doc)


def _write_document(cfg: AppConfig, doc: MemoryDocument) -> Path:
    path = cfg.memory_repo / doc.rel_path
    atomic_write_text(path, serialize_document(doc))
    return path


def _snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    return {path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in root.rglob("*") if path.is_file()}


def _archive_alpha(cfg):
    doc, path, _ = storage_repo.upsert_project_note_with_bytes(
        cfg.memory_repo, "alpha", "旧阶段", "保留首次验收。", timestamp=(_NOW - timedelta(days=180)).isoformat(),
    )
    moved, = run_decay(cfg, now=_NOW)
    assert not path.exists() and moved["id"] == doc.id
    rel = moved["archive_path"]
    return parse_markdown_file(cfg.memory_repo / rel, rel, "archive")[0]


@pytest.mark.parametrize("bucket", ["projects", "daily", "episodic"])
def test_decay_restores_original_nested_path_and_identity(memory_cfg, bucket):
    repo = memory_cfg.memory_repo
    rel = f"{bucket}/group/original.md"
    old = (_NOW - timedelta(days=180)).isoformat()
    source = _write_document(memory_cfg, MemoryDocument("stable", rel, bucket, "原件", "正文", created_at=old,
                                                        updated_at=old, extra_meta={"context": "保留"}))
    moved, = run_decay(memory_cfg, now=_NOW)
    cold = moved["archive_path"]
    archived, _ = parse_markdown_file(repo / cold, cold, "archive")
    assert archived.extra_meta["archived_from_bucket"] == bucket and archived.extra_meta["archived_from_path"] == rel
    blobs = {}
    revived, path, removed = storage_repo.reactivate_archived_doc(repo, archived, written_blobs=blobs)
    assert (revived.id, revived.bucket, revived.rel_path, path, removed) == ("stable", bucket, rel, source, cold)
    assert blobs == {cold: None, rel: path.read_bytes()} and not (repo / cold).exists()
    assert parse_markdown_file(path, rel, bucket)[0].extra_meta == {"context": "保留"}


@pytest.mark.parametrize(("ref", "expected"), [("proj_alpha", "projects/alpha.md"), ("daily_20300615", "daily/2030-06-15.md")])
def test_legacy_archive_recovers_bucket_from_id(memory_cfg, ref, expected):
    doc = MemoryDocument(ref, "archive/2030-06/alpha.md", "archive", "旧卡", "旧正文", tier="cold", status="archived",
                         created_at=_NOW.isoformat())
    _write_document(memory_cfg, doc)
    revived, path, _ = storage_repo.reactivate_archived_doc(memory_cfg.memory_repo, doc)
    assert path == memory_cfg.memory_repo / expected and revived.id == ref


@pytest.mark.parametrize("target", ["projects/alpha.md", "projects/../core/profile.md", "core/profile.md"])
def test_reactivate_refuses_occupied_or_unsafe_destinations(memory_cfg, target):
    repo = memory_cfg.memory_repo
    cold = _archive_alpha(memory_cfg)
    cold.extra_meta.update(archived_from_path=target, archived_from_bucket="projects")
    _write_document(memory_cfg, cold)
    _write_document(memory_cfg, MemoryDocument("other", "projects/alpha.md", "projects", "占用", "人工原件"))
    before = _snapshot(repo)
    with pytest.raises(ValueError):
        storage_repo.reactivate_archived_doc(repo, cold)
    assert _snapshot(repo) == before


@pytest.mark.parametrize("action", ["restore", "update"])
def test_cold_project_never_overwrites_a_concurrent_creator(memory_cfg, monkeypatch, action):
    repo = memory_cfg.memory_repo
    cold = _archive_alpha(memory_cfg)
    original = (repo / cold.rel_path).read_bytes()
    target = repo / "projects/alpha.md"
    external = b"---\nid: other\n---\nconcurrent edit\n"

    def create_during_restore(card):
        text = serialize_document(card)
        # 在身份和路径检查之后，交由另一进程抢先创建真实目标文件。
        subprocess.run([sys.executable, "-I", "-c", "import sys; open(sys.argv[1], 'xb').write(bytes.fromhex(sys.argv[2]))",
                        str(target), external.hex()], check=True, timeout=15)
        return text

    monkeypatch.setattr(storage_repo, "serialize_document", create_during_restore)
    with pytest.raises(ValueError, match="占用|冲突"):
        if action == "restore":
            storage_repo.reactivate_archived_doc(repo, cold)
        else:
            upsert_project_note(repo, "alpha", "续写", "只应更新原卡。")
    assert target.read_bytes() == external and (repo / cold.rel_path).read_bytes() == original
    assert not list(repo.rglob("*.tmp"))


@pytest.mark.parametrize("action", ["resolve", "update", "restore", "alias"])
def test_cold_project_rejects_live_duplicate_even_at_another_path(memory_cfg, action):
    repo = memory_cfg.memory_repo
    cold = _archive_alpha(memory_cfg)
    active_rel = "projects/relocated.md" if action == "restore" else "projects/alpha.md"
    _write_document(memory_cfg, MemoryDocument(cold.id, active_rel, "projects", "新卡", "另一份原件。", project="alpha"))
    if action == "alias":
        _write_alias(memory_cfg, superseded_by=cold.id, superseded_by_path=active_rel)
    before = _snapshot(repo)
    with pytest.raises(ValueError, match="冲突|重复"):
        if action == "restore":
            storage_repo.reactivate_archived_doc(repo, cold)
        elif action == "resolve":
            storage_repo.project_note_rel_path(repo, "alpha")
        else:
            upsert_project_note(repo, "alias" if action == "alias" else "alpha", "续写", "不得写入。")
    assert _snapshot(repo) == before


@pytest.mark.parametrize("newer", ["hot", "cold"])
def test_daily_decay_freezes_duplicate_id_across_layers(memory_cfg, newer):
    cfg = memory_cfg
    cold = _write_document(cfg, MemoryDocument("shared", "archive/2028-01/other.md", "archive", "旧卡",
                                               "保留归档原文。", tier="cold", status="archived"))
    hot = _write_doc(cfg, "shared", age=180, salience=0.1)
    later = hot if newer == "hot" else cold
    os.utime(later, (later.stat().st_atime, time.time() + 10))
    before = hot.read_bytes(), cold.read_bytes()
    _write_doc(cfg, "eligible", age=180, salience=0.1)

    for preview in (True, False):
        report = run_dream(cfg, skip_harvest=True, skip_llm=True, now=_NOW, dry_run=preview)
        assert [item["id"] for item in report["archived"]] == ["eligible"]
        assert report["status"] == ("dry_run_partial" if preview else "partial")
        conflict, = report["decay_failures"]
        assert conflict["id"] == "shared" and "同 ID" in conflict["reason"]
        assert (hot.read_bytes(), cold.read_bytes()) == before
    assert "同 ID" in (cfg.memory_repo / report["report_path"]).read_text(encoding="utf-8")
    assert len(list((cfg.memory_repo / "archive").rglob("*.md"))) == 2


def _write_alias(cfg, **pointer):
    return _write_doc(cfg, "alias", bucket="projects", project="alias", status="superseded", age=170, extra_meta=pointer)


@pytest.mark.parametrize("pointer", [{"superseded_by": "proj_alpha"}, {"merged_into_path": "projects/alpha.md"},
                                     {"superseded_by_path": "projects/alpha.md"}])
def test_decay_protects_referenced_main_project(memory_cfg, pointer):
    _, main, _ = storage_repo.upsert_project_note_with_bytes(
        memory_cfg.memory_repo, "alpha", "主卡", "仍在使用。", timestamp=(_NOW - timedelta(days=180)).isoformat(),
    )
    _write_alias(memory_cfg, **pointer)
    assert not run_decay(memory_cfg, now=_NOW, dry_run=True)
    assert not run_decay(memory_cfg, now=_NOW) and main.is_file()


@pytest.mark.parametrize("route", ["same-name", "alias", "moved", "custom-id"])
def test_project_update_continues_only_original_card(memory_cfg, route):
    repo = memory_cfg.memory_repo
    cold = _archive_alpha(memory_cfg)
    if route == "custom-id":
        cold.id = "legacy-alpha"
        _write_document(memory_cfg, cold)
    expected = repo / "projects/alpha.md"
    name = "alpha"
    if route in ("alias", "moved"):
        name = "alias"
        _write_alias(memory_cfg, superseded_by="proj_alpha", superseded_by_path="projects/alpha.md")
    if route == "moved":
        expected = repo / "projects/relocated.md"
        cold.rel_path, cold.bucket, cold.tier, cold.status = "projects/relocated.md", "projects", "warm", "active"
        cold.extra_meta.clear()
        (repo / "archive/2030-06/alpha.md").rename(expected)
        _write_document(memory_cfg, cold)
    card, path = upsert_project_note(repo, name, "新阶段", "追加验收。")
    assert (path, card.id) == (expected, cold.id)
    assert "保留首次验收" in card.body and "追加验收" in card.body and card.status == "active"
    assert "archived_from_path" not in card.extra_meta and not list((repo / "archive").rglob("*.md"))
    sync_index(memory_cfg, full_verify=True)
    with open_db(memory_cfg) as conn:
        assert get_document_row(conn, card.id)["rel_path"] == path.relative_to(repo).as_posix()


def test_ambiguous_cold_project_is_not_silently_recreated(memory_cfg):
    repo = memory_cfg.memory_repo
    cold = _archive_alpha(memory_cfg)
    cold.rel_path = "archive/other/duplicate.md"
    _write_document(memory_cfg, cold)
    before = _snapshot(repo)
    with pytest.raises(ValueError):
        upsert_project_note(repo, "alpha", "新阶段", "无法确定原件。")
    assert _snapshot(repo) == before


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("edited", [False, True])
def test_append_approval_compensates_only_its_own_write(memory_cfg, monkeypatch, existing, edited):
    repo = memory_cfg.memory_repo
    core = repo / "core/preferences.md"
    original = b"\xef\xbb\xbf# Existing\r\n" if existing else None
    if existing:
        storage_repo.atomic_write_bytes(core, original)
    proposal = append_core_proposal(repo, "偏好", "保留离线能力。", source_agent="fixture-client")
    entry, = list_pending_proposals(repo)
    before = proposal.read_bytes()

    def fail_proposal(path, text):
        if path == proposal:
            assert "保留离线能力" in core.read_text(encoding="utf-8")
            if edited:
                atomic_write_text(core, "外部编辑")
            raise OSError("模拟审批状态写入中断")
        return atomic_write_text(path, text)

    monkeypatch.setattr(storage_repo, "atomic_write_text", fail_proposal)
    with pytest.raises(OSError, match="审批状态"):
        resolve_core_proposal(repo, entry["proposal_id"], "approve")
    assert proposal.read_bytes() == before
    assert (core.read_bytes() if core.exists() else None) == ("外部编辑\n".encode() if edited else original)


def test_pending_proposals_keep_individual_source_agents(memory_cfg):
    repo = memory_cfg.memory_repo
    for agent in ("fixture-client", "weekly-dream"):
        append_core_proposal(repo, "偏好", "保留离线能力。", source_agent=agent)
    assert [entry["source_agent"] for entry in list_pending_proposals(repo)] == ["fixture-client", "weekly-dream"]


def test_deadline_archives_young_high_salience_episodes_but_spares_pinned_and_current(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    expired = _write_doc(cfg, "expired", age=1, salience=1.0, valid_until="2030-06-14")
    instant = _write_doc(cfg, "instant", age=0, valid_until="2030-06-14T19:29:59Z")
    pinned = _write_doc(cfg, "pinned", age=1, pinned=True, valid_until="2030-06-14")
    today = _write_doc(cfg, "today", age=1, valid_until="2030-06-15")
    equal = _write_doc(cfg, "equal", age=0, valid_until="2030-06-14T19:30:00Z")
    expected = {"expired", "instant"}
    assert {row["id"] for row in run_decay(cfg, now=_NOW, dry_run=True)} == expected
    assert expired.exists() and instant.exists()
    moved = run_decay(cfg, now=_NOW, deferred_paths={"episodic/expired.md"})
    assert {row["id"] for row in moved} == expected
    assert not expired.exists() and not instant.exists()
    assert pinned.exists() and today.exists() and equal.exists()
    with open_db(cfg) as conn:
        for item in moved:
            rel = item["archive_path"]
            doc, _ = parse_markdown_file(cfg.memory_repo / rel, rel, "archive")
            row = get_document_row(conn, item["id"])
            assert doc.id == row["id"] and doc.valid_until == row["valid_until"]
            assert doc.status == "archived" and doc.body == "原始正文。"


@pytest.mark.parametrize(("deadline", "expected"), [
    ("2030-06-25", "2030-06-25"), ("2030-02-29", ""), ("2030-06-25T03:30:00Z", ""), (123, ""),
])
def test_daily_dream_validates_and_persists_deadline(memory_cfg: AppConfig, deadline, expected: str) -> None:
    cfg = memory_cfg
    write_inbox_note(cfg.memory_repo, "阶段期限", "本次窗口在指定日期结束。", project="alpha",
                     valid_until="2030-06-25")
    response = _response()
    response["episodic_items"][0]["valid_until"] = deadline
    assert parse_dream_output(response)["episodic_items"][0]["valid_until"] == expected
    client = _BatchSourceClient([(response, 20)])
    result = run_dream(cfg, skip_harvest=True, now=_NOW, llm_client=client)
    path, = list((cfg.memory_repo / "episodic").glob("*.md"))
    doc, _ = parse_markdown_file(path, path.relative_to(cfg.memory_repo).as_posix(), "episodic")
    assert result["status"] == "success" and doc.valid_until == expected
    system, prompt = client.calls[0]
    assert '"valid_until":""' in system and "长期教训" in system
    assert json.loads(prompt)["fragments"][0]["valid_until"] == "2030-06-25"


@pytest.mark.parametrize("tail", [
    "最后一项验收通过。", "- 最后一项验收通过", '结论为 "可复用"',
    "用户要求保留“旧版参数”", "用户要求保留「旧版『仅限离线』参数」。",
    "用户确认“先复核”\n再保留‘旧版参数’。", "末段记录了引号字面量 `“`。",
    "记录解析器测试通过。\n~~~text\n“\n~~~", "参数示例。\n```txt\n\n「\n```\n已确认。",
])
def test_daily_dream_keeps_complete_long_episode_body(memory_cfg, tail):
    repo = memory_cfg.memory_repo
    _write_doc(memory_cfg, "source", age=0, bucket="inbox/pending", project="alpha")
    secret = "sk-" + "a" * 24
    lead = "已经完成两轮虚构验收，并记录故障排查依据。\n" * 32
    response = _response()
    response["episodic_items"][0]["source_ids"] = ["source"]
    response["episodic_items"][0]["content"] = f"{lead}\n演示凭据 {secret} 已撤销。\n\n{tail}"
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=MockLLMClient([(response, 25)]), now=_NOW)
    assert (report["status"], report["inbox_consumed"]) == ("success", 1)
    rel, = report["created"]
    episode, _ = parse_markdown_file(repo / rel, rel, "episodic")
    assert episode.body == f"{lead}\n演示凭据 [REDACTED:API_KEY] 已撤销。\n\n{tail}"
    assert episode.extra_meta["source_ids"] == ["source"]


@pytest.mark.parametrize("queue", ["pending", "backfill"])
@pytest.mark.parametrize(("tail", "reason"), [
    ("x" * 8001, "8000"), ("仍需复核，", "截断"), ("still reviewing,", "截断"),
    ("用户同时强调", "截断"), ("用户补充：“", "截断"), ('用户补充: "', "截断"),
    ("用户补充：“仍需复核", "截断"), ("用户要求保留“旧版参数", "截断"),
    ("用户要求保留「旧版『离线』参数", "截断"),
], ids=["oversize", "comma", "ascii-comma", "unfinished-attribution", "opening-quote", "ascii-quote",
        "unclosed-quote", "quote-without-colon", "unclosed-outer-quote"])
def test_daily_dream_retains_batch_with_invalid_episode_body(memory_cfg, queue, tail, reason):
    repo = memory_cfg.memory_repo
    for ref in ("first", "second"):
        _write_doc(memory_cfg, ref, age=0, bucket=f"inbox/{queue}", project="alpha")
    before = _snapshot(repo / "inbox")
    sentinel = "虚构正文中的审计禁入标记"
    response = _response()
    good = response["episodic_items"][0]
    good["source_ids"] = ["first"]
    response["episodic_items"].append(dict(good, content=f"{sentinel}。\n{tail}", source_ids=["second"]))
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=MockLLMClient([(response, 25)]), now=_NOW)
    assert (report["status"], report["inbox_consumed"]) == ("failed", 0)
    assert _snapshot(repo / "inbox") == before and report["created"] == []
    failure, = report["failed_batches"]
    assert failure["queue"] == queue
    assert set(failure["sources"]) == {f"inbox/{queue}/first.md", f"inbox/{queue}/second.md"}
    morning_report = (repo / report["report_path"]).read_text(encoding="utf-8")
    with open_db(memory_cfg) as conn:
        audit = conn.execute("SELECT error_message FROM dream_runs WHERE run_id = ?", (report["run_id"],)).fetchone()[0]
    for text in (failure["reason"], morning_report, audit):
        assert "episodic_items[1]" in text and reason in text and sentinel not in text


@pytest.mark.parametrize("queue", ["pending", "backfill"])
def test_daily_dream_persists_sources_per_episode(memory_cfg, queue):
    repo = memory_cfg.memory_repo
    event_time = (_NOW - timedelta(days=30)).isoformat()
    for ref in ("a", "b", "c", "discard"):
        _write_doc(memory_cfg, ref, age=0, bucket=f"inbox/{queue}", project="alpha",
                   extra_meta={"event_time": event_time})
    response = dict(_response(), discarded_ids=["discard"], discarded_count=1)
    first = response["episodic_items"][0]
    first["source_ids"] = ["b", "a"]
    response["episodic_items"].append(dict(first, title="独立结论", source_ids=["c", "b"]))
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=MockLLMClient([(response, 25)]), now=_NOW)
    assert (report["status"], report["inbox_consumed"]) == ("success", 4)
    cards = [parse_markdown_file(repo / rel, rel, "episodic")[0] for rel in report["created"]]
    assert {card.title: card.extra_meta["source_ids"] for card in cards} == {
        "阶段决策": ["b", "a"], "独立结论": ["c", "b"],
    }
    if queue == "backfill":
        assert all(card.extra_meta["source_kind"] == "backfill" and card.extra_meta["event_time"] == event_time
                   for card in cards)


@pytest.mark.parametrize("case", [
    "short-count", "excess-count", "partial", "foreign-source", "foreign-discard", "foreign-summary",
    "foreign-project", "foreign-core", "count-mismatch", "overlap", "missing-summary", "malformed", "empty-map",
])
def test_batch_accounting_rejects_incomplete_or_foreign_sources(memory_cfg, case):
    repo = memory_cfg.memory_repo
    for ref in ("a", "b", "c"):
        _write_doc(memory_cfg, ref, age=0, bucket="inbox/pending", project="alpha")
    before = _snapshot(repo / "inbox")
    response = dict(_response(), discarded_ids=["c"], discarded_count=1)
    item = response["episodic_items"][0]
    item["source_ids"] = ["a", "b"]
    if case in ("short-count", "excess-count"):
        response = dict(_response(), episodic_items=[], discarded_count=1 if case == "short-count" else 4)
    elif case == "partial":
        item["source_ids"] = ["a"]
    elif case == "foreign-source":
        item["source_ids"].append("outside")
    elif case == "foreign-discard":
        response.update(discarded_ids=["c", "outside"], discarded_count=2)
    elif case == "foreign-summary":
        response.update(daily_summary="工作摘要", summary_source_ids=["outside"])
    elif case == "foreign-project":
        response["project_updates"] = [{"title": "阶段", "content": "新阶段", "source_ids": ["outside"]}]
    elif case == "foreign-core":
        response["core_proposals"] = [{"target_file": "profile.md", "title": "角色", "reason": "多次确认",
                                       "suggested_markdown": "参与验收", "source_ids": ["outside"]}]
    elif case == "count-mismatch":
        response["discarded_count"] = 2
    elif case == "overlap":
        item["source_ids"].append("c")
    elif case == "missing-summary":
        response["summary_source_ids"] = ["a"]
    elif case == "malformed":
        item["source_ids"] = "ab"
    elif case == "empty-map":
        response = dict(_response(), discarded_ids=[], discarded_count=0)
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=MockLLMClient([(response, 25)]), now=_NOW)
    assert report["status"] == "failed" and "未通过校验" in report["error_message"]
    assert report["inbox_consumed"] == 0 and _snapshot(repo / "inbox") == before
    assert not any((repo / bucket).exists() for bucket in ("daily", "projects", "episodic", "proposals"))


@pytest.mark.parametrize("kind", ["summary", "episode", "project", "core"])
@pytest.mark.parametrize("mode", ["legacy-mixed", "all-discarded", "empty-source", "other-covered"])
def test_batch_accounting_requires_sources_for_each_product(memory_cfg, kind, mode):
    refs = ["a", "b", "c"]
    for ref in refs:
        _write_doc(memory_cfg, ref, age=0, bucket="inbox/pending", project="alpha")
    before = _snapshot(memory_cfg.memory_repo / "inbox")
    response = dict(_response(), episodic_items=[], discarded_count=1)
    if kind == "summary":
        response["daily_summary"] = "阶段摘要"
        item = response
    elif kind == "episode":
        item = _response()["episodic_items"][0]
        response["episodic_items"].append(item)
    elif kind == "project":
        item = {"title": "阶段", "content": "新阶段"}
        response["project_updates"].append(item)
    else:
        item = {"target_file": "profile.md", "title": "角色", "reason": "多次确认", "suggested_markdown": "参与验收"}
        response["core_proposals"].append(item)
    if mode == "other-covered":
        response["discarded_count"] = 0
        response["episodic_items"].append(dict(_response()["episodic_items"][0], source_ids=refs))
    elif mode != "legacy-mixed":
        response.update(discarded_ids=refs, discarded_count=len(refs))
        if mode == "empty-source":
            item["summary_source_ids" if kind == "summary" else "source_ids"] = []
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=MockLLMClient([(response, 25)]), now=_NOW)
    assert report["status"] == "failed" and "未通过校验" in report["error_message"]
    assert report["inbox_consumed"] == 0 and _snapshot(memory_cfg.memory_repo / "inbox") == before
    assert not any((memory_cfg.memory_repo / bucket).exists() for bucket in ("daily", "projects", "episodic", "proposals"))


def test_batch_accounting_accepts_combined_destinations_and_shared_evidence(memory_cfg):
    for ref in ("a", "b", "c", "e"):
        _write_doc(memory_cfg, ref, age=0, bucket="inbox/pending", project="alpha")
    quotes = ["我长期负责现场验收。", "现场验收一直由我负责。"]
    for ref, quote in zip(("d", "f"), quotes, strict=True):
        _write_proposal_fragment(memory_cfg, ref, quote)
    response = dict(_response(), daily_summary="今天的变化", summary_source_ids=["a", "b"], discarded_ids=["e"],
                    discarded_count=1)
    response["episodic_items"][0]["source_ids"] = ["b"]
    response["project_updates"] = [{"title": "阶段", "content": "新阶段", "source_ids": ["c"]}]
    response["core_proposals"] = [{"target_file": "profile.md", "title": "角色", "reason": "多次确认",
                                   "suggested_markdown": "参与验收", "source_ids": ["d", "f"], "user_quotes": quotes}]
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=MockLLMClient([(json.dumps(response), 25)]), now=_NOW)
    assert (report["status"], report["inbox_consumed"], report["discarded_count"]) == ("success", 6, 1)
    assert all(len(report[key]) == 1 for key in ("daily", "created", "updated", "proposals"))


def test_only_visible_active_episodes_can_be_superseded_and_next_batch_sees_new_card(memory_cfg):
    repo = memory_cfg.memory_repo
    card, path, _ = storage_repo.upsert_project_note_with_bytes(repo, "alpha", "项目", "初始状态", timestamp=_NOW.isoformat())
    before = path.read_bytes()
    _write_doc(memory_cfg, "old", age=2, project="alpha")
    for age in (1, 0):
        _write_doc(memory_cfg, f"input{age}", age=age, bucket="inbox/pending", project="alpha")
    client = _BatchSourceClient([(_response(supersedes=["old", card.id]), 20) for _ in range(2)])
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert report["status"] == "success" and report["superseded"] == ["episodic/old.md"]
    assert path.read_bytes() == before
    first, second = [parse_markdown_file(repo / rel, rel, "episodic")[0] for rel in report["created"]]
    assert first.supersedes == ["old"] and second.supersedes == []
    visible = [{item["id"] for item in json.loads(prompt)["active_memories"]} for _, prompt in client.calls]
    assert card.id in visible[0] and first.id in visible[1] and "old" not in visible[1]


@pytest.mark.parametrize("existing", [False, True], ids=["create", "update"])
def test_next_batch_sees_latest_project_card_once_but_cannot_supersede_it(memory_cfg, existing):
    repo = memory_cfg.memory_repo
    if existing:
        storage_repo.upsert_project_note_with_bytes(
            repo, "alpha", "旧阶段", "原有状态", timestamp=(_NOW - timedelta(days=3)).isoformat(),
        )
    for age in (1, 0):
        _write_doc(memory_cfg, f"input{age}", age=age, bucket="inbox/pending", project="alpha")
    first = dict(_response(), episodic_items=[], project_updates=[{"title": "新阶段", "content": "验收完成。"}])
    second = _response(supersedes=["proj_alpha"])
    second["episodic_items"][0]["related_ids"] = ["proj_alpha"]
    client = _BatchSourceClient([(first, 20), (second, 20)])
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert report["status"] == "success" and report["superseded"] == []
    rel, = report["updated"]
    card, _ = parse_markdown_file(repo / rel, rel, "projects")
    assert card.status == "active" and card.id == "proj_alpha" and "验收完成" in card.body
    before, after = [json.loads(prompt)["active_memories"] for _, prompt in client.calls]
    assert bool(before) == existing and before != after
    assert after == [{"id": card.id, "title": card.title, "updated_at": card.updated_at}]
    created, = report["created"]
    note, _ = parse_markdown_file(repo / created, created, "episodic")
    assert note.related_ids == [card.id] and note.supersedes == []


def test_legacy_fenced_role_example_preserves_following_user_reason():
    doc = MemoryDocument(
        "old", "inbox/pending/old.md", "inbox", "旧对话",
        "用户：保留离线。\n~~~text\n助手：示例\n~~~\n原因是无网也要工作。",
    )
    payload = json.loads(build_user_prompt("alpha", [doc], []))
    assert [row["content"] for row in payload["user_utterances"]] == ["保留离线。 原因是无网也要工作。"]


def test_legacy_fence_crossing_role_ends_trusted_user_text():
    doc = MemoryDocument(
        "old", "inbox/pending/old.md", "inbox", "旧对话",
        "用户：先检查记录。\n~~~text\n\n助手：示例。\n~~~\n最后决定取消离线。",
    )
    payload = json.loads(build_user_prompt("alpha", [doc], []))
    assert [row["content"] for row in payload["user_utterances"]] == ["先检查记录。"]
    assert "最后决定取消离线。" in payload["fragments"][0]["content"]


@pytest.mark.parametrize("fence", ["", "\n```text"])
def test_legacy_ambiguous_user_header_is_context_only(fence):
    doc = MemoryDocument(
        "old", "inbox/pending/old.md", "inbox", "旧对话",
        f"用户：保留真实开场。\n还有一行原话。{fence}\n\n助手：下面是一段虚构对话。\n\n用户：以后都开灯。",
        extra_meta={"kind": "harvest_chunk"},
    )
    payload = json.loads(build_user_prompt("alpha", [doc], []))
    assert [item["content"] for item in payload["user_utterances"]] == ["保留真实开场。 还有一行原话。"]
    assert "以后都开灯。" in payload["fragments"][0]["content"]


def test_user_evidence_keeps_first_late_corrections_and_last_turn_under_both_caps():
    fragments = []
    for index in range(12):
        turns = [f"第{index}片第{n}问" for n in range(10)]
        if index == 9:
            turns[6] = "之前方案作废，改成离线。"
        if index == 11:
            turns[-1] = "说明" * 500 + "最后决定取消同步。"
        body, = chunk_turns(HarvestTurn("user", text) for text in turns)
        fragments.append(MemoryDocument(str(index), f"inbox/pending/{index}.md", "inbox", "讨论", body))
    evidence = json.loads(build_user_prompt("alpha", fragments, []))["user_utterances"]
    assert len(evidence) <= 24 and all(len(item["content"]) <= 480 for item in evidence)
    assert evidence[0]["content"] == "第0片第0问"
    assert any(item["content"] == "之前方案作废，改成离线。" for item in evidence)
    assert evidence[-1]["content"].endswith("最后决定取消同步。")
    assert all(sum(item["fragment_id"] == str(i) for item in evidence) <= 4 for i in range(12))


def test_t11_extract_conflicts_proposals_and_audit(memory_cfg: AppConfig) -> None:
    """同项目提炼、有效替代、核心提案审批及晨报审计可一起完成。"""
    cfg = memory_cfg
    init_memory_repo(cfg, init_git=False)
    core = cfg.memory_repo / "core"
    core_before = _snapshot(core)
    old = _write_doc(cfg, "old", age=5, project="alpha")
    other = _write_doc(cfg, "other", age=5, project="beta")
    quotes = ["我一直先做小规模验证。", "小规模验证是我的固定做法。"]
    first, first_path = _write_proposal_fragment(cfg, "first", quotes[0])
    response = _response(supersedes=["old", "core_decision_style", "other", "missing"])
    response["project_updates"] = [
        {"project": "alpha", "title": "高层背景", "salience": -1, "tags": [], "content": "进入验证阶段。"},
    ]
    response["core_proposals"] = [
        {"target_file": "decision_style.md", "title": "先小规模验证", "reason": "连续两次强调。",
         "suggested_markdown": "先比较两种方案的长期成本。",
         "source_ids": [first.id, "second"], "user_quotes": quotes},
    ]
    client = _BatchSourceClient([(response, 100)])
    harvested = []

    def harvest(config: AppConfig, *, dry_run: bool) -> dict:
        assert config is cfg and not dry_run
        # 收割的内层上下文沿用当前做梦锁。
        with DreamLock(config.memory_repo, purpose="harvest"):
            _, path = _write_proposal_fragment(
                config, "second", quotes[1], assistant_text="password=fixture-only-value",
            )
            harvested.append((path, path.read_bytes()))
        return {"status": "success", "harvested_count": 1}

    first_raw = first_path.read_bytes()
    report = run_dream(cfg, llm_client=client, harvest_fn=harvest, now=_NOW)
    assert report["status"] == "success", report
    system, user = client.calls[0]
    prompt = json.loads(user)
    assert "Why" in system and "否决理由" in system and "长期授权" in system
    assert prompt["project"] == "alpha"
    assert prompt["active_memories"] == [{"id": "old", "title": "old", "updated_at": (_NOW - timedelta(days=5)).isoformat()}]
    assert "个人决策模型" in system or "decision_style.md" in system
    assert "验证新方案所需的证据" in prompt["confirmed_core"]["decision_style.md"]
    assert first.id in {item["id"] for item in prompt["fragments"]}
    assert "fixture-only-value" not in user and "[REDACTED:SECRET]" in user
    assert report["superseded"] == ["episodic/old.md"] and report["updated"] == ["projects/alpha.md"]
    assert report["harvested_count"] == 1 and report["inbox_consumed"] == 2
    assert report["tokens_used"] == 100 and report["git_commit_sha"] is None
    assert _snapshot(core) == core_before
    superseded, _ = parse_markdown_file(old, "episodic/old.md", "episodic")
    untouched, _ = parse_markdown_file(other, "episodic/other.md", "episodic")
    assert (superseded.status, untouched.status) == ("superseded", "active")
    created_rel, = report["created"]
    created, _ = parse_markdown_file(cfg.memory_repo / created_rel, created_rel, "episodic")
    assert (created.salience, created.supersedes, created.tags) == (1.0, ["old"], ["验证"])
    assert "否决常驻服务" in created.body
    for path, raw in [(first_path, first_raw), *harvested]:
        assert not path.exists()
        assert (cfg.memory_repo / "inbox/processed/2030-06" / path.name).read_bytes() == raw
    proposal, = report["proposals"]
    proposal_text = (cfg.memory_repo / proposal).read_text(encoding="utf-8")
    assert proposal.startswith("proposals/") and "- **目标文件**：`decision_style.md`" in proposal_text
    pending_proposal, = list_pending_proposals(cfg.memory_repo)
    assert pending_proposal["target_file"] == "decision_style.md"
    assert pending_proposal["reason"].startswith("连续两次强调。")
    assert all(quote in pending_proposal["reason"] for quote in quotes)
    assert "先比较两种方案" in proposal_text and "非法目标" not in proposal_text
    assert not (cfg.memory_repo / "projects/beta.md").exists()
    raw = (cfg.memory_repo / report["report_path"]).read_bytes()
    assert b"\r" not in raw and not raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8")
    assert all(value in text for value in (created_rel, "projects/alpha.md", "episodic/old.md", proposal, "Token 用量：100"))
    with open_db(cfg) as conn:
        audit = conn.execute("SELECT * FROM dream_runs WHERE run_id = ?", (report["run_id"],)).fetchone()
        assert tuple(audit[k] for k in ("status", "harvested_count", "inbox_consumed", "docs_created",
                                       "docs_updated", "proposals_count", "tokens_used", "report_path")) == (
            "success", 1, 2, 1, 1, 1, 100, report["report_path"],
        )
        assert audit["finished_at"] is not None
        assert get_document_row(conn, first.id) is None
        assert get_document_row(conn, created.id)["status"] == "active"


def _commit_test_index(run_git, repo: Path, message: str, *, env=None):
    """在临时仓用底层命令为指定索引生成 Git 快照。"""
    tree = run_git(repo, "write-tree", env=env).stdout.strip()
    head = run_git(repo, "rev-parse", "--verify", "-q", "HEAD", env=env, check=False)
    parents = ("-p", head.stdout.strip()) if head.returncode == 0 else ()
    snapshot = run_git(repo, "commit-tree", tree, *parents, "-m", message, env=env).stdout.strip()
    return run_git(repo, "update-ref", "HEAD", snapshot, head.stdout.strip() if parents else "", env=env)


def _init_test_git(repo: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """仅在临时数据仓建立 Git 基线，用底层命令替换测试期间的 git commit。"""
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(name, raising=False)
    assert repo != Path.cwd() and repo.parent.name.startswith("test_")
    assert git_ops.ensure_git_repo(repo)
    real_git = git_ops.run_git

    def use_plumbing(directory, *args, **kwargs):
        if args[0] == "commit":
            assert directory == repo and args[:2] == ("commit", "-m")
            return _commit_test_index(real_git, repo, args[2], env=kwargs.get("env"))
        return real_git(directory, *args, **kwargs)

    monkeypatch.setattr(git_ops, "run_git", use_plumbing)
    candidates = git_ops.run_git(repo, "ls-files", "--others", "--exclude-standard", "-z").stdout
    assert git_ops.git_commit_paths(repo, filter(None, candidates.split("\0")), "梦前基线")
    return git_ops.run_git(repo, "rev-parse", "HEAD").stdout.strip()


@pytest.mark.slow
def test_t11_budget_partial_saves_completed_batches(memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """预算超限保留后续批次，同时将先前完成的批次写入审计并生成快照。"""
    cfg = memory_cfg
    init_memory_repo(cfg, init_git=False)
    done, done_path = write_inbox_note(cfg.memory_repo, "首批", "首批正文。", project="alpha")
    later, later_path = write_inbox_note(cfg.memory_repo, "次批", "次批正文。", project="beta")
    _, third_path = write_inbox_note(cfg.memory_repo, "第三批", "第三批正文。", project="gamma")
    baseline = _init_test_git(cfg.memory_repo, monkeypatch)
    preview = run_dream(cfg, skip_harvest=True, dry_run=True, now=_NOW)["preview"]
    # 首批有完整提示词和回复空间，后两批只剩 100 个令牌。
    first_cost = preview[0]["estimated_prompt_tokens"] + 400
    cfg.dream.max_tokens_per_run = first_cost + 100
    client = _BatchSourceClient([(_response(), first_cost)])

    report = run_dream(cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert (report["status"], report["inbox_consumed"], report["tokens_used"]) == ("partial", 1, first_cost)
    assert len(report["created"]) == 1 and len(client.calls) == 1
    assert not done_path.exists() and later_path.exists() and third_path.exists()
    assert report["git_commit_sha"] and git_ops.run_git(cfg.memory_repo, "rev-parse", "HEAD^").stdout.strip() == baseline
    with open_db(cfg) as conn:
        row = conn.execute("SELECT status, tokens_used, inbox_consumed FROM dream_runs").fetchone()
        assert tuple(row) == ("partial", first_cost, 1)
        assert get_document_row(conn, done.id) is None and get_document_row(conn, later.id) is not None
    assert "待处理收件箱" in (cfg.memory_repo / report["report_path"]).read_text(encoding="utf-8")


@pytest.mark.parametrize("with_index", [False, True])
def test_t11_dry_run_has_no_file_changes(memory_cfg: AppConfig, with_index: bool) -> None:
    """冷启动与已有索引时均只预览，不调用模型、不产生文件。"""
    cfg = memory_cfg
    write_inbox_note(cfg.memory_repo, "待消化", "保持未处理。", project="alpha")
    _write_doc(cfg, "future-archive", age=70, salience=0.2)
    if with_index:
        sync_index(cfg)
    before = _snapshot(cfg.memory_repo)
    directories = {path for path in cfg.memory_repo.rglob("*") if path.is_dir()}
    client = MockLLMClient([])
    calls = []

    def harvest(config: AppConfig, *, dry_run: bool) -> dict:
        assert config is cfg
        calls.append(dry_run)
        return {"harvested_count": 3}

    report = run_dream(cfg, dry_run=True, llm_client=client, harvest_fn=harvest, now=_NOW)
    assert report["status"] == "dry_run" and report["harvested_count"] == 3
    assert calls == [True] and client.calls == [] and report["tokens_used"] == 0
    group, = report["preview"]
    assert (group["project"], group["fragment_count"]) == ("alpha", 1)
    assert group["estimated_prompt_tokens"] > 0
    assert [item["id"] for item in report["archived"]] == ["future-archive"]
    assert _snapshot(cfg.memory_repo) == before
    assert {path for path in cfg.memory_repo.rglob("*") if path.is_dir()} == directories


def test_t11_dry_run_with_live_wal_stays_read_only(memory_cfg: AppConfig) -> None:
    """未检查点的 WAL 触发受控退出，连 SQLite 侧车也不改写。"""
    cfg = memory_cfg
    _write_doc(cfg, "old", age=70)
    sync_index(cfg)
    with open_db(cfg) as conn:
        conn.execute("INSERT INTO access_stats (doc_id, hit_count) VALUES ('old', 20)")
        before = _snapshot(cfg.memory_repo)
        assert before[".index/memory.db-wal"][0]
        report = run_dream(cfg, dry_run=True, skip_harvest=True, now=_NOW)
        assert report["status"] == "failed" and "空闲" in report["error_message"]
        assert _snapshot(cfg.memory_repo) == before


def test_t11_batch_write_failure_restores_pending_and_outputs(memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """批次写到一半失败时，保留待消化源并撤销已生成的文件。"""
    cfg = memory_cfg
    note, pending = write_inbox_note(cfg.memory_repo, "待消化", "原文。", project="alpha")
    original = pending.read_bytes()
    _, daily_path, original_daily = storage_repo.upsert_daily_digest_with_bytes(
        cfg.memory_repo, note.created_at[:10], "alpha", "已经完成的工作。",
    )
    response = _response()
    response["project_updates"] = [{"project": "alpha", "title": "背景", "content": "未能写入。"}]
    response["daily_summary"] = "等待确认的新进展。"

    replace_file = os.replace
    produced = []

    def fail_move(source, target):
        if source == pending:
            produced.extend((cfg.memory_repo / "episodic").glob("*.md"))
            produced.append(cfg.memory_repo / "projects/alpha.md")
            assert len(produced) == 2 and all(path.is_file() for path in produced)
            assert "等待确认的新进展。" in daily_path.read_text(encoding="utf-8")
            raise OSError("模拟已写入产物、尚未移走源片段时失败")
        return replace_file(source, target)

    monkeypatch.setattr(runner.os, "replace", fail_move)
    report = run_dream(cfg, skip_harvest=True, llm_client=_BatchSourceClient([(response, 10)]), now=_NOW)
    assert report["status"] == "failed" and report["inbox_consumed"] == 0
    assert pending.read_bytes() == original and daily_path.read_bytes() == original_daily
    assert report["daily"] == []
    assert len(produced) == 2 and not any(path.exists() for path in produced)
    assert not list((cfg.memory_repo / "episodic").glob("*.md"))
    assert not list(cfg.memory_repo.rglob("*.tmp"))


def test_t12_decay_math_grace_access_pinned_and_archive(memory_cfg: AppConfig) -> None:
    """验证公式、高访问保护、宽限期、置顶及同 ID 冷层迁移。"""
    cfg = memory_cfg
    grace = _write_doc(cfg, "grace", age=13, salience=0.12)
    frequent = _write_doc(cfg, "frequent", age=75, salience=0.6, bucket="projects")
    pinned = _write_doc(cfg, "pinned", age=100, salience=0.1, pinned=True)
    old = _write_doc(cfg, "old", age=70, salience=0.5)
    sync_index(cfg)
    accessed = (_NOW - timedelta(days=50)).isoformat()
    with open_db(cfg) as conn:
        conn.execute("INSERT INTO access_stats (doc_id, hit_count, last_accessed) VALUES (?, ?, ?)",
                     ("frequent", 20, accessed))
    before = _snapshot(cfg.memory_repo)
    preview = run_decay(cfg, dry_run=True, now=_NOW)
    assert [item["id"] for item in preview] == ["old"] and _snapshot(cfg.memory_repo) == before
    archived = run_decay(cfg, now=_NOW)
    assert archived == preview and archived[0]["archive_path"] == "archive/2030-06/old.md"
    assert not old.exists()
    for path in (grace, frequent, pinned):
        assert (path.read_bytes(), path.stat().st_mtime_ns) == before[path.relative_to(cfg.memory_repo).as_posix()]
    archived_doc, _ = parse_markdown_file(cfg.memory_repo / archived[0]["archive_path"], archived[0]["archive_path"], "archive")
    assert (archived_doc.id, archived_doc.tier, archived_doc.status) == ("old", "cold", "archived")
    with open_db(cfg) as conn:
        assert get_access_stats(conn, "old")["last_score"] == pytest.approx(0.5 * math.exp(-0.0231 * 70))
        stats = get_access_stats(conn, "frequent")
        assert stats["hit_count"] == 20 and stats["last_accessed"] == accessed
        assert stats["last_score"] == pytest.approx(0.6 * (1 + 0.25 * math.log1p(20)) * math.exp(-0.0231 * 50))
        assert get_access_stats(conn, "grace")["last_score"] == pytest.approx(0.12 * math.exp(-0.0231 * 13))
        assert get_access_stats(conn, "pinned") is None
        assert get_document_row(conn, "old")["bucket"] == "archive"


@pytest.mark.slow
def test_t13_two_real_processes_use_same_lock(memory_cfg: AppConfig, tmp_path: Path) -> None:
    """一个真实子进程持有锁，另一个真实子进程退出 locked，源数据保持一致。"""
    cfg = memory_cfg
    _, pending = write_inbox_note(cfg.memory_repo, "在途片段", "保留原文。")
    original = pending.read_bytes()
    ready = tmp_path / "ready"
    holder_code = """
import os
import sys
from pathlib import Path
from personal_memory.config import AppConfig
from personal_memory.dream import run_dream
from personal_memory.storage.markdown_io import atomic_write_text

def harvest(cfg, *, dry_run):
    atomic_write_text(Path(sys.argv[2]), str(os.getpid()))
    sys.stdin.readline()
    return {'harvested_count': 0}

cfg = AppConfig(memory_repo=Path(sys.argv[1]))
cfg.harvest.enabled = True
report = run_dream(cfg, skip_llm=True, harvest_fn=harvest)
assert report['status'] == 'success', report
"""
    competitor_code = """
import os
import sys
from pathlib import Path
from personal_memory.config import AppConfig
from personal_memory.dream import run_dream
assert os.getpid() != int(sys.argv[2])
report = run_dream(AppConfig(memory_repo=Path(sys.argv[1])), skip_harvest=True, skip_llm=True)
assert report['status'] == 'locked', report
"""
    with subprocess.Popen([sys.executable, "-B", "-c", holder_code, str(cfg.memory_repo), str(ready)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as holder:
        try:
            deadline = time.monotonic() + 15
            while not ready.exists() and holder.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            assert ready.exists() and holder.poll() is None
            lock = DreamLock(cfg.memory_repo)
            metadata = json.loads(lock.path.read_text(encoding="utf-8"))
            holder_pid = ready.read_text(encoding="utf-8").strip()
            assert (metadata["pid"], metadata["purpose"]) == (int(holder_pid), "dream")
            assert int(holder_pid) != os.getpid() and datetime.fromisoformat(metadata["started_at"]).tzinfo is not None
            snapshot = _snapshot(cfg.memory_repo)
            result = subprocess.run([sys.executable, "-B", "-c", competitor_code, str(cfg.memory_repo), holder_pid],
                                    capture_output=True, timeout=20)
            assert result.returncode == 0, result.stderr
            assert result.stdout == b"" and lock.path.exists()
            assert _snapshot(cfg.memory_repo) == snapshot
        finally:
            try:
                _, stderr = holder.communicate(b"\n", timeout=10)
            except subprocess.TimeoutExpired:
                holder.kill()
                holder.communicate()
                raise
        assert holder.returncode == 0, stderr
    assert not lock.path.exists() and pending.read_bytes() == original


def test_t13_reclaims_stale_locks_without_stealing_live_owner(memory_cfg: AppConfig) -> None:
    """超过两小时的失效锁可回收，已确认存活的持锁人仍受保护。"""
    lock = DreamLock(memory_cfg.memory_repo)
    stale = (datetime.now(CHINA_TZ) - timedelta(hours=3)).isoformat()
    atomic_write_text(lock.path, json.dumps({"pid": 2**31 - 1, "started_at": stale, "purpose": "harvest"}))
    with lock:
        payload = json.loads(lock.path.read_text(encoding="utf-8"))
        assert payload["pid"] == os.getpid() and payload["purpose"] == "dream"
        payload["started_at"] = stale
        atomic_write_text(lock.path, json.dumps(payload))
        with pytest.raises(DreamLockError):
            with DreamLock(memory_cfg.memory_repo):
                pytest.fail("不能抢占仍存活进程所持的锁")
    assert not lock.path.exists()


@pytest.mark.slow
def test_t13_git_revert_restores_tracked_memory(memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """做梦触发真实 Git 快照，真实 revert 恢复全部受跟踪的 Markdown。"""
    cfg = memory_cfg
    repo = cfg.memory_repo
    init_memory_repo(cfg, init_git=False)
    old = _write_doc(cfg, "old", age=5, project="alpha")
    dormant = _write_doc(cfg, "dormant", age=90, project="alpha", salience=0.1)
    quotes = ["我每次都检查维护成本。", "维护成本是我的固定检查项。"]
    pending, source = _write_proposal_fragment(cfg, "first", quotes[0])
    second, other_source = _write_proposal_fragment(cfg, "second", quotes[1])
    human_tracked = repo / "manual-edits.md"
    atomic_write_text(human_tracked, "人工基线。")
    baseline = _init_test_git(repo, monkeypatch)
    original_tree = git_ops.run_git(repo, "rev-parse", "HEAD^{tree}").stdout.strip()
    tracked_paths = git_ops.run_git(repo, "ls-files", "-z").stdout.rstrip("\0").split("\0")
    original_files = {path: (repo / path).read_bytes() for path in tracked_paths if path != human_tracked.name}
    atomic_write_text(human_tracked, "人工未暂存编辑。")
    staged_draft = repo / "staged-draft.md"
    loose_draft = repo / "another-session-draft.md"
    atomic_write_text(staged_draft, "人工已暂存草稿。")
    atomic_write_text(loose_draft, "其他会话未跟踪草稿。")
    git_ops.run_git(repo, "add", "--", staged_draft.name)
    human_files = {path.name: path.read_bytes() for path in (human_tracked, staged_draft, loose_draft)}
    human_status = git_ops.git_worktree_status(repo)
    response = _response(supersedes=["old"])
    response["core_proposals"] = [{"target_file": "decision_style.md", "title": "审批建议", "reason": "重复出现。",
                                  "suggested_markdown": "检查维护成本。",
                                  "source_ids": [pending.id, second.id], "user_quotes": quotes}]

    report = run_dream(cfg, skip_harvest=True, llm_client=_BatchSourceClient([(response, 25)]), now=_NOW)
    assert report["status"] == "success" and report["git_commit_sha"], report
    assert git_ops.run_git(repo, "rev-parse", "HEAD^").stdout.strip() == baseline
    assert git_ops.run_git(repo, "log", "-1", "--format=%s").stdout.strip() == (
        "dream(2030-06-15): +1 episodic, ~0 proj, -1 archived, 1 proposals"
    )
    assert report["inbox_consumed"] == 2 and not source.exists() and not other_source.exists()
    assert not dormant.exists() and old.read_bytes() != original_files["episodic/old.md"]
    changed = git_ops.run_git(repo, "diff-tree", "--no-commit-id", "--name-only", "--no-renames", "-r", "-z", "HEAD").stdout
    assert set(filter(None, changed.split("\0"))) == set(report["changed_paths"])
    assert set(human_files).isdisjoint(report["changed_paths"])
    assert git_ops.git_worktree_status(repo) == human_status
    assert {name: (repo / name).read_bytes() for name in human_files} == human_files

    # Git 要求回滚前无预先暂存的改动，保留草稿原字节，仅撤销其暂存。
    git_ops.run_git(repo, "restore", "--staged", "--", staged_draft.name)
    before_revert = git_ops.git_worktree_status(repo)
    git_ops.run_git(repo, "revert", "--no-commit", "HEAD")
    _commit_test_index(git_ops.run_git, repo, "撤销做梦快照")
    assert git_ops.run_git(repo, "rev-parse", "HEAD^{tree}").stdout.strip() == original_tree
    assert {path: (repo / path).read_bytes() for path in original_files} == original_files
    assert {name: (repo / name).read_bytes() for name in human_files} == human_files
    assert git_ops.git_worktree_status(repo) == before_revert
    sync_index(cfg, full_verify=True)
    created_rel, = report["created"]
    assert all(hit.rel_path != created_rel for hit in search_memories(cfg, "阶段决策"))
    with open_db(cfg) as conn:
        assert get_document_row(conn, created_rel) is None
        assert get_document_row(conn, pending.id)["bucket"] == "inbox"
        assert get_document_row(conn, second.id)["bucket"] == "inbox"
        assert get_document_row(conn, "old")["status"] == "active"
        assert get_document_row(conn, "dormant")["bucket"] == "episodic"


@pytest.mark.parametrize("bucket", ["projects", "daily"])
@pytest.mark.slow
def test_b09_protects_note_edited_while_model_returns(
    memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch, bucket: str,
) -> None:
    cfg = memory_cfg
    repo = cfg.memory_repo
    init_memory_repo(cfg, init_git=False)
    note, pending = write_inbox_note(repo, "拟更新", "保留源片段。", project="alpha")
    response = _response()
    if bucket == "daily":
        _, card, _ = storage_repo.upsert_daily_digest_with_bytes(repo, note.created_at[:10], "alpha", "旧进度。")
        response["daily_summary"] = "模型文字。"
    else:
        card = _write_doc(cfg, "alpha", bucket="projects", age=3, project="alpha")
        response["project_updates"] = [{"project": "alpha", "title": "拟更新", "content": "模型文字。"}]
    before = _init_test_git(repo, monkeypatch)

    class EditingClient(_BatchSourceClient):
        def complete(self, system_prompt, user_prompt):
            atomic_write_text(card, card.read_text(encoding="utf-8") + "人工草稿。\n")
            return super().complete(system_prompt, user_prompt)

    report = run_dream(cfg, skip_harvest=True, llm_client=EditingClient([(response, 20)]), now=_NOW)
    assert report["status"] == "partial" and report["git_commit_sha"] is None
    assert "已有未提交改动" in report["error_message"] and pending.exists()
    assert card.read_text(encoding="utf-8").endswith("人工草稿。\n")
    assert git_ops.git_worktree_status(repo) == {card.relative_to(repo).as_posix(): " M"}
    assert git_ops.run_git(repo, "rev-parse", "HEAD").stdout.strip() == before


@pytest.mark.parametrize("after_preflight", [False, True], ids=["before-snapshot", "after-preflight"])
@pytest.mark.slow
def test_b09_freezes_project_update_against_same_path_manual_edit(
    memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch, after_preflight: bool,
) -> None:
    """快照前冲突保持 HEAD 与索引，检查后竞态也只能提交本轮冻结的字节。"""
    cfg = memory_cfg
    repo = cfg.memory_repo
    init_memory_repo(cfg, init_git=False)
    card = _write_doc(cfg, "alpha", bucket="projects", age=3, project="alpha")
    rel = card.relative_to(repo).as_posix()
    write_inbox_note(repo, "拟更新", "等待模型提炼。", project="alpha")
    before = _init_test_git(repo, monkeypatch)
    baseline_card = card.read_text(encoding="utf-8")
    atomic_write_text(repo / "staged.md", "人工预先暂存。")
    git_ops.run_git(repo, "add", "--", "staged.md")
    real_index = repo / ".git/index"
    index_before = real_index.read_bytes()
    card_stage = git_ops.run_git(repo, "ls-files", "--stage", "--", rel).stdout
    response = _response()
    response["project_updates"] = [{"project": "alpha", "title": "做梦更新", "content": "模型写入的项目背景。"}]
    marker = "人工追加草稿。\n"
    freeze = []

    def edit_card():
        frozen = card.read_text(encoding="utf-8")
        assert "模型写入的项目背景" in frozen and marker not in frozen
        freeze.append(frozen)
        atomic_write_text(card, frozen + marker)

    if after_preflight:
        run_git = git_ops.run_git

        def edit_before_commit(directory, *args, **kwargs):
            if args[:2] == ("commit", "-m"):
                assert directory == repo and kwargs["env"]["GIT_INDEX_FILE"] != str(real_index)
                assert real_index.read_bytes() == index_before
                edit_card()
            return run_git(directory, *args, **kwargs)

        monkeypatch.setattr(git_ops, "run_git", edit_before_commit)
    else:
        write_report = runner._write_report

        def edit_before_snapshot(config, report, day):
            if not freeze:
                edit_card()
            write_report(config, report, day)

        monkeypatch.setattr(runner, "_write_report", edit_before_snapshot)

    report = run_dream(cfg, skip_harvest=True, llm_client=_BatchSourceClient([(response, 20)]), now=_NOW)
    frozen, = freeze
    assert card.read_text(encoding="utf-8") == frozen + marker
    head_card = git_ops.run_git(repo, "show", f"HEAD:{rel}").stdout
    if after_preflight:
        assert report["status"] == "success" and report["git_commit_sha"], report
        assert head_card == frozen
        assert git_ops.run_git(repo, "show", f":{rel}").stdout == frozen
        assert git_ops.run_git(repo, "diff", "--cached", "--", rel).stdout == ""
        assert git_ops.git_worktree_status(repo)[rel] == " M"
        assert git_ops.run_git(repo, "show", ":staged.md").stdout == "人工预先暂存。\n"
    else:
        assert git_ops.run_git(repo, "ls-files", "--stage", "--", rel).stdout == card_stage
        assert report["status"] == "partial" and report["git_commit_sha"] is None, report
        assert git_ops.run_git(repo, "rev-parse", "HEAD").stdout.strip() == before
        assert head_card == baseline_card and real_index.read_bytes() == index_before
        assert rel in report["error_message"] and "内容冲突" in report["error_message"]
        assert rel in (repo / report["report_path"]).read_text(encoding="utf-8")


@pytest.mark.parametrize("bucket", ["proposals", "projects", "episodic", "daily"])
@pytest.mark.slow
def test_b09_keeps_writer_bytes_if_edited_before_writer_returns(
    memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch, bucket: str,
) -> None:
    """原子写返回前出现人工追加时，所有笔记写入器仍交付自己的版本。"""
    cfg = memory_cfg
    repo = cfg.memory_repo
    init_memory_repo(cfg, init_git=False)
    quotes = ["我一直记录决策依据。", "记录决策依据是我的固定做法。"]
    first, _ = _write_proposal_fragment(cfg, "first", quotes[0])
    second, _ = _write_proposal_fragment(cfg, "second", quotes[1])
    baseline = _init_test_git(repo, monkeypatch)
    index = repo / ".git/index"
    original_index = index.read_bytes()
    original_core = _snapshot(repo / "core")
    response = _response()
    response["project_updates"] = [{"project": "alpha", "title": "拟更新", "content": "项目背景。"}]
    response["daily_summary"] = "本批工作进展。"
    response["core_proposals"] = [{"target_file": "decision_style.md", "title": "待审核建议",
                                  "reason": "反复强调。", "suggested_markdown": "记录决策依据。",
                                  "source_ids": [first.id, second.id], "user_quotes": quotes}]
    manual = "人工追加手稿。\n".encode("utf-8")
    frozen: dict[Path, bytes] = {}

    def append_after_atomic_write(path: Path, text: str) -> bytes:
        written = atomic_write_text(path, text)
        if path.parent.name == bucket:
            assert written == path.read_bytes()
            frozen[path] = written
            with path.open("ab") as file:
                file.write(manual)
        return written

    monkeypatch.setattr(storage_repo, "atomic_write_text", append_after_atomic_write)
    report = run_dream(cfg, skip_harvest=True, llm_client=_BatchSourceClient([(response, 20)]), now=_NOW)
    path, = frozen
    rel = path.relative_to(repo).as_posix()
    assert report["status"] == "partial" and report["git_commit_sha"] is None, report
    assert rel in report["error_message"] and rel in (repo / report["report_path"]).read_text(encoding="utf-8")
    assert path.read_bytes() == frozen[path] + manual
    assert git_ops.run_git(repo, "rev-parse", "HEAD").stdout.strip() == baseline
    assert index.read_bytes() == original_index and _snapshot(repo / "core") == original_core


@pytest.mark.parametrize("dry_run", [True, False], ids=["preview", "write"])
def test_n01_preserves_successful_harvest_results_with_file_errors(memory_cfg: AppConfig, dry_run: bool) -> None:
    """逐文件收割错误降级状态，成功读到的新片段仍进入当前分组。"""
    cfg = memory_cfg
    write_inbox_note(cfg.memory_repo, "已入箱", "既有正文。", project="alpha")
    before = _snapshot(cfg.memory_repo)
    private_error = "private-source-file-with-fixture-secret.jsonl"
    client = _BatchSourceClient([(_response(), 20)])

    def harvest_partial(config: AppConfig, *, dry_run: bool) -> dict:
        assert config is cfg
        if not dry_run:
            write_inbox_note(cfg.memory_repo, "新标题", "新日志正文。", project="alpha")
        return {"status": "dry_run_partial" if dry_run else "partial", "harvested_count": 1,
                "errors": [f"PermissionError: {private_error}"],
                "preview_chunks": [{"title": "新标题", "project": "alpha", "text": "新日志正文。"}]}

    report = run_dream(cfg, dry_run=dry_run, llm_client=client, harvest_fn=harvest_partial, now=_NOW)
    assert report["status"] == ("dry_run_partial" if dry_run else "partial")
    assert report["harvested_count"] == 1 and "1 个来源文件读取失败" in report["error_message"]
    assert private_error not in json.dumps(report, ensure_ascii=False)
    if dry_run:
        batch, = report["preview"]
        assert batch["project"] == "alpha" and batch["fragment_count"] == 2 and batch["estimated_prompt_tokens"] > 0
        assert {item["content"] for item in batch["prompt_summary"]["fragments"]} == {"既有正文。", "新日志正文。"}
        assert not client.calls and _snapshot(cfg.memory_repo) == before and not cfg.index_dir.exists()
    else:
        assert len(client.calls) == 1 and report["inbox_consumed"] == 2


@pytest.mark.parametrize("json_mode", [False, True], ids=["text", "json"])
def test_n01_cli_dry_run_preserves_local_preview_when_harvest_fails(
    memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], json_mode: bool,
) -> None:
    """采集日志读取失败时，保留既有清洁预览并返回非零退出码。"""
    cfg = memory_cfg
    write_inbox_note(cfg.memory_repo, "已有标题", "已有入箱正文。", project="local")
    atomic_write_text(cfg.memory_repo / "config.toml", "[harvest]\nenabled = true\n")
    before = _snapshot(cfg.memory_repo)
    monkeypatch.delenv("PERSONAL_MEMORY_CONFIG", raising=False)

    def fail_harvest(config, *, dry_run):
        assert config.memory_repo == cfg.memory_repo and dry_run
        raise PermissionError("合成日志不可读")

    monkeypatch.setattr(harvest, "run_harvest", fail_harvest)
    args = ["--repo", str(cfg.memory_repo), "dream", "--dry-run"]
    if json_mode:
        args.append("--json")
    assert cli.main(args) == 1
    output = capsys.readouterr()
    if json_mode:
        report = json.loads(output.out)
        assert report["status"] == "dry_run_partial" and "收割阶段未完成" in report["error_message"]
        preview, = report["preview"]
        assert preview["project"] == "local" and preview["fragment_count"] == 1
        assert preview["prompt_summary"]["fragments"][0]["content"] == "已有入箱正文。"
    else:
        assert "dry_run_partial" in output.out and "已有入箱正文。" in output.out
        assert "收割阶段未完成" in output.err
    assert _snapshot(cfg.memory_repo) == before and not cfg.index_dir.exists()


def test_second_dream_run_appends_to_same_day_report(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    write_inbox_note(cfg.memory_repo, "晨间材料", "虚构晨间材料。", project="alpha")
    morning = run_dream(cfg, skip_harvest=True, llm_client=_BatchSourceClient([(_response(), 37)]), now=_NOW)
    assert morning["status"] == "success"
    path = cfg.memory_repo / morning["report_path"]
    original = path.read_bytes()
    write_inbox_note(cfg.memory_repo, "午间材料", "虚构午间材料。", project="alpha")
    noon = run_dream(cfg, skip_harvest=True, include_backfill=False,
                     llm_client=_BatchSourceClient([(_response(), 53)]), now=_NOW.replace(hour=12, minute=34, second=56))
    assert noon["status"] == "success" and noon["report_path"] == morning["report_path"]
    assert path.read_bytes().startswith(original)
    report = path.read_text(encoding="utf-8")
    assert "---\n\n## 续跑记录（12:34:56 · 即时队列）" in report
    assert "Token 用量：37" in report and "Token 用量：53" in report
    assert b"\r" not in path.read_bytes()


def test_default_dream_config_uses_disabled_local_endpoint(memory_cfg: AppConfig, tmp_path: Path) -> None:
    """构造默认配置和读取缺字段的 TOML 时使用相同回退值。"""
    config_file = tmp_path / "partial.toml"
    config_file.write_text("[dream]\nenabled = false\n", encoding="utf-8", newline="\n")
    loaded = load_config(config_file, memory_repo_override=memory_cfg.memory_repo).dream
    assert loaded.enabled is False
    for dream in (DreamConfig(), loaded):
        assert (dream.provider, dream.base_url, dream.model, dream.max_tokens_per_run, dream.timeout_seconds) == (
            "openai-compatible", "http://127.0.0.1:11434/v1", "local-model", 600_000, 120,
        )
    atomic_write_text(config_file, "[dream]\nmax_tokens_per_run = 123456\n")
    assert load_config(config_file, memory_repo_override=memory_cfg.memory_repo).dream.max_tokens_per_run == 123456


@pytest.mark.parametrize(("host", "configured_key"), [
    ("127.0.0.1", None), ("localhost", None), ("[::1]", None), ("127.0.0.1", "fixture-configured-key"),
])
def test_magpie_loopback_auth_and_fenced_response(
    memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch, host: str, configured_key: str | None,
) -> None:
    """回环入口使用可选认证，请求继续脱敏，围栏由客户端先剥离。"""
    cfg = memory_cfg
    cfg.dream.provider = "magpie"
    cfg.dream.base_url = f"http://{host}:8000/v1"
    cfg.dream.api_key_env = "PERSONAL_MEMORY_TEST_DREAM_KEY"
    cfg.dream.api_key_file = cfg.memory_repo / "missing-key.txt"
    monkeypatch.delenv(cfg.dream.api_key_env, raising=False)
    if configured_key:
        monkeypatch.setenv(cfg.dream.api_key_env, configured_key)
    response = json.dumps(_response(), ensure_ascii=False)
    seen = []

    def transport(request, timeout):
        seen.append(json.loads(request.data))
        assert request.full_url == f"http://{host}:8000/v1/chat/completions" and timeout == 120
        assert request.get_header("Authorization") == f"Bearer {configured_key or 'local-magpie'}"
        return json.dumps({"usage": {"total_tokens": 45}, "choices": [{
            "message": {"content": f"  ```json\r\n{response}\r\n```\n"}, "finish_reason": "stop",
        }]}).encode()

    client = DeepSeekClient(cfg, transport=transport)
    raw = client.complete("password=fixture-only-system-secret", "sk-" + "y" * 24)
    assert raw == response and parse_dream_output(raw)["episodic_items"][0]["title"] == "阶段决策"
    payload, = seen
    assert payload["model"] == "local-model"
    assert [item["content"] for item in payload["messages"]] == ["password=[REDACTED:SECRET]", "[REDACTED:API_KEY]"]


@pytest.mark.parametrize(("url", "key", "reason"), [
    ("http://example.com/v1", "fixture-key", "地址"),
    ("http://localhost.example.com/v1", "fixture-key", "地址"),
    ("http://[::1]example.com:8000/v1", "fixture-key", "地址"),
    ("http://@localhost:8000/v1", "fixture-key", "地址"),
    ("http://localhost:8000/v1?", "fixture-key", "地址"),
    ("https://api.deepseek.com/v1#", "fixture-key", "地址"),
    ("https://api.deepseek.com/v1", None, "密钥"),
    ("https://api.deepseek.com/v1", "fixture key with spaces", "密钥"),
    ("https://api.deepseek.com/v1", "合成密钥", "密钥"),
])
def test_dream_client_rejects_unsafe_urls_and_keys(
    memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch, url: str, key: str | None, reason: str,
) -> None:
    cfg = memory_cfg
    cfg.dream.base_url = url
    cfg.dream.api_key_env = "PERSONAL_MEMORY_TEST_DREAM_KEY"
    cfg.dream.api_key_file = cfg.memory_repo / "missing-key.txt"
    monkeypatch.delenv(cfg.dream.api_key_env, raising=False)
    if key:
        monkeypatch.setenv(cfg.dream.api_key_env, key)

    def reject_transport(*args):
        pytest.fail("不安全的配置不能到达传输入口")

    client = DeepSeekClient(cfg, transport=reject_transport)
    with pytest.raises(LLMClientError, match=reason):
        client.complete("系统提示", "用户输入")
    assert client.tokens_used == 0


def test_fenced_dream_output_remains_strict() -> None:
    """围栏兼容只去除包装，畸形条目和围栏外文字均被拒绝。"""
    response = _response()
    response["core_proposals"] = [{
        "target_file": "preferences.md", "title": "先结论后细节", "reason": "多个片段反复提到。",
        "suggested_markdown": "用日常语言交付可直接使用的文档。",
    }]
    fenced = f"```json\n{json.dumps(response, ensure_ascii=False)}\n```"
    parsed = parse_dream_output(fenced)
    assert parsed["core_proposals"] == response["core_proposals"]
    with pytest.raises(DreamSchemaError):
        parse_dream_output(f"说明文字\n{fenced}")
    response["episodic_items"].append(None)
    with pytest.raises(DreamSchemaError, match=r"episodic_items\[1\]"):
        parse_dream_output(f"```json\n{json.dumps(response)}\n```")


def test_deepseek_request_budget_and_retries(memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """用假传输检查协议参数、认证、三次退避和服务端实际用量。"""
    cfg = memory_cfg
    cfg.dream.base_url = "https://api.deepseek.com/v1"
    cfg.dream.model = "deepseek-chat"
    cfg.dream.api_key_env = "PERSONAL_MEMORY_TEST_DREAM_KEY"
    cfg.dream.timeout_seconds = 7
    cfg.dream.max_tokens_per_run = 25_000
    monkeypatch.setenv(cfg.dream.api_key_env, "fixture-credential")
    delays: list[float] = []
    monkeypatch.setattr(llm_client.time, "sleep", delays.append)
    reservations: list[int] = []

    def transport(request, timeout):
        assert timeout == 7 and request.get_method() == "POST"
        assert request.full_url == "https://api.deepseek.com/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer fixture-credential"
        data = json.loads(request.data)
        assert data["model"] == "deepseek-chat" and data["temperature"] == 0.2
        assert data["response_format"] == {"type": "json_object"}
        reserved = 34 + data["max_tokens"]
        reservations.append(reserved)
        assert client.tokens_used == reserved <= cfg.dream.max_tokens_per_run
        assert b"fixture-credential" not in request.data
        if len(reservations) in (1, 2):
            raise HTTPError(request.full_url, 429 if len(reservations) == 1 else 503, "模拟错误", None, None)
        if len(reservations) == 3:
            raise URLError(ConnectionRefusedError("模拟连接拒绝"))
        return b'{"usage":{"total_tokens":45},"choices":[{"message":{"content":"{}"},"finish_reason":"stop"}]}'

    client = DeepSeekClient(cfg, transport=transport)
    assert client.complete("s", "u") == "{}" and client.tokens_used == 45
    assert reservations == [16_418] * 4
    assert len(delays) == 3
    assert 5 <= delays[0] <= 6.25 and 10 <= delays[1] <= 12.5 and 20 <= delays[2] <= 25
    with pytest.raises(TokenBudgetExceeded):
        client.complete("s" * 25_000, "u")
    assert len(reservations) == 4


@pytest.mark.parametrize(("limit", "sent_max_tokens"), [(25_000, 16_384), (10_000, 9_966)])
def test_reasoning_output_cap_is_sent_and_clamped_to_remaining_budget(memory_cfg, limit, sent_max_tokens):
    memory_cfg.dream.max_tokens_per_run = limit
    sent = []

    def transport(request, timeout):
        cap = json.loads(request.data)["max_tokens"]
        sent.append(cap)
        # 虚构服务端：思考加正文需 12,000 个输出 Token，额度不足就只返回半截内容。
        fits = cap >= 12_000
        return json.dumps({
            "usage": {"total_tokens": 34 + min(cap, 12_000)},
            "choices": [{"message": {"content": "{}" if fits else "{"},
                         "finish_reason": "stop" if fits else "length"}],
        }).encode()

    client = DeepSeekClient(memory_cfg, transport=transport)
    if limit == 25_000:
        assert client.complete("s", "u") == "{}"
        assert client.tokens_used == 12_034
    else:
        with pytest.raises(LLMClientError, match="未返回完整的 JSON 内容"):
            client.complete("s", "u")
        assert client.tokens_used == limit
    assert sent == [sent_max_tokens]


@pytest.mark.parametrize(("retry_after", "expected"), [
    ("7", 7), (formatdate(1_700_000_020, usegmt=True), 20), ("6000", 60),
    (formatdate(1_700_006_000, usegmt=True), 60), ("invalid", None),
    ("Tue, 14 Nov 2023 22:13:40 GMT garbage", None),
    ("Tuesday, 14-Nov-23 22:13:40 GMT", 20), ("Tue Nov 14 22:13:40 2023", 20),
    (formatdate(1_699_999_900, usegmt=True), 0),
])
def test_deepseek_retry_after_uses_injected_sleep(memory_cfg, monkeypatch, retry_after, expected):
    monkeypatch.setattr(llm_client.time, "time", lambda: 1_700_000_000)
    monkeypatch.setattr(llm_client.random, "uniform", lambda *_: 1.0)
    memory_cfg.dream.max_tokens_per_run = 100
    headers = Message()
    headers["Retry-After"] = retry_after
    attempts = []
    delays = []

    def transport(request, timeout):
        attempts.append(json.loads(request.data)["max_tokens"])
        if len(attempts) <= 3:
            # Retry-After 在 429 和可重试 5xx 上都有效。
            status = 429 if len(attempts) < 3 else 503
            raise HTTPError(request.full_url, status, "模拟拒单", headers, None)
        return b'{"usage":{"total_tokens":45},"choices":[{"message":{"content":"{}"}}]}'

    client = DeepSeekClient(memory_cfg, transport=transport, sleep_fn=delays.append)
    assert client.complete("s", "u") == "{}" and client.tokens_used == 45
    assert attempts == [66] * 4
    assert delays == ([5, 10, 20] if expected is None else [expected] * 3)


def test_deepseek_mixed_retryable_statuses_do_not_reduce_backoff(memory_cfg, monkeypatch):
    monkeypatch.setattr(llm_client.random, "uniform", lambda *_: 1.0)
    statuses = iter([429, 503, 408, None])
    delays = []

    def transport(request, timeout):
        if (status := next(statuses)) is not None:
            raise HTTPError(request.full_url, status, "模拟瞬时错误", Message(), None)
        return b'{"usage":{"total_tokens":40},"choices":[{"message":{"content":"{}"}}]}'

    client = DeepSeekClient(memory_cfg, transport=transport, sleep_fn=delays.append)
    assert client.complete("s", "u") == "{}"
    assert delays == [5, 10, 20] and client.tokens_used == 40


@pytest.mark.parametrize("limit", [100, 25_000])
@pytest.mark.parametrize("failure", ["oversized", "short-body", "read-error"])
def test_deepseek_blocks_more_requests_if_error_usage_cannot_be_read(memory_cfg, limit, failure):
    memory_cfg.dream.max_tokens_per_run = limit
    headers = Message()
    if failure == "read-error":
        class BrokenBody(BytesIO):
            def read(self, size=-1):
                raise ValueError("fixture-private-body")

        body = BrokenBody()
    elif failure == "oversized":
        body = BytesIO(json.dumps({"error":"x" * 70_000, "usage":{"total_tokens":80}}).encode())
    else:
        headers["Content-Length"] = "500"
        body = BytesIO(b'{"error":"incomplete"')
    calls, delays = [], []

    def transport(request, timeout):
        calls.append(request)
        if len(calls) == 1:
            raise HTTPError(request.full_url, 503, "模拟错误", headers, body)
        return b'{"usage":{"total_tokens":40},"choices":[{"message":{"content":"{}"}}]}'

    client = DeepSeekClient(memory_cfg, transport=transport, sleep_fn=delays.append)
    with pytest.raises(LLMClientError, match="HTTP 503.*无法确认用量") as raised:
        client.complete("s", "u")
    assert "fixture-private-body" not in str(raised.value)
    assert client.tokens_used == min(16_418, limit)
    assert body.closed and len(calls) == 1 and delays == []
    with pytest.raises(TokenBudgetExceeded):
        client.complete("s", "u")
    assert len(calls) == 1
    client.reset_budget()
    assert client.complete("s", "u") == "{}" and client.tokens_used == 40


@pytest.mark.parametrize("usage", [0, 60, 101])
def test_deepseek_accounts_for_http_error_usage_before_retry(memory_cfg, monkeypatch, usage):
    monkeypatch.setattr(llm_client.time, "sleep", lambda _: None)
    memory_cfg.dream.max_tokens_per_run = 100
    attempts = []
    body = BytesIO(json.dumps({"usage": {"total_tokens": usage}}).encode())

    def transport(request, timeout):
        attempts.append(json.loads(request.data)["max_tokens"])
        if len(attempts) == 1:
            raise HTTPError(request.full_url, 503, "模拟瞬时错误", Message(), body)
        return b'{"usage":{"total_tokens":28},"choices":[{"message":{"content":"{}"}}]}'

    client = DeepSeekClient(memory_cfg, transport=transport)
    if usage > 100:
        with pytest.raises(TokenBudgetExceeded, match="运行总预算"):
            client.complete("s", "u")
        assert client.tokens_used == 101 and attempts == [66]
    else:
        assert client.complete("s", "u") == "{}"
        assert client.tokens_used == usage + 28 and attempts == [66, 66 - usage]
    assert body.closed


@pytest.mark.parametrize("failure", ["eof", "reset", "timeout"])
@pytest.mark.parametrize("limit", [100, 25_000])
def test_http_200_interrupted_body_keeps_reservation_and_stops_run(memory_cfg, monkeypatch, failure, limit):
    memory_cfg.dream.max_tokens_per_run = limit
    fragment = b'{"fixture":"private-body-fragment",'
    valid = b'{"usage":{"total_tokens":40},"choices":[{"message":{"content":"{}"}}]}'
    attempts, waits = [], []

    class Wire(BytesIO):
        def read(self, size=-1):
            if len(attempts) == 1 and failure != "eof":
                super().read(8)
                error = ConnectionResetError if failure == "reset" else TimeoutError
                raise error("private-body-fragment")
            return super().read(size)

        def makefile(self, *args, **kwargs):
            return self

    class Opener:
        def open(self, request, timeout):
            attempts.append(request)
            body = fragment if len(attempts) == 1 else valid
            wire = Wire(f"HTTP/1.1 200 OK\r\nContent-Length: {len(valid)}\r\n\r\n".encode() + body)
            response = HTTPResponse(wire)
            response.begin()
            return response

    monkeypatch.setattr(llm_client, "build_opener", lambda *args: Opener())
    client = DeepSeekClient(memory_cfg, sleep_fn=waits.append)
    with pytest.raises(LLMClientError, match="HTTP 200.*正文.*无法确认用量") as raised:
        client.complete("s", "u")
    assert "private-body-fragment" not in str(raised.value)
    assert client.tokens_used == min(16_418, limit)
    assert len(attempts) == 1 and not waits
    with pytest.raises(TokenBudgetExceeded):
        client.complete("s", "u")
    assert len(attempts) == 1
    client.reset_budget()
    assert client.complete("s", "u") == "{}" and client.tokens_used == 40


@pytest.mark.parametrize("failure", ["timeout", "wrapped-timeout", "reset", "wrapped-reset", "http", "url", "unknown"])
def test_deepseek_uncertain_transport_keeps_reservation_and_stops_run(memory_cfg, failure):
    from http.client import RemoteDisconnected

    memory_cfg.dream.max_tokens_per_run = 25_000
    calls, delays = [], []
    secret = "fixture-private-identity"
    errors = {
        "timeout": TimeoutError(secret),
        "wrapped-timeout": URLError(TimeoutError(secret)),
        "reset": ConnectionResetError(secret),
        "wrapped-reset": URLError(ConnectionResetError(secret)),
        "http": RemoteDisconnected(secret),
        "url": URLError(secret),
        "unknown": ValueError(secret),
    }

    def transport(request, timeout):
        calls.append(request)
        if len(calls) == 1:
            raise errors[failure]
        return b'{"usage":{"total_tokens":40},"choices":[{"message":{"content":"{}"}}]}'

    client = DeepSeekClient(memory_cfg, transport=transport, sleep_fn=delays.append)
    with pytest.raises(LLMClientError) as raised:
        client.complete("s", "u")
    assert (len(calls), client.tokens_used, delays) == (1, 16_418, [])
    summary = llm_client.llm_error_summary(raised.value)
    assert "无法确认用量" in summary and secret not in summary
    assert raised.value.__suppress_context__
    with pytest.raises(TokenBudgetExceeded):
        client.complete("s", "u")
    assert len(calls) == 1
    client.reset_budget()
    assert client.complete("s", "u") == "{}" and client.tokens_used == 40


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("failure", ["refused", "dns"])
def test_deepseek_unsent_request_retries_and_refunds(memory_cfg, failure, wrapped):
    from socket import gaierror

    memory_cfg.dream.max_tokens_per_run = 100
    calls, delays = [], []

    def transport(request, timeout):
        calls.append(client.tokens_used)
        error = ConnectionRefusedError if failure == "refused" else gaierror
        reason = error("fixture-private-host")
        raise URLError(reason) if wrapped else reason

    client = DeepSeekClient(memory_cfg, transport=transport, sleep_fn=delays.append)
    with pytest.raises(LLMClientError, match="网络异常") as raised:
        client.complete("s", "u")
    assert "fixture-private-host" not in str(raised.value)
    assert calls == [100] * 4 and len(delays) == 3
    assert client.tokens_used == 0


@pytest.mark.parametrize("limit", [100, 25_000])
def test_success_without_usage_keeps_reservation_and_blocks_further_requests(memory_cfg, limit):
    memory_cfg.dream.max_tokens_per_run = limit
    calls = []

    def transport(request, timeout):
        calls.append(request)
        return b'{"choices":[{"message":{"content":"{}"}}]}'

    client = DeepSeekClient(memory_cfg, transport=transport)
    with pytest.raises(LLMClientError, match="未返回有效的 token 用量.*无法确认用量"):
        client.complete("s", "u")
    with pytest.raises(TokenBudgetExceeded):
        client.complete("s", "u")
    assert client.tokens_used == min(limit, 16_418) and len(calls) == 1


@pytest.mark.parametrize(("failure", "summary", "attempts"), [
    (429, "HTTP 429 限流", 4), (503, "HTTP 503 服务端错误", 4), (401, "HTTP 401 认证失败", 1),
    ("refused", "网络异常", 4), ("connect", "无法确认用量", 1), ("read", "无法确认用量", 1),
    ("network", "无法确认用量", 1), ("unknown", "无法确认用量", 1), ("injected", "模型调用失败", 1),
])
def test_dream_reports_sanitized_request_failure(memory_cfg, monkeypatch, failure, summary, attempts):
    cfg = memory_cfg
    monkeypatch.setattr(llm_client.time, "sleep", lambda _: None)
    _, pending = write_inbox_note(cfg.memory_repo, "待整理", "保留未消化片段。", project="alpha")
    sensitive = "Authorization: Bearer fixture-auth-value https://example.invalid/?ticket=fixture-query-value"
    calls = []

    def transport(request, timeout):
        calls.append(request)
        if isinstance(failure, int):
            body = BytesIO(json.dumps({"error": sensitive}).encode())
            raise HTTPError("https://example.invalid/?ticket=fixture-query-value", failure, sensitive, Message(), body)
        if failure == "refused":
            raise URLError(ConnectionRefusedError(sensitive))
        if failure == "connect":
            raise URLError(TimeoutError(sensitive))
        if failure == "read":
            raise TimeoutError(sensitive)
        if failure == "network":
            raise URLError(sensitive)
        raise ValueError(sensitive)

    class InjectedClient(MockLLMClient):
        def complete(self, system_prompt, user_prompt):
            calls.append(user_prompt)
            raise LLMClientError(sensitive)

    client = InjectedClient([]) if failure == "injected" else DeepSeekClient(cfg, transport=transport)
    report = run_dream(cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert (report["status"], len(calls)) == ("failed", attempts)
    if summary == "无法确认用量":
        assert report["tokens_used"] == client.tokens_used > 0
    else:
        assert report["tokens_used"] == 0
    assert pending.is_file()
    text = (cfg.memory_repo / report["report_path"]).read_text(encoding="utf-8")
    with open_db(cfg) as conn:
        row = conn.execute("SELECT error_message, tokens_used FROM dream_runs WHERE run_id = ?",
                           (report["run_id"],)).fetchone()
    assert row["tokens_used"] == report["tokens_used"] and row["error_message"] == report["error_message"]
    for output in (text, row["error_message"]):
        assert summary in output
        assert not any(secret in output for secret in ("Authorization", "fixture-auth-value", "fixture-query-value"))


def test_deepseek_transport_errors_hide_credentials(memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = memory_cfg
    cfg.dream.api_key_env = "PERSONAL_MEMORY_TEST_DREAM_KEY"
    cfg.dream.max_tokens_per_run = 100
    monkeypatch.setenv(cfg.dream.api_key_env, "fixture-credential")

    def transport(request, timeout):
        raise ValueError(request.get_header("Authorization"))

    with pytest.raises(LLMClientError, match="传输失败") as exc:
        DeepSeekClient(cfg, transport=transport).complete("s", "u")
    assert "fixture-credential" not in str(exc.value)
    assert exc.value.__suppress_context__


@pytest.mark.parametrize("second_usage", [10_000, 13_000, 13_001])
def test_deepseek_reasoning_usage_uses_cumulative_run_budget(memory_cfg, monkeypatch, second_usage):
    cfg = memory_cfg
    cfg.dream.api_key_env = "PERSONAL_MEMORY_TEST_DREAM_KEY"
    cfg.dream.max_tokens_per_run = 31_000
    monkeypatch.setenv(cfg.dream.api_key_env, "fixture-credential")
    reported = iter([18_000, second_usage, 35])
    reservations = []

    def transport(request, timeout):
        reservations.append(34 + json.loads(request.data)["max_tokens"])
        used = next(reported)
        return json.dumps({"usage": {"total_tokens": used}, "choices": [
            {"message": {"content": "{}"}, "finish_reason": "stop"},
        ]}).encode()

    client = DeepSeekClient(cfg, transport=transport)
    assert client.complete("s", "u") == "{}"
    assert client.tokens_used == 18_000 > reservations[0] == 16_418
    if second_usage > 13_000:
        with pytest.raises(TokenBudgetExceeded, match="运行总预算"):
            client.complete("s", "u")
    else:
        assert client.complete("s", "u") == "{}"
    assert client.tokens_used == 18_000 + second_usage
    assert reservations == [16_418, 13_000]
    if second_usage < 13_000:
        assert client.complete("s", "u") == "{}"
        assert client.tokens_used == 18_000 + second_usage + 35
    else:
        if second_usage > 13_000:
            cfg.dream.max_tokens_per_run += 1_000  # 熔断后须显式重置本轮预算。
        with pytest.raises(TokenBudgetExceeded, match="剩余 token 预算不足"):
            client.complete("s", "u")
        assert len(reservations) == 2
        client.reset_budget()
        assert client.complete("s", "u") == "{}"
        assert client.tokens_used == 35


def test_output_schema_cleans_supported_fields_and_rejects_invalid_objects() -> None:
    valid = _response()
    valid["unexpected"] = ["不保留"]
    parsed = parse_dream_output(json.dumps(valid))
    item, = parsed["episodic_items"]
    assert "unexpected" not in parsed and "unknown" not in item
    assert item["salience"] == 1.0 and item["tags"] == ["验证"]
    for invalid in ('{"discarded_count":0,"discarded_count":1}', '{"discarded_count":NaN}', '[]', '{}'):
        with pytest.raises(DreamOutputError):
            parse_dream_output(invalid)


@pytest.mark.parametrize(("group", "entry"), [
    ("episodic_items", None),
    ("episodic_items", {"content": "缺标题"}),
    ("episodic_items", {"title": "有标题", "content": "  "}),
    ("core_proposals", {"target_file": "../rules.md", "title": "标题", "reason": "原因", "suggested_markdown": "正文"}),
])
def test_b07_invalid_output_preserves_entire_pending_batch(memory_cfg: AppConfig, group: str, entry) -> None:
    cfg = memory_cfg
    _, pending = write_inbox_note(cfg.memory_repo, "源片段", "源正文。", project="alpha")
    original = pending.read_bytes()
    malformed = _response()
    malformed[group].append(entry)  # 有效项和非法项混在一起时也拒绝整批。
    malformed["discarded_count"] = 0
    with pytest.raises(DreamSchemaError, match=group):
        parse_dream_output(malformed)
    report = run_dream(cfg, skip_harvest=True, llm_client=MockLLMClient([(malformed, 30)]), now=_NOW)
    assert report["status"] == "failed" and report["inbox_consumed"] == 0
    assert group in report["error_message"] and pending.read_bytes() == original
    assert report["created"] == report["processed"] == []
    assert not list((cfg.memory_repo / "inbox/processed").rglob("*.md"))


@pytest.mark.parametrize('opener', ['"', "'", '`', ''])
def test_prompt_redaction_preserves_next_decision_through_transport(memory_cfg, monkeypatch, opener):
    decision = '最后决定保留离线功能。' + opener
    body, = chunk_turns([
        HarvestTurn('user', '先讨论两种模式。'),
        HarvestTurn('assistant', f'示例 password={opener}fixturevalue'),
        HarvestTurn('user', decision),
    ])
    doc = MemoryDocument('item', 'inbox/pending/item.md', 'inbox', '讨论', body)
    prompt = build_user_prompt('', [doc], [])
    captured = []

    def transport(request, timeout):
        captured.append(json.loads(request.data)['messages'][1]['content'])
        return b'{"usage":{"total_tokens":45},"choices":[{"message":{"content":"{}"}}]}'

    monkeypatch.setenv(memory_cfg.dream.api_key_env, 'fixture-credential')
    DeepSeekClient(memory_cfg, transport=transport).complete('test', prompt)
    for text in (prompt, captured[0]):
        payload = json.loads(text)
        assert 'fixturevalue' not in text and '[REDACTED:SECRET]' in text
        assert decision in payload['fragments'][0]['content']
        assert [row['content'] for row in payload['user_utterances']] == ['先讨论两种模式。', decision]


def test_b03_public_client_redacts_both_prompts(memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = memory_cfg
    cfg.dream.api_key_env = "PERSONAL_MEMORY_TEST_DREAM_KEY"
    monkeypatch.setenv(cfg.dream.api_key_env, "fixture-credential")
    system_secret = "fixture-only-system-password"
    user_key = "sk-" + "a" * 24
    captured = []

    def transport(request, timeout):
        captured.append(json.loads(request.data)["messages"])
        return b'{"usage":{"total_tokens":45},"choices":[{"message":{"content":"{}"}}]}'

    client = DeepSeekClient(cfg, transport=transport)
    assert client.complete(f"password={system_secret}", user_key) == "{}"
    assert captured == [[{"role": "system", "content": "password=[REDACTED:SECRET]"},
                         {"role": "user", "content": "[REDACTED:API_KEY]"}]]


def test_b04_m01_preview_includes_redacted_unwritten_harvest_chunks(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    secret_project = "sk-" + "b" * 24
    secret_title = "sk-" + "c" * 24
    secret_body = "sk-" + "d" * 24
    write_inbox_note(cfg.memory_repo, f"已有标题 {secret_title}", f"已有片段 {secret_body}", project=secret_project)
    before = _snapshot(cfg.memory_repo)
    client = MockLLMClient([])

    def harvest(config, *, dry_run):
        assert config is cfg and dry_run
        return {"harvested_count": 1, "preview_chunks": [
            {"project": secret_project, "title": f"新标题 {secret_title}", "text": f"新片段 {secret_body}"},
        ]}

    report = run_dream(cfg, dry_run=True, harvest_fn=harvest, llm_client=client, now=_NOW)
    assert report["status"] == "dry_run" and report["harvested_count"] == 1
    batch, = report["preview"]
    assert batch["project"] == "[REDACTED:API_KEY]" and batch["fragment_count"] == 2
    assert batch["fits_budget"] and batch["estimated_prompt_tokens"] > 0
    fragments = batch["prompt_summary"]["fragments"]
    assert {item["title"] for item in fragments} == {"已有标题 [REDACTED:API_KEY]", "新标题 [REDACTED:API_KEY]"}
    assert {item["content"] for item in fragments} == {"已有片段 [REDACTED:API_KEY]", "新片段 [REDACTED:API_KEY]"}
    serialized = json.dumps(report, ensure_ascii=False)
    assert all(secret not in serialized for secret in (secret_project, secret_title, secret_body))
    assert client.calls == [] and _snapshot(cfg.memory_repo) == before and not cfg.index_dir.exists()


@pytest.mark.slow
def test_b06_large_project_is_split_and_smaller_project_is_not_starved(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    oversized, oversized_path = write_inbox_note(cfg.memory_repo, "超长单片", "超" * 42_000, project="alpha")
    notes = [write_inbox_note(cfg.memory_repo, f"片段{n}", "长" * 7_500, project="alpha") for n in range(7)]
    small, small_path = write_inbox_note(cfg.memory_repo, "短片", "小项目可处理。", project="zeta")

    class Client:
        tokens_used = 0

        def __init__(self):
            self.calls = []

        def complete(self, system, user):
            prompt = json.loads(user)
            self.calls.append(prompt)
            assert llm_client.estimate_prompt_tokens(system, user) <= cfg.dream.max_tokens_per_run - self.tokens_used
            self.tokens_used += 500
            return _with_batch_sources(_response(project=prompt["project"]), prompt)

    client = Client()
    report = run_dream(cfg, skip_harvest=True, llm_client=client, now=_NOW)
    projects = [prompt["project"] for prompt in client.calls]
    sent = [chunk["id"] for prompt in client.calls for chunk in prompt["fragments"]]
    assert report["status"] == "partial" and report["inbox_consumed"] == 8
    assert projects.count("alpha") > 1 and projects.index("zeta") < len(projects) - 1
    assert set(sent) == {small.id, *(doc.id for doc, _ in notes)} and len(sent) == 8
    assert oversized.id not in sent and oversized_path.is_file() and not small_path.exists()


def test_b06_persists_fair_rotation_under_replenished_backlog(
    memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """紧预算下第一轮先服务 alpha，重建客户端后 zeta 获得下一轮优先权。"""
    cfg = memory_cfg
    # 留出核心提案准入提示的篇幅，仍只够在每轮处理一个项目的片段。
    cfg.dream.max_tokens_per_run = len(SYSTEM_PROMPT.encode("utf-8")) + 4_800
    cfg.dream.api_key_env = "PERSONAL_MEMORY_TEST_DREAM_KEY"
    monkeypatch.setenv(cfg.dream.api_key_env, "fixture-credential")
    _, zeta_path = write_inbox_note(cfg.memory_repo, "旧短片", "旧片等候处理。", project="zeta")
    for number in range(4):
        write_inbox_note(cfg.memory_repo, f"持续积压 {number}", "长" * 1_250, project="alpha")
    sync_index(cfg)  # 模拟升级前已经存在但尚未建立调度表的数据库。
    with open_db(cfg) as conn:
        assert conn.execute("SELECT 1 FROM sqlite_schema WHERE name = 'dream_schedule'").fetchone() is None

    calls_by_run = []
    for number in range(3):
        calls = []
        calls_by_run.append(calls)

        def transport(request, timeout):
            payload = json.loads(request.data)
            system, user = (item["content"] for item in payload["messages"])
            prompt = json.loads(user)
            input_tokens = len(system.encode("utf-8")) + len(user.encode("utf-8")) + 32
            reserved = input_tokens + payload["max_tokens"]
            assert sum(used for _, used in calls) + reserved <= cfg.dream.max_tokens_per_run
            assert len(prompt["fragments"]) == 1
            # 模拟量须容纳扩展后的提示词；保留预算紧到每轮只能处理一份的条件。
            usage = input_tokens + 128
            assert usage <= reserved, (input_tokens, reserved, calls)
            calls.append((prompt["project"], usage))
            response = _with_batch_sources(_response(project=prompt["project"]), prompt)
            return json.dumps({"usage": {"total_tokens": usage}, "choices": [{
                "message": {"content": json.dumps(response)},
            }]}).encode()

        report = run_dream(cfg, skip_harvest=True, llm_client=DeepSeekClient(cfg, transport=transport), now=_NOW)
        assert (report["status"], report["inbox_consumed"]) == ("partial", 1), (
            number, calls, report["error_message"], report["tokens_used"],
        )
        assert 0 < report["tokens_used"] == sum(used for _, used in calls) <= cfg.dream.max_tokens_per_run
        if calls[0][0] == "alpha":
            write_inbox_note(cfg.memory_repo, f"新补片 {number}", "长" * 1_250, project="alpha")
        if number == 0:
            assert zeta_path.is_file() and calls[0][0] == "alpha"
        with open_db(cfg) as conn:
            cursor = conn.execute("SELECT last_project FROM dream_schedule WHERE singleton = 1").fetchone()[0]
            assert cursor == calls[-1][0]
            assert conn.execute("SELECT count(*) FROM documents WHERE bucket = 'inbox' AND project = 'alpha'").fetchone()[0] >= 3

    assert [calls[0][0] for calls in calls_by_run] == ["alpha", "zeta", "alpha"]
    assert not zeta_path.exists()
    pending = list((cfg.memory_repo / "inbox/pending").glob("*.md"))
    assert len(pending) == 4


def test_b10_archive_delete_failure_rolls_back_and_can_retry(memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = memory_cfg
    active = _write_doc(cfg, "blocked", age=90, salience=0.1)
    original = active.read_bytes()
    unlink = Path.unlink

    def denied(path, *args, **kwargs):
        if path == active:
            raise PermissionError("模拟 Windows 文件共享冲突")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", denied)
        report = run_dream(cfg, skip_harvest=True, skip_llm=True, now=_NOW)
    assert report["status"] == "partial" and report["archived"] == []
    failure, = report["decay_failures"]
    assert failure["id"] == "blocked" and "撤销" in failure["reason"]
    assert active.read_bytes() == original and not list((cfg.memory_repo / "archive").rglob("*.md"))
    assert "沉降失败" in (cfg.memory_repo / report["report_path"]).read_text(encoding="utf-8")
    with open_db(cfg) as conn:
        assert get_document_row(conn, "blocked")["bucket"] == "episodic"
        assert conn.execute("SELECT status FROM dream_runs").fetchone()[0] == "partial"
    retried = run_dream(cfg, skip_harvest=True, skip_llm=True, now=_NOW)
    assert retried["status"] == "success" and not active.exists()
    assert [entry["id"] for entry in retried["archived"]] == ["blocked"]
    assert len(list((cfg.memory_repo / "archive").rglob("*.md"))) == 1


def test_m03_project_update_is_excluded_from_same_batch_supersession(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    path = _write_doc(cfg, "alpha", bucket="projects", age=3, project="alpha")
    write_inbox_note(cfg.memory_repo, "要更新", "新增背景。", project="alpha")
    response = _response(supersedes=["alpha"])
    response["project_updates"] = [{"project": "alpha", "title": "新阶段", "content": "新项目内容仍然可见。"}]
    report = run_dream(cfg, skip_harvest=True, llm_client=_BatchSourceClient([(response, 20)]), now=_NOW)
    assert report["status"] == "success" and report["superseded"] == []
    card, _ = parse_markdown_file(path, "projects/alpha.md", "projects")
    assert card.status == "active" and "新项目内容仍然可见" in card.body
    created, = report["created"]
    doc, _ = parse_markdown_file(cfg.memory_repo / created, created, "episodic")
    assert doc.supersedes == []


def test_v14_project_status_replaces_old_summary_and_prevents_archive(memory_cfg: AppConfig) -> None:
    """最新现况在首行，老项目卡按最近实质更新时间衰减。"""
    cfg = memory_cfg
    born = (_NOW - timedelta(days=400)).isoformat()
    _, path, _ = storage_repo.upsert_project_note_with_bytes(
        cfg.memory_repo, "alpha", "早期记录", "半年前状态。保留早期细节。", timestamp=born,
    )
    first, _ = parse_markdown_file(path, "projects/alpha.md", "projects")
    assert first.body.startswith("> 当前现况：半年前状态。\n")
    updated, _, written = storage_repo.upsert_project_note_with_bytes(
        cfg.memory_repo, "alpha", "本次交付", "最新版本已验收。补充本轮验收细节。",
        timestamp=(_NOW - timedelta(days=1)).isoformat(),
    )
    assert path.read_bytes() == written and updated.created_at == born
    assert updated.body.startswith("> 当前现况：最新版本已验收。\n")
    assert updated.body.count("> 当前现况：") == 1 and "半年前状态。" in updated.body
    assert updated.body.endswith("最新版本已验收。补充本轮验收细节。")
    assert make_summary(updated.body).startswith("> 当前现况：最新版本已验收。")
    manual, _ = upsert_project_note(cfg.memory_repo, "manual", "标题", "近" * 100)
    assert len(manual.body.splitlines()[0].removeprefix("> 当前现况：")) <= 80

    _write_doc(cfg, "old-episodic", age=400, salience=0.8, bucket="episodic")
    ordinary_path = cfg.memory_repo / "episodic/old-episodic.md"
    ordinary, _ = parse_markdown_file(ordinary_path, "episodic/old-episodic.md", "episodic")
    ordinary.updated_at = updated.updated_at
    _write_document(cfg, ordinary)
    archived_ids = {item["id"] for item in run_decay(cfg, now=_NOW)}
    assert ordinary.id in archived_ids and updated.id not in archived_ids
    with open_db(cfg) as conn:
        row = get_document_row(conn, updated.id)
        assert row["bucket"] == "projects" and row["summary"].startswith("> 当前现况：最新版本已验收。")
        assert get_access_stats(conn, updated.id)["last_score"] == pytest.approx(0.8 * math.exp(-cfg.decay.lambda_rate))


def _historical_input(cfg: AppConfig, doc_id: str, date: datetime, *, in_pending: bool = False) -> tuple[MemoryDocument, Path]:
    queue = "pending" if in_pending else "backfill"
    doc = MemoryDocument(
        doc_id, f"inbox/{queue}/{doc_id}.md", "inbox", "历史片段", "早期讨论不代表当前结论。",
        project="alpha", created_at=_NOW.isoformat(),
        extra_meta={"event_time": date.isoformat(), **({"kind": "backfill_chunk"} if in_pending else {})},
    )
    return doc, _write_document(cfg, doc)


@pytest.mark.parametrize(("case", "reason"), [
    ("missing-main", "主卡"), ("unsafe-origin", "归档"), ("invalid", "未通过校验"), ("oversize", "预算"),
])
def test_bad_pending_batch_does_not_starve_history(memory_cfg, case, reason):
    repo = memory_cfg.memory_repo
    bad = MemoryDocument("bad", "inbox/pending/bad.md", "inbox", "待核查", "长" * 50000 if case == "oversize" else "原文",
                         project="alias", created_at=_NOW.isoformat())
    pending = _write_document(memory_cfg, bad)
    original = pending.read_bytes()
    replies = []
    if case in ("missing-main", "unsafe-origin"):
        if case == "unsafe-origin":
            cold = _archive_alpha(memory_cfg)
            cold.extra_meta["archived_from_path"] = "projects/../core/preferences.md"
            _write_document(memory_cfg, cold)
        _write_alias(memory_cfg, superseded_by="proj_alpha", superseded_by_path="projects/alpha.md")
        update = dict(_response(project="alias"), daily_summary="不可保留的摘要。",
                      project_updates=[{"title": "新阶段", "content": "暂不确定的更新。"}])
        update["episodic_items"][0]["source_ids"] = [bad.id]
        update["project_updates"][0]["source_ids"] = [bad.id]
        update["summary_source_ids"] = [bad.id]
        replies.append((update, 20))
    elif case == "invalid":
        replies.append(({}, 20))
    good_doc, good = write_inbox_note(repo, "正常即时", "本轮可处理。", project="zeta")
    past_doc, past = _historical_input(memory_cfg, "past", _NOW - timedelta(days=60))
    current, historical = _response(project="zeta"), _response()
    current["episodic_items"][0]["source_ids"] = [good_doc.id]
    historical["episodic_items"][0]["source_ids"] = [past_doc.id]
    client = MockLLMClient([*replies, (current, 20), (historical, 20)])
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert (report["status"], report["inbox_consumed"]) == ("partial", 2), report
    assert pending.read_bytes() == original and not past.exists() and not good.exists()
    assert report["backfill_consumed"] == 1 and not report["daily"] and not list((repo / "daily").glob("*.md"))
    assert reason in report["error_message"]
    text = (repo / report["report_path"]).read_text(encoding="utf-8")
    assert "inbox/pending/bad.md" in text and reason in text and "历史回溯消化：1" in text


@pytest.mark.parametrize(("damage", "reason"), [("yaml", "YAML"), ("encoding", "UTF-8"), ("io", "读取")])
def test_damaged_pending_reported_without_starving_healthy_queues(memory_cfg, monkeypatch, damage, reason):
    repo = memory_cfg.memory_repo
    rel = "inbox/pending/damaged.md"
    path = repo / rel
    raw = {"yaml": b"---\nid: [broken\n---\nprivate-body\n", "encoding": b"\xffprivate-body", "io": b"private-body"}[damage]
    storage_repo.atomic_write_bytes(path, raw)
    if damage == "io":
        read_text = Path.read_text

        def deny_one_file(self, *args, **kwargs):
            if self == path:
                raise PermissionError("private-failure")
            return read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", deny_one_file)
    _, good = write_inbox_note(repo, "正常即时", "本轮可处理。", project="zeta")
    _, past = _historical_input(memory_cfg, "past", _NOW - timedelta(days=60))
    client = _BatchSourceClient([(_response(project="zeta"), 20), (_response(), 20)])
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert (report["status"], report["inbox_consumed"], report["backfill_consumed"]) == ("partial", 2, 1), report
    assert not good.exists() and not past.exists() and path.read_bytes() == raw
    failure, = report["failed_batches"]
    assert failure["queue"] == "pending" and failure["sources"] == [rel] and reason in failure["reason"]
    assert any(reason in issue and "人工" in issue for issue in report["issues"])
    text = (repo / report["report_path"]).read_text(encoding="utf-8")
    assert rel in text and reason in text and "历史回溯消化：1" in text and "partial" in text
    assert "private-body" not in text and "private-failure" not in text
    with open_db(memory_cfg) as conn:
        assert all(get_document_row(conn, created) is not None for created in report["created"])
        assert conn.execute("SELECT status FROM dream_runs WHERE run_id = ?", (report["run_id"],)).fetchone()[0] == "partial"


def test_damaged_pending_preview_and_retry_are_isolated(memory_cfg):
    repo = memory_cfg.memory_repo
    path = repo / "inbox/pending/retry.md"
    storage_repo.atomic_write_bytes(path, b"\xff")
    before = _snapshot(repo)
    preview = run_dream(memory_cfg, skip_harvest=True, dry_run=True, now=_NOW)
    assert preview["status"] == "dry_run_partial" and len(preview["failed_batches"]) == 1
    assert _snapshot(repo) == before
    first = run_dream(memory_cfg, skip_harvest=True, llm_client=MockLLMClient([]), now=_NOW)
    assert first["status"] == "partial" and not first["processed"] and path.read_bytes() == b"\xff"
    _write_doc(memory_cfg, "retry", age=1, bucket="inbox/pending", project="alpha")
    second = run_dream(memory_cfg, skip_harvest=True, llm_client=_BatchSourceClient([(_response(), 20)]), now=_NOW)
    assert second["status"] == "success" and second["inbox_consumed"] == 1 and not path.exists()


@pytest.mark.parametrize("broken", [False, True])
def test_pending_edited_during_extraction_remains_while_history_advances(memory_cfg, broken):
    repo = memory_cfg.memory_repo
    doc, pending = write_inbox_note(repo, "待确认", "原稿。", project="zeta")
    _, past = _historical_input(memory_cfg, "past", _NOW - timedelta(days=60))

    class EditingClient(_BatchSourceClient):
        def complete(self, system_prompt, user_prompt):
            if not self.calls:
                if broken:
                    storage_repo.atomic_write_bytes(pending, b"\xff")
                else:
                    doc.body = "人工修订。"
                    _write_document(memory_cfg, doc)
            return super().complete(system_prompt, user_prompt)

    client = EditingClient([(_response(project="zeta"), 20), (_response(), 20)])
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert report["status"] == "partial" and report["backfill_consumed"] == report["inbox_consumed"] == 1
    assert not past.exists()
    if broken:
        assert pending.read_bytes() == b"\xff" and "UTF-8" in report["error_message"]
    else:
        assert parse_markdown_file(pending, doc.rel_path, "inbox")[0].body == "人工修订。"
    assert report["failed_batches"][0]["sources"] == [doc.rel_path]


def test_cold_project_rollback_keeps_last_copy_if_archive_path_taken(memory_cfg, monkeypatch):
    repo = memory_cfg.memory_repo
    cold = _archive_alpha(memory_cfg)
    source = repo / cold.rel_path
    _, pending = write_inbox_note(repo, "待整理", "保留原片。", project="alpha")
    replace = os.replace

    def occupy_archive(src, dst):
        if src == pending:
            atomic_write_text(source, "其他归档原件。")
            raise OSError("模拟出箱失败")
        return replace(src, dst)

    monkeypatch.setattr(runner.os, "replace", occupy_archive)
    response = dict(_response(), episodic_items=[], project_updates=[{"title": "续写", "content": "新阶段。"}])
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=_BatchSourceClient([(response, 20)]), now=_NOW)
    assert report["status"] == "failed" and pending.exists()
    assert source.read_text(encoding="utf-8") == "其他归档原件。\n"
    assert "保留首次验收" in (repo / "projects/alpha.md").read_text(encoding="utf-8")
    assert any("归档路径" in issue for issue in report["issues"])


@pytest.mark.parametrize("same_id", [True, False])
def test_cold_project_rollback_preserves_external_card_without_duplicate(memory_cfg, monkeypatch, same_id):
    repo = memory_cfg.memory_repo
    cold = _archive_alpha(memory_cfg)
    original = (repo / cold.rel_path).read_bytes()
    _, pending = write_inbox_note(repo, "待整理", "保留原片。", project="alpha")
    target = repo / "projects/alpha.md"
    external = MemoryDocument(cold.id if same_id else "other", "projects/alpha.md", "projects", "改稿", "人工修订。")
    replace = os.replace

    def edit_before_failure(src, dst):
        if src == pending:
            _write_document(memory_cfg, external)
            raise OSError("模拟出箱失败")
        return replace(src, dst)

    monkeypatch.setattr(runner.os, "replace", edit_before_failure)
    response = dict(_response(), episodic_items=[], project_updates=[{"title": "续写", "content": "新阶段。"}])
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=_BatchSourceClient([(response, 20)]), now=_NOW)
    assert pending.is_file() and target.read_bytes() == serialize_document(external).encode("utf-8")
    assert report["status"] != "success" and not report["processed"]
    if same_id:
        assert not (repo / cold.rel_path).exists()
        assert any("回滚" in issue and "同 ID" in issue for issue in report["issues"])
        assert "projects/alpha.md" in (repo / report["report_path"]).read_text(encoding="utf-8")
    else:
        assert (repo / cold.rel_path).read_bytes() == original


@pytest.mark.parametrize("rollback", [False, True])
def test_dream_cold_project_tracks_both_sides_of_move(memory_cfg, monkeypatch, rollback):
    repo = memory_cfg.memory_repo
    archived = _archive_alpha(memory_cfg)
    source = repo / archived.rel_path
    original = source.read_bytes()
    _, pending = write_inbox_note(repo, "待整理", "确认范围。", project="alpha")
    response = dict(_response(), episodic_items=[], project_updates=[{"title": "新阶段", "content": "第二次验收。"}])
    moved_before_failure = []
    if rollback:
        replace = os.replace

        def fail_move(src, dst):
            if src == pending:
                moved_before_failure.append(not source.exists() and (repo / "projects/alpha.md").is_file())
                raise OSError("模拟出箱失败")
            return replace(src, dst)

        monkeypatch.setattr(runner.os, "replace", fail_move)
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=_BatchSourceClient([(response, 20)]), now=_NOW)
    target = repo / "projects/alpha.md"
    if rollback:
        assert report["status"] == "failed" and not target.exists() and pending.exists()
        assert moved_before_failure == [True] and source.read_bytes() == original
    else:
        assert report["status"] == "success" and not source.exists() and not pending.exists()
        assert {archived.rel_path, "projects/alpha.md"} <= set(report["changed_paths"])
        assert "保留首次验收" in target.read_text(encoding="utf-8")


@pytest.mark.slow
def test_v14_dream_core_context_and_historical_timestamps(memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """即时批次优先，历史事件按原日期落盘且不覆盖较新项目卡。"""
    cfg = memory_cfg
    repo = cfg.memory_repo
    init_memory_repo(cfg, init_git=False)
    assert (repo / "inbox/backfill").is_dir()
    core_path = repo / "core/preferences.md"
    core, _ = parse_markdown_file(core_path, "core/preferences.md", "core")
    core.body = "偏好简洁报告。password=fixture-only-core-password"
    _write_document(cfg, core)
    recent_doc = _write_doc(cfg, "recent", age=2, project="alpha")
    project_before, card, _ = storage_repo.upsert_project_note_with_bytes(
        repo, "alpha", "新阶段", "本周已上线。", timestamp=(_NOW - timedelta(days=1)).isoformat(),
    )
    pending, pending_path = write_inbox_note(repo, "即时项目", "新消息。", project="zeta")
    early, late = _NOW - timedelta(days=380), _NOW - timedelta(days=360)
    older, older_path = _historical_input(cfg, "zzz-old", early)
    newer, newer_path = _historical_input(cfg, "aaa-later", late, in_pending=True)
    sync_index(cfg)
    with open_db(cfg) as conn:
        assert get_document_row(conn, older.id) is None
    baseline = _init_test_git(repo, monkeypatch)

    history = _response(supersedes=["recent", project_before.id])
    history["project_updates"] = [{"project": "alpha", "title": "旧草案", "content": "旧阶段尚未上线。"}]
    history["daily_summary"] = "整理了历史草案。"
    discard_only = {"episodic_items": [], "project_updates": [], "core_proposals": [], "discarded_count": 1}
    current = _response(project="zeta")
    current["episodic_items"][0]["source_ids"] = [pending.id]
    history["episodic_items"][0]["source_ids"] = [older.id]
    history["project_updates"][0]["source_ids"] = [older.id]
    history["summary_source_ids"] = [older.id]
    client = MockLLMClient([(current, 30), (discard_only, 20), (history, 40)])
    report = run_dream(cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert report["status"] == "success" and report["tokens_used"] == 90, report
    assert report["inbox_consumed"] == 3 and report["superseded"] == []
    daily_rel, = report["daily"]
    assert daily_rel == f"daily/{early.date()}.md"
    assert git_ops.run_git(repo, "show", f"HEAD:{daily_rel}").stdout.encode("utf-8") == (repo / daily_rel).read_bytes()
    calls = [json.loads(user) for _, user in client.calls]
    assert [call["project"] for call in calls] == ["zeta", "alpha", "alpha"]
    assert calls[0]["fragments"][0]["event"] == f"[发生日期: {pending.created_at[:10]}]"
    for call, doc, event_time in zip(calls[1:], (newer, older), (late, early), strict=True):
        fragment, = call["fragments"]
        assert (fragment["id"], fragment["event"]) == (doc.id, f"[发生日期: {event_time.date()}]")
    for system, user in client.calls:
        assert "旧历史不得覆盖较新结论" in system and "不重复提案" in system
        assert "偏好简洁报告。password=[REDACTED:SECRET]" in user
        assert "fixture-only-core-password" not in user
    archived_origins = []
    for rel in report["created"]:
        doc, _ = parse_markdown_file(repo / rel, rel, "episodic")
        if doc.extra_meta.get("source_kind") == "backfill":
            archived_origins.append(doc)
    historical, = archived_origins
    assert (historical.created_at, historical.updated_at, historical.extra_meta["event_time"]) == (
        early.isoformat(), early.isoformat(), early.isoformat(),
    )
    assert historical.supersedes == [] and historical.status == "active"
    assert not any(path.exists() for path in (pending_path, older_path, newer_path))
    assert {Path(rel).name for rel in report["processed"]} == {path.name for path in (pending_path, older_path, newer_path)}
    assert git_ops.run_git(repo, "rev-parse", "HEAD^").stdout.strip() == baseline
    changed = git_ops.run_git(repo, "diff", "--name-only", "--no-renames", "-z", "HEAD^", "HEAD").stdout.split("\0")
    assert older.rel_path in changed and set(report["processed"]) <= set(changed)
    assert git_ops.git_worktree_status(repo) == {}
    project, _ = parse_markdown_file(card, project_before.rel_path, "projects")
    assert project.updated_at == project_before.updated_at and project.body.splitlines()[0] == "> 当前现况：本周已上线。"
    assert "## 历史补录" in project.body and "旧阶段尚未上线。" in project.body
    assert parse_markdown_file(recent_doc, "episodic/recent.md", "episodic")[0].status == "active"


def test_v14_b02_mixed_backfill_cannot_redate_old_decision_or_refresh_project(memory_cfg: AppConfig) -> None:
    """较晚的无关碎片不能给旧方向改日期，也不能覆盖已确认现况。"""
    cfg = memory_cfg
    root = cfg.memory_repo
    confirmed_at = (_NOW - timedelta(days=30)).isoformat()
    card, path, _ = storage_repo.upsert_project_note_with_bytes(
        root, "alpha", "已确认方向", "继续采用现行方案。", timestamp=confirmed_at,
    )
    earliest = _NOW - timedelta(days=45, hours=3)
    latest = _NOW - timedelta(days=45, hours=1)
    old, _ = _historical_input(cfg, "old-direction", earliest)
    old.body = "45 天前讨论过旧方向，只用于历史复盘。"
    _write_document(cfg, old)
    admin, _ = _historical_input(cfg, "unrelated-admin", latest, in_pending=True)
    admin.body = "45 天前同日稍晚整理报销单，与项目方向无关。"
    _write_document(cfg, admin)

    response = _response(supersedes=[card.id])
    response["episodic_items"][0].update(title="旧方向复盘", content=old.body, source_ids=[old.id])
    response["project_updates"] = [{"project": "alpha", "title": "旧方向", "content": old.body,
                                    "source_ids": [old.id]}]
    response.update(discarded_ids=[admin.id], discarded_count=1)
    client = MockLLMClient([(response, 40)])
    report = run_dream(cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert report["status"] == "success" and report["inbox_consumed"] == 2
    _, user = client.calls[0]
    assert [item["event"] for item in json.loads(user)["fragments"]] == [
        f"[发生日期: {earliest.date()}]", f"[发生日期: {latest.date()}]",
    ]
    rel, = report["created"]
    episode, _ = parse_markdown_file(root / rel, rel, "episodic")
    assert episode.created_at == episode.updated_at == episode.extra_meta["event_time"] == earliest.isoformat()
    assert episode.extra_meta["source_kind"] == "backfill" and report["superseded"] == []
    current, _ = parse_markdown_file(path, card.rel_path, "projects")
    assert current.to_frontmatter() == {
        **card.to_frontmatter(),
        "source_refs": {storage_repo.sha256_text(old.body): [old.id]},
    }
    assert current.body.startswith(card.body + "\n\n## 历史补录") and old.body in current.body
    with open_db(cfg) as conn:
        assert get_document_row(conn, episode.id)["updated_at"] == earliest.isoformat()
        row = get_document_row(conn, card.id)
        assert row["updated_at"] == confirmed_at and row["summary"].startswith("> 当前现况：继续采用现行方案。")

    # 即便回溯证据本身晚于现况，底层也只补录，不把它升级成新现况。
    newer_historical = _NOW - timedelta(days=20)
    appended, _, _ = storage_repo.upsert_project_note_with_bytes(
        root, "alpha", "较晚的回溯", "另一段历史说明。", historical_at=newer_historical.isoformat(),
    )
    assert appended.to_frontmatter() == current.to_frontmatter()
    assert appended.body.startswith(current.body + "\n\n## 历史补录") and "另一段历史说明。" in appended.body


def test_backfill_processes_newest_days_first(memory_cfg: AppConfig) -> None:
    """历史回溯按发生日期从近到远倒序消化，且不跨天混批。"""
    cfg = memory_cfg
    older = _NOW - timedelta(days=40)
    newer = _NOW - timedelta(days=20)
    _historical_input(cfg, "older-day", older)
    _historical_input(cfg, "newer-day", newer)
    client = _BatchSourceClient([(_response(), 40), (_response(), 40)])
    report = run_dream(cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert report["status"] == "success" and len(client.calls) == 2
    first_events = [item["event"] for item in json.loads(client.calls[0][1])["fragments"]]
    second_events = [item["event"] for item in json.loads(client.calls[1][1])["fragments"]]
    assert first_events == [f"[发生日期: {newer.date()}]"]
    assert second_events == [f"[发生日期: {older.date()}]"]


@pytest.mark.parametrize("opt_out", [False, True], ids=["pending-budget-first", "explicit-opt-out"])
def test_v14_backfill_respects_budget_and_opt_out(memory_cfg: AppConfig, opt_out: bool) -> None:
    cfg = memory_cfg
    _, old = _historical_input(cfg, "historical", _NOW - timedelta(days=40))
    _, queued = write_inbox_note(cfg.memory_repo, "新消息", "先消化。", project="zeta")
    cfg.dream.max_tokens_per_run = 6_000
    client = _BatchSourceClient([(_response(project="zeta"), 5_900)])
    result = run_dream(cfg, skip_harvest=True, llm_client=client, now=_NOW, include_backfill=not opt_out)
    assert result["status"] == ("success" if opt_out else "partial")
    assert len(client.calls) == result["inbox_consumed"] == 1 and not queued.exists() and old.is_file()


def test_v151_prompt_extracts_redacted_user_utterances_with_original_context() -> None:
    secret = "fixture-only-utterance-secret"
    body, = chunk_turns([
        HarvestTurn("user", f"优先方案甲。password={secret}\r\n补充原话。"),
        HarvestTurn("assistant", "报告输出。\r\n```text\r\n用户：这是助手给出的示例。\r\n```"),
        HarvestTurn("user", "我否决方案乙。"),
    ])
    first = MemoryDocument("first", "inbox/pending/first.md", "inbox", "对话", body,
                           extra_meta={"event_time": "2030-06-11T17:00:00Z"})
    long = MemoryDocument("long", "inbox/pending/long.md", "inbox", "长消息",
                          "用户：" + "字" * 1000, created_at=_NOW.isoformat())
    prompt = json.loads(build_user_prompt("alpha", [first, long], []))
    first_turn, correction, excerpt = prompt["user_utterances"]
    assert first_turn == {"event": "[发生日期: 2030-06-12]", "fragment_id": "first",
                          "content": "优先方案甲。password=[REDACTED:SECRET] 补充原话。"}
    assert correction == dict(first_turn, content="我否决方案乙。")
    assert excerpt["fragment_id"] == "long" and excerpt["event"] == "[发生日期: 2030-06-15]"
    assert excerpt["content"] == "字" * 240 + "…" + "字" * 239
    assert "助手：报告输出。" in prompt["fragments"][0]["content"]
    assert "用户：这是助手给出的示例。" in prompt["fragments"][0]["content"]
    assert prompt["fragments"][1]["content"] == long.body
    assert secret not in str(prompt)
    assert "只能依据 user_utterances" in SYSTEM_PROMPT and "以用户实际表态为准" in SYSTEM_PROMPT


@pytest.mark.parametrize(("project", "sources", "has_guidance"), [
    ("wechat-work", ["wechat"], True),
    ("wechat-personal", ["codex", "wechat"], True),
    ("wechat-work", ["codex", "manual"], False),
])
def test_user_prompt_adds_guidance_only_for_batches_with_wechat(project, sources, has_guidance):
    peer_text = "[对方·样例同事] 我喜欢纸质验收单。"
    own_text = "我负责补交展台照片。"
    body, = chunk_turns([HarvestTurn("assistant", peer_text), HarvestTurn("user", own_text)])
    fragments = [MemoryDocument(f"chat-{index}", f"inbox/pending/chat-{index}.md", "inbox", "虚构对话", body,
                                project=project, source_agent=source, created_at=_NOW.isoformat())
                 for index, source in enumerate(sources)]
    prompt = json.loads(build_user_prompt(project, fragments, []))
    assert [row["content"] for row in prompt["user_utterances"]] == [own_text] * len(sources)
    assert all(peer_text in fragment["content"] for fragment in prompt["fragments"])
    assert ("wechat_guidance" in prompt) == has_guidance
    if has_guidance:
        guidance = prompt["wechat_guidance"]
        assert all(term in guidance for term in ("[对方·xxx]", "user_quotes", "summary", "core_proposals=[]", "discarded_ids"))


def test_core_proposal_prompt_asks_for_user_portraits_and_reserves_rules_for_boundaries() -> None:
    guidance = SYSTEM_PROMPT.split("core_proposals 只能依据", 1)[1].split("\n\n", 1)[0]
    assert "user_utterances" in guidance and "reason 写明原话依据" in guidance
    assert "profile.md 写真实角色、工作处境和长期目标" in guidance
    assert "preferences.md 写真实好恶、审美和协作体感" in guidance
    assert "decision_style.md 写思维方式、遇到矛盾时如何权衡，以及背后的真实目的" in guidance
    assert "人物侧写" in guidance and "为什么在乎" in guidance and "新场景自行判断" in guidance
    assert "禁止写操作守则或 SOP 指令句" in guidance
    assert "只有 rules.md 写清楚行为底线和授权红线" in guidance
    assert "跨多个项目复用、长期稳定的原则、习惯和边界" in guidance
    assert "多个独立场景的直接表态印证" in guidance
    assert "单一项目、某个工具的局部规范或一时的做法时，留在情景条目或项目卡" in guidance


def test_active_memory_prompt_count_cap_is_deterministic() -> None:
    catalog = [{"id": f"entry-{index:03d}", "title": "示例", "updated_at": _NOW.isoformat()}
               for index in range(160)]
    forward = build_user_prompt("alpha", [], catalog)
    assert forward == build_user_prompt("alpha", [], catalog[::-1])
    assert json.loads(forward)["active_memories"] == catalog[:60]


@pytest.mark.parametrize("project", ["", "alpha"])
def test_backfill_prompt_budget_stays_bounded_as_active_memories_grow(memory_cfg: AppConfig, project: str) -> None:
    cfg = memory_cfg
    init_memory_repo(cfg, init_git=False)
    core_paths = sorted((cfg.memory_repo / "core").glob("*.md"))
    assert len(core_paths) == 4
    for path in core_paths:
        core, _ = parse_markdown_file(path, f"core/{path.name}", "core")
        core.body = "甲" * 1_000
        _write_document(cfg, core)

    occurred = _NOW - timedelta(days=14)
    for index, chars in enumerate((2_300, 3_200)):
        doc_id = f"history-{index}"
        _write_document(cfg, MemoryDocument(
            doc_id, f"inbox/backfill/{doc_id}.md", "inbox", "储热验收", "电机联锁。" + "审" * chars,
            project=project, created_at=_NOW.isoformat(), extra_meta={"event_time": occurred.isoformat()},
        ))
    # 同时检验关键词、发生日（而非写入日）和无关条目的更新时间排序。
    for doc_id, title, age, scope in (
        ("related", "储热复核：电机联锁", 40, project),
        ("near-event", "阀门检修", 13, project),
        ("omitted", '旧版"标题\\' * 24, 40, project),
        ("other-scope", "储热验收电机联锁", 14, "beta"),
    ):
        updated = (_NOW - timedelta(days=age)).isoformat()
        _write_document(cfg, MemoryDocument(
            doc_id, f"episodic/{doc_id}.md", "episodic", title, "示例。",
            project=scope, created_at=updated, updated_at=updated,
        ))
    _write_doc(cfg, "inactive", age=40, project=project, status="superseded")
    for index in range(180):
        doc_id = f"catalog-{index:03d}"
        updated = (_NOW - timedelta(seconds=index)).isoformat()
        _write_document(cfg, MemoryDocument(
            doc_id, f"episodic/{doc_id}.md", "episodic", '无关"标题\\' * 18, "示例。",
            project=project, created_at=updated, updated_at=updated,
        ))
        if index == 154:
            baseline, = run_dream(cfg, skip_harvest=True, dry_run=True, now=_NOW)["preview"]

    preview, = run_dream(cfg, skip_harvest=True, dry_run=True, now=_NOW)["preview"]
    context = preview["prompt_summary"]["active_memories"]
    ids = [item["id"] for item in context]
    assert ids[:3] == ["related", "near-event", "catalog-000"]
    assert not {"omitted", "inactive", "other-scope"}.intersection(ids)
    context_bytes = len(json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    assert len(context) < 60 and 11_000 < context_bytes <= 12_000
    assert preview["estimated_prompt_tokens"] == baseline["estimated_prompt_tokens"] < 45_000
    assert preview["fragment_count"] == 2 and preview["fits_budget"] is True

    response = _response(project=project, supersedes=["omitted", "inactive", "other-scope", "near-event"])
    client = _BatchSourceClient([(response, 100)])
    report = run_dream(cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert (report["status"], report["inbox_consumed"]) == ("success", 2)
    assert report["superseded"] == []
    created, = report["created"]
    assert parse_markdown_file(cfg.memory_repo / created, created, "episodic")[0].supersedes == []
    omitted = cfg.memory_repo / "episodic/omitted.md"
    assert parse_markdown_file(omitted, "episodic/omitted.md", "episodic")[0].status == "active"
    system, user = client.calls[0]
    sent = json.loads(user)
    assert sent["active_memories"] == context
    assert llm_client.estimate_prompt_tokens(system, user) == preview["estimated_prompt_tokens"]
    assert set(sent["confirmed_core"]) == {path.name for path in core_paths}
    assert all(len(body) == CORE_SUMMARY_MAX_CHARS for body in sent["confirmed_core"].values())
    assert all(6_000 <= len(fragment["content"].encode("utf-8")) <= 10_000 for fragment in sent["fragments"])


def test_v151_unscoped_batches_cap_count_and_tokens(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    for index, chars in enumerate([100] * 7 + [6500] * 3 + [20_000]):
        key = f"mixed-{index:02d}"
        doc = MemoryDocument(key, f"inbox/pending/{key}.md", "inbox", "跨项目进展", "进" * chars,
                             created_at=_NOW.isoformat())
        _write_document(cfg, doc)
    preview = run_dream(cfg, skip_harvest=True, dry_run=True, now=_NOW)
    assert [(item["fragment_count"], item["fits_budget"]) for item in preview["preview"]] == [
        (6, True), (3, True), (1, True), (1, False),
    ]
    client = MockLLMClient([(dict(_response(), episodic_items=[], discarded_count=n), 100) for n in (6, 3, 1)])
    report = run_dream(cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert (report["status"], report["inbox_consumed"]) == ("partial", 10)
    assert [len(json.loads(user)["fragments"]) for _, user in client.calls] == [6, 3, 1]
    assert all(llm_client.estimate_prompt_tokens(system, user) <= 60_000 for system, user in client.calls)
    assert (cfg.memory_repo / "inbox/pending/mixed-10.md").is_file()


def test_workspace_root_inbox_labels_use_unscoped_batches(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    cfg.workspace_root = Path("C:/fixture/workspace-fixture")
    for index in range(7):
        doc_id = f"old-root-{index}"
        _write_document(cfg, MemoryDocument(doc_id, f"inbox/pending/{doc_id}.md", "inbox", "跨项目进展",
                                            "讨论了 alpha 架构。", project=" Workspace-Fixture ", created_at=_NOW.isoformat()))
    historical = MemoryDocument("history-root", "inbox/backfill/history-root.md", "inbox", "早期架构讨论",
                                "讨论了 alpha 的定位。", project="workspace-fixture",
                                created_at=(_NOW - timedelta(days=20)).isoformat())
    source = _write_document(cfg, historical)
    original = source.read_bytes()
    preview = run_dream(cfg, skip_harvest=True, dry_run=True, now=_NOW)
    assert [(batch["project"], batch["fragment_count"], batch["queue"]) for batch in preview["preview"]] == [
        ("", 6, "pending"), ("", 1, "pending"), ("", 1, "backfill"),
    ]
    work = _response(project="alpha")
    work["project_updates"] = [{"project": "alpha", "title": "架构边界", "content": "确认独立索引。"}]
    client = _BatchSourceClient([(work, 100), (_response(project="alpha"), 100), (_response(project="alpha"), 100)])
    report = run_dream(cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert (report["status"], report["inbox_consumed"]) == ("success", 8)
    assert report["updated"] == ["projects/alpha.md"]
    assert all(json.loads(user)["project"] == "" for _, user in client.calls)
    assert all(parse_markdown_file(cfg.memory_repo / rel, rel, "episodic")[0].project == "alpha"
               for rel in report["created"])
    processed_history = next(rel for rel in report["processed"] if Path(rel).name == source.name)
    assert (cfg.memory_repo / processed_history).read_bytes() == original


@pytest.mark.slow
def test_v151_unscoped_batch_records_identified_projects_without_cross_supersession(
    memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = memory_cfg
    repo = cfg.memory_repo
    init_memory_repo(cfg, init_git=False)
    write_inbox_note(repo, "跨项目记录", "用户：确认 alpha 的架构边界。")
    named = _write_doc(cfg, "other-project", age=1, project="alpha")
    unscoped = _write_doc(cfg, "general", age=1)
    base = _init_test_git(repo, monkeypatch)
    response = _response(project="alpha", supersedes=["other-project", "general"])
    response["project_updates"] = [
        {"project": "alpha", "title": "架构范围", "content": "索引独立。"},
        {"project": "beta", "title": "项目定位", "content": "新设只读控制台。"},
    ]
    client = _BatchSourceClient([(response, 50)])
    report = run_dream(cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert report["status"] == "success" and report["inbox_consumed"] == 1
    assert json.loads(client.calls[0][1])["active_memories"][0]["id"] == "general"
    rel, = report["created"]
    doc, _ = parse_markdown_file(repo / rel, rel, "episodic")
    assert doc.project == "alpha" and doc.supersedes == [] and report["superseded"] == []
    assert all(parse_markdown_file(path, f"episodic/{path.name}", "episodic")[0].status == "active"
               for path in (named, unscoped))
    assert report["updated"] == ["projects/alpha.md", "projects/beta.md"]
    assert report["git_commit_sha"] and git_ops.run_git(repo, "rev-parse", "HEAD^").stdout.strip() == base
    for card in report["updated"]:
        assert git_ops.run_git(repo, "show", f"HEAD:{card}").stdout.encode("utf-8") == (repo / card).read_bytes()


@pytest.mark.parametrize("bucket", ["pending", "backfill"])
def test_dream_uses_unscoped_batch_for_legacy_claude_directory_id(memory_cfg, bucket):
    # 保留旧碎片原样，做梦读取时不把自动生成的目录 ID 当作项目。
    opaque = "0123456789abcdef" * 2
    doc = MemoryDocument("legacy", f"inbox/{bucket}/legacy.md", "inbox", "跨项目进展",
                         "用户：确认 alpha 的架构范围。", project=opaque, source_agent="claude-code",
                         created_at=(_NOW - timedelta(days=20)).isoformat(),
                         extra_meta={"kind": "harvest_chunk" if bucket == "pending" else "backfill_chunk"})
    source = _write_document(memory_cfg, doc)
    original = source.read_bytes()
    response = _response(project="alpha")
    response["project_updates"] = [{"project": "alpha", "title": "架构范围", "content": "索引独立。"}]
    client = _BatchSourceClient([(response, 20)])
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert json.loads(client.calls[0][1])["project"] == ""
    assert (report["status"], report["inbox_consumed"]) == ("success", 1)
    assert report["updated"] == ["projects/alpha.md"]
    processed, = report["processed"]
    assert (memory_cfg.memory_repo / processed).read_bytes() == original


def test_named_batch_prompt_examples_leave_both_project_fields_empty():
    instructions, example = SYSTEM_PROMPT.rsplit("\n{", 1)
    named_rule = instructions.split("顶层 project 非空：", 1)[1].splitlines()[0]
    assert all(term in named_rule for term in (
        '""', "episodic_items", "project_updates", "子项目名", "客户名", "模块名", "title", "tags",
    ))
    sample = json.loads("{" + example)
    assert sample["episodic_items"][0]["project"] == sample["project_updates"][0]["project"] == ""


@pytest.mark.parametrize("target", ["", "Alpha  Lab", " Alpha  Lab "])
def test_dream_named_project_uses_authoritative_batch_scope(memory_cfg, target):
    _, pending = write_inbox_note(memory_cfg.memory_repo, "待整理", "确认项目架构。", project="Alpha  Lab")
    response = _response(project=target)
    response["project_updates"] = [{"project": target, "title": "架构范围", "content": "索引独立。"}]
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=_BatchSourceClient([(response, 20)]), now=_NOW)
    assert (report["status"], report["inbox_consumed"]) == ("success", 1)
    assert not pending.exists()
    episode, = report["created"]
    doc, _ = parse_markdown_file(memory_cfg.memory_repo / episode, episode, "episodic")
    assert doc.project == "Alpha  Lab"
    assert report["updated"] == ["projects/alpha-lab.md"]


@pytest.mark.parametrize("field", ["episodic_items", "project_updates"])
@pytest.mark.parametrize("scenario", ["different-raw", "prompt-placeholder", "stored-placeholder"])
def test_dream_rejects_project_scope_matches_created_by_redaction(memory_cfg, field, scenario):
    marker = "[REDACTED:API_KEY]"
    # 两个虚构凭据形状的标签可被同一个脱敏占位符覆盖，但不能因此获得相同归属。
    scoped = marker if scenario == "stored-placeholder" else "sk-" + "a" * 24
    other = "sk-" + "b" * 24 if scenario == "different-raw" else marker
    _, pending = write_inbox_note(memory_cfg.memory_repo, "待整理", "确认范围。", project=scoped)
    response = _response(project="")
    response[field] = [{"project": other, "title": "架构范围", "content": "索引独立。"}]
    client = MockLLMClient([(response, 20)])
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert json.loads(client.calls[0][1])["project"] == marker
    assert (report["status"], report["inbox_consumed"]) == ("failed", 0)
    assert pending.is_file() and report["created"] == report["updated"] == []
    assert "条目归属与当前项目不匹配" in report["error_message"]
    assert marker not in report["error_message"] and "sk-" not in report["error_message"]


def test_dream_updates_long_project_cards_without_sharing_the_legacy_prefix(memory_cfg):
    repo = memory_cfg.memory_repo
    prefix = "a" * 48
    _, old, _ = storage_repo.upsert_project_note_with_bytes(
        repo, prefix, "短名称原卡", "只属于短名称项目。", timestamp=_NOW.isoformat(),
    )
    assert old.relative_to(repo).as_posix() == f"projects/{prefix}.md"
    original = old.read_bytes()
    labels = (prefix + "-first", prefix + "-second")
    for label in labels:
        write_inbox_note(repo, "待整理", "确认范围。", project=label)

    class UpdatingClient(MockLLMClient):
        def complete(self, system_prompt, user_prompt):
            prompt = json.loads(user_prompt)
            project = prompt["project"]
            response = _response(project="")
            response["project_updates"] = [{"project": "", "title": "已确认", "content": f"范围：{project[-6:]}。"}]
            return _with_batch_sources(response, prompt)

    report = run_dream(memory_cfg, skip_harvest=True, llm_client=UpdatingClient([]), now=_NOW)
    assert (report["status"], report["inbox_consumed"]) == ("success", 2)
    assert old.read_bytes() == original
    relatives = {label: storage_repo.project_note_rel_path(repo, label) for label in labels}
    assert len(set(relatives.values())) == 2 and set(report["updated"]) == set(relatives.values())
    for label, rel in relatives.items():
        stem = Path(rel).stem
        assert stem.startswith(prefix + "-") and len(stem) > 48
        note, _ = parse_markdown_file(repo / rel, rel, "projects")
        assert note.project == label and f"范围：{label[-6:]}。" in note.body
    updated, path = upsert_project_note(repo, labels[0], "后续更新", "仍写回原卡。")
    assert path == repo / relatives[labels[0]] and updated.project == labels[0]
    assert storage_repo.project_note_rel_path(repo, " Existing Name ") == "projects/existing-name.md"


def test_unscoped_dream_keeps_distinct_long_projects_that_clean_to_the_same_short_slug(memory_cfg):
    repo = memory_cfg.memory_repo
    _, short, _ = storage_repo.upsert_project_note_with_bytes(
        repo, "field-card", "短名称原卡", "短项目独立留存。", timestamp=_NOW.isoformat(),
    )
    original = short.read_bytes()
    names = ["field" + " " * width + "card" for width in (50, 51)]
    write_inbox_note(repo, "两个项目", "分别确认两个项目的范围。")
    response = _response(project="")
    response["project_updates"] = [
        {"project": name, "title": f"范围 {number}", "content": f"独立范围 {number}。"}
        for number, name in enumerate(names)
    ]
    response["episodic_items"] = response["project_updates"]
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=_BatchSourceClient([(response, 20)]), now=_NOW)
    assert (report["status"], report["inbox_consumed"]) == ("success", 1)
    assert short.read_bytes() == original
    assert len(set(report["updated"])) == 2
    for number, name in enumerate(names):
        rel = storage_repo.project_note_rel_path(repo, name)
        assert rel in report["updated"]
        doc, _ = parse_markdown_file(repo / rel, rel, "projects")
        assert doc.project == name and f"独立范围 {number}。" in doc.body
    assert {parse_markdown_file(repo / rel, rel, "episodic")[0].project for rel in report["created"]} == set(names)


def test_long_project_refuses_to_overwrite_existing_card_with_mismatched_identity(memory_cfg):
    repo = memory_cfg.memory_repo
    name = "a" * 49 + "-first"
    rel = storage_repo.project_note_rel_path(repo, name)
    path = _write_document(memory_cfg, MemoryDocument("foreign", rel, "projects", "其他项目", "不得覆盖。",
                                                      project="a" * 49 + "-second"))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="项目卡.*归属"):
        upsert_project_note(repo, name, "不应写入", "测试内容。")
    assert path.read_bytes() == before


@pytest.mark.parametrize("bucket", ["pending", "backfill"])
@pytest.mark.parametrize("matching_card", [True, False])
def test_legacy_claude_directory_id_needs_matching_project_card_metadata(memory_cfg, bucket, matching_card):
    label = "0123456789abcdef" * 2
    _write_doc(memory_cfg, label, age=1, bucket="projects", project=label if matching_card else "other-project")
    fragment = MemoryDocument("legacy", f"inbox/{bucket}/legacy.md", "inbox", "旧碎片", "早期讨论。",
                              project=label, source_agent="claude-code", created_at=_NOW.isoformat(),
                              extra_meta={"kind": "harvest_chunk" if bucket == "pending" else "backfill_chunk"})
    source = _write_document(memory_cfg, fragment)
    preview = run_dream(memory_cfg, skip_harvest=True, dry_run=True, now=_NOW)
    assert [batch["project"] for batch in preview["preview"]] == [label if matching_card else ""]
    if matching_card:
        client = MockLLMClient([(_response(project="other-project"), 20)])
        report = run_dream(memory_cfg, skip_harvest=True, llm_client=client, now=_NOW)
        assert report["status"] == "failed" and source.is_file()


def test_dream_does_not_guess_legacy_scope_for_explicit_claude_note(memory_cfg):
    label = "0123456789abcdef" * 2
    _, pending = write_inbox_note(memory_cfg.memory_repo, "明确归属", "只处理当前项目。",
                                 project=label, source_agent="claude-code")
    client = MockLLMClient([(_response(project="unrelated"), 20)])
    report = run_dream(memory_cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert json.loads(client.calls[0][1])["project"] == label
    assert report["status"] == "failed" and pending.is_file()


@pytest.mark.parametrize(("project", "field", "target"), [
    ("alpha", "episodic_items", "beta"),
    ("alpha", "project_updates", "beta"),
    ("Alpha  Lab", "project_updates", "Alpha Lab"),
    ("general", "project_updates", "alpha"),
    ("0123456789abcdef" * 2, "project_updates", "alpha"),
    ("", "project_updates", " "),
])
def test_v151_rejects_wrong_named_scope_or_blank_project_update(
    memory_cfg: AppConfig, project: str, field: str, target: str,
) -> None:
    cfg = memory_cfg
    _, pending = write_inbox_note(cfg.memory_repo, "待整理", "保留源片段。", project=project)
    response = _response(project=project)
    if field == "episodic_items":
        response[field][0]["project"] = target
    else:
        response[field] = [{"project": target, "title": "架构范围", "content": "索引独立。"}]
    report = run_dream(cfg, skip_harvest=True, llm_client=MockLLMClient([(response, 10)]), now=_NOW)
    assert report["status"] == "failed" and report["inbox_consumed"] == 0 and pending.is_file()
    assert report["created"] == report["updated"] == []
    assert ("条目归属" if project else "project 字段无效") in report["error_message"]


@pytest.mark.slow
def test_v151_unscoped_batch_rolls_back_when_a_recognized_project_is_dirty(
    memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = memory_cfg
    repo = cfg.memory_repo
    init_memory_repo(cfg, init_git=False)
    _, pending = write_inbox_note(repo, "跨项目记录", "两项架构变化。")
    one = _write_doc(cfg, "alpha", bucket="projects", age=1, project="alpha")
    two = _write_doc(cfg, "beta", bucket="projects", age=1, project="beta")
    originals = (one.read_bytes(), two.read_bytes())
    before = _init_test_git(repo, monkeypatch)
    response = _response(project="alpha")
    response["project_updates"] = [{"project": name, "title": "高层变化", "content": "模型更新。"}
                                   for name in ("alpha", "beta")]

    class EditingClient(_BatchSourceClient):
        def complete(self, system_prompt, user_prompt):
            two.write_bytes(originals[1] + "人工草稿。\n".encode("utf-8"))
            return super().complete(system_prompt, user_prompt)

    report = run_dream(cfg, skip_harvest=True, llm_client=EditingClient([(response, 20)]), now=_NOW)
    assert report["status"] == "partial" and report["inbox_consumed"] == 0 and pending.is_file()
    assert report["git_commit_sha"] is None and report["changed_paths"] == []
    assert one.read_bytes() == originals[0] and two.read_bytes() != originals[1]
    assert git_ops.git_worktree_status(repo) == {"projects/beta.md": " M"}
    assert git_ops.run_git(repo, "rev-parse", "HEAD").stdout.strip() == before


@pytest.mark.parametrize("value", [False, 12, [], {}])
def test_v15_daily_summary_rejects_non_text(value) -> None:
    with pytest.raises(DreamSchemaError, match="daily_summary"):
        parse_dream_output(dict(_response(), daily_summary=value))


def test_v15_daily_summary_is_optional_and_can_be_the_only_product() -> None:
    assert parse_dream_output(_response())["daily_summary"] == ""
    assert parse_dream_output(dict(_response(), daily_summary=None))["daily_summary"] == ""
    payload = dict(_response(), episodic_items=[], discarded_count=0)
    secret = "fixture-only-daily-password"
    parsed = parse_dream_output(json.dumps(dict(payload, daily_summary=f"password={secret}\n" + "字" * 1500)))
    assert len(parsed["daily_summary"]) == 1500 and secret not in parsed["daily_summary"]
    assert "[REDACTED:SECRET]" in parsed["daily_summary"]
    with pytest.raises(DreamSchemaError, match="episodic_items"):
        parse_dream_output(dict(payload, daily_summary="进展。", episodic_items=[None]))
    with pytest.raises(DreamSchemaError):
        parse_dream_output(dict(payload, daily_summary="  "))
    valid = json.dumps(dict(payload, daily_summary="进展。"))
    for extra in (', "daily_summary": null}', ', "ignored": Infinity}'):
        with pytest.raises(DreamSchemaError):
            parse_dream_output(valid[:-1] + extra)


def test_v15_daily_digest_merges_projects_and_redacts(memory_cfg: AppConfig) -> None:
    repo = memory_cfg.memory_repo
    init_memory_repo(memory_cfg, init_git=False)
    assert (repo / "daily").is_dir()
    upsert = storage_repo.upsert_daily_digest_with_bytes
    day = "2030-06-15"
    first, path, _ = upsert(repo, day, "alpha", "首个项目进展。\r\n\r\n## 子主题\r\n细节。")
    upsert(repo, day, "beta password=fixture-only-project", "另一个项目进展。")
    upsert(repo, day, "", "未归属项目的工作。")
    addition = "回归通过。password=fixture-only-daily"
    merged, _, written = upsert(repo, day, "alpha", addition, source_agent="password=fixture-only-agent")
    assert upsert(repo, day, "alpha", addition)[2] == written
    assert path == repo / f"daily/{day}.md" and written == path.read_bytes()
    assert not written.startswith(b"\xef\xbb\xbf") and b"\r" not in written and written.endswith(b"\n")
    assert b"fixture-only-" not in written
    assert merged.id == first.id and merged.created_at == f"{day}T00:00:00+08:00"
    assert (merged.tier, merged.status, merged.salience, merged.tags) == ("warm", "active", 0.55, ["daily"])
    assert merged.body.count("## alpha\n") == 1 and merged.body.count("回归通过") == 1
    assert "### 子主题" in merged.body and "## 通用工作" in merged.body
    assert "## beta password=[REDACTED:SECRET]" in merged.body and "另一个项目进展。" in merged.body
    assert storage_repo.infer_bucket(merged.rel_path) == "daily"
    assert (path, merged.rel_path, "daily") in list(storage_repo.iter_indexable_files(repo))
    with pytest.raises(ValueError):
        upsert(repo, "../core/profile", "", "无效日期。")


def test_v15_daily_decay_observes_grace_and_can_receive_late_work(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    cfg.decay.lambda_rate = 0.2  # 使两份日志都低于归档线，以单独验证宽限期。
    now = _NOW.replace(hour=0, minute=0)
    assert cfg.decay.grace_days == 14
    old_day = (_NOW.date() - timedelta(days=14)).isoformat()
    new_day = (_NOW.date() - timedelta(days=13)).isoformat()
    upsert = storage_repo.upsert_daily_digest_with_bytes
    old, old_path, _ = upsert(cfg.memory_repo, old_day, "alpha", "此前交付的独有记录。")
    recent, recent_path, _ = upsert(cfg.memory_repo, new_day, "alpha", "仍在宽限期的工作。")
    archived, = run_decay(cfg, now=now)
    assert archived["id"] == old.id and not old_path.exists() and recent_path.is_file()
    assert not search_memories(cfg, "此前交付的独有记录")
    assert [hit.id for hit in search_memories(cfg, "此前交付的独有记录", only_archive=True)] == [old.id]
    late, _, _ = upsert(cfg.memory_repo, old_day, "alpha", "同日迟到的补录。")
    assert late.id != old.id
    sync_index(cfg, full_verify=True)
    with open_db(cfg) as conn:
        assert get_document_row(conn, old.id)["bucket"] == "archive"
        assert get_document_row(conn, late.id)["bucket"] == get_document_row(conn, recent.id)["bucket"] == "daily"


@pytest.mark.parametrize(("sources", "sizes"), [
    (["wechat"] * 9, [4, 4, 1]),
    (["codex"] * 9, [6, 3]),
    (["codex"] * 5 + ["wechat"] + ["codex"] * 3, [5, 1, 3]),
    (["wechat"] + ["codex"] * 8, [1, 6, 2]),
], ids=["wechat", "non-wechat", "wechat-enters", "wechat-already-present"])
def test_wechat_daily_batch_limit_for_persisted_fragments(memory_cfg, sources, sizes):
    for index, source in enumerate(sources):
        ref = f"chat-{index:02d}"
        _write_document(memory_cfg, MemoryDocument(
            ref, f"inbox/pending/{ref}.md", "inbox", "虚构展台进度", "原型进展。" * 600,
            project="wechat-work", source_agent=source, created_at=_NOW.isoformat(),
        ))
    report = run_dream(memory_cfg, skip_harvest=True, dry_run=True, now=_NOW)
    assert [batch["fragment_count"] for batch in report["preview"]] == sizes
    assert [row["id"] for batch in report["preview"] for row in batch["prompt_summary"]["fragments"]] == [
        f"chat-{index:02d}" for index in range(len(sources))
    ]


def test_wechat_daily_batch_limit_for_harvest_preview(memory_cfg):
    def harvest_preview(cfg, *, dry_run):
        return {"harvested_count": 5, "preview_chunks": [
            {"text": "虚构展台进度。", "project": "wechat-work", "source_agent": "wechat",
             "event_time": _NOW.isoformat()}
            for _ in range(5)
        ]}

    report = run_dream(memory_cfg, dry_run=True, harvest_fn=harvest_preview, now=_NOW)
    assert report["status"] == "dry_run"
    assert [batch["fragment_count"] for batch in report["preview"]] == [4, 1]


def test_v15_batches_use_large_same_day_context_and_cap_fragment_count(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    day = _NOW.date()
    for index in range(17):
        doc = MemoryDocument(f"batch-{index:02d}", f"inbox/pending/batch-{index:02d}.md", "inbox",
                             "当日工作", "进展" * 1_000, project="alpha", created_at=_NOW.isoformat())
        _write_document(cfg, doc)
    next_day = _NOW + timedelta(days=1)
    _write_document(cfg, MemoryDocument("next", "inbox/pending/next.md", "inbox", "次日工作", "新进展。",
                                        project="alpha", created_at=next_day.isoformat()))
    responses = [dict(_response(), episodic_items=[], daily_summary=f"整合第 {n} 批工作。") for n in range(4)]
    client = _BatchSourceClient([(response, 100) for response in responses])
    report = run_dream(cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert (report["status"], report["inbox_consumed"], report["created"]) == ("success", 18, [])
    lengths = [len(json.loads(user)["fragments"]) for _, user in client.calls]
    assert lengths == [6, 6, 5, 1]
    assert 32_768 < llm_client.estimate_prompt_tokens(*client.calls[0]) <= 120_000
    first, _, _, later = report["daily"]
    assert (first, later) == (f"daily/{day}.md", f"daily/{next_day.date()}.md")
    first_doc, _ = parse_markdown_file(cfg.memory_repo / first, first, "daily")
    other_doc, _ = parse_markdown_file(cfg.memory_repo / later, later, "daily")
    assert first_doc.body == "## alpha\n\n整合第 0 批工作。\n\n整合第 1 批工作。\n\n整合第 2 批工作。"
    assert other_doc.body == "## alpha\n\n整合第 3 批工作。"
    assert "## 每日日志（2）" in (cfg.memory_repo / report["report_path"]).read_text(encoding="utf-8")


@pytest.mark.parametrize("error", ["network", "schema"])
@pytest.mark.parametrize("completed", [False, True], ids=["first-batch", "tail-batch"])
@pytest.mark.slow
def test_v15_model_failure_snapshots_only_completed_batches(
    memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch, error: str, completed: bool,
) -> None:
    cfg = memory_cfg
    repo = cfg.memory_repo
    init_memory_repo(cfg, init_git=False)
    finished = write_inbox_note(repo, "首批", "已经验收。", project="alpha") if completed else None
    pending, pending_path = write_inbox_note(repo, "失败批", "必须保留。", project="beta")
    original = pending_path.read_bytes()
    baseline = _init_test_git(repo, monkeypatch)
    responses = []
    if completed:
        responses.append((dict(_response(), episodic_items=[], daily_summary="第一批交付验收。",
                               summary_source_ids=[finished[0].id]), 50))
    if error == "schema":
        responses.append((dict(_response(project="beta"), daily_summary=[]), 30))
    client = MockLLMClient(responses)
    report = run_dream(cfg, skip_harvest=True, llm_client=client, now=_NOW)
    assert (report["status"], report["inbox_consumed"]) == (("partial", 1) if completed else ("failed", 0))
    assert pending_path.read_bytes() == original
    assert ("模型调用失败" if error == "network" else "daily_summary") in report["error_message"]
    assert (repo / report["report_path"]).is_file()
    with open_db(cfg) as conn:
        assert get_document_row(conn, pending.id)["bucket"] == "inbox"
    if finished is None:
        assert report["git_commit_sha"] is None and report["daily"] == []
        assert git_ops.run_git(repo, "rev-parse", "HEAD").stdout.strip() == baseline
        return
    _, finished_path = finished
    assert not finished_path.exists() and report["git_commit_sha"]
    daily, = report["daily"]
    assert daily in report["changed_paths"] and pending.rel_path not in report["changed_paths"]
    assert git_ops.run_git(repo, "rev-parse", "HEAD^").stdout.strip() == baseline
    assert git_ops.run_git(repo, "show", f"HEAD:{daily}").stdout.encode("utf-8") == (repo / daily).read_bytes()
    assert git_ops.run_git(repo, "show", f"HEAD:{pending.rel_path}").stdout.encode("utf-8") == original
    assert not git_ops.git_worktree_status(repo)


def test_v14_structured_proposals_approve_reject_and_count(memory_cfg: AppConfig) -> None:
    """审批只合入指定核心文件，拒绝不改核心，解析与计数保持一致。"""
    cfg = memory_cfg
    repo = cfg.memory_repo
    init_memory_repo(cfg, init_git=False)
    target = repo / "core/preferences.md"
    original, _ = parse_markdown_file(target, "core/preferences.md", "core")
    original.updated_at = "2020-01-01T00:00:00+08:00"
    original.extra_meta = {"custom_scope": "测试元数据"}
    _write_document(cfg, original)
    proposal_file = append_core_proposal(repo, "交付方式", "草稿条目。", reason="多次确认交付形式。")
    assert append_core_proposal(repo, "测试拒绝", "不合入此建议。", target_file="rules.md") == proposal_file
    approval, rejection = list_pending_proposals(repo)
    assert count_pending_proposals(repo) == 2
    assert approval["proposal_id"] != rejection["proposal_id"] and approval["proposal_id"].startswith("prop_")
    assert approval.keys() == {
        "proposal_id", "rel_path", "target_file", "mode", "title", "reason", "suggested_markdown", "created_at", "status",
        "source_agent",
    }
    assert approval["source_agent"] == rejection["source_agent"] == "unknown"
    assert approval["mode"] == rejection["mode"] == "append"
    assert (approval["target_file"], approval["reason"], approval["suggested_markdown"], approval["status"]) == (
        "preferences.md", "多次确认交付形式。", "草稿条目。", "pending",
    )
    result = resolve_core_proposal(repo, approval["proposal_id"], "approve", "先交付可核查的短报告。")
    assert result["status"] == "approved" and result["target_path"] == "core/preferences.md"
    assert result["proposal_path"] == approval["rel_path"] and result["proposal_id"] == approval["proposal_id"]
    updated, _ = parse_markdown_file(target, original.rel_path, "core")
    assert updated.body == original.body + "\n\n- 先交付可核查的短报告。"
    assert updated.updated_at != original.updated_at
    assert {key: value for key, value in updated.to_frontmatter().items() if key != "updated_at"} == {
        key: value for key, value in original.to_frontmatter().items() if key != "updated_at"
    }
    before_reject = _snapshot(repo / "core")
    assert resolve_core_proposal(repo, rejection["proposal_id"], "reject")["status"] == "rejected"
    assert list_pending_proposals(repo) == [] and count_pending_proposals(repo) == 0
    assert _snapshot(repo / "core") == before_reject
    with pytest.raises(ValueError, match="已处理"):
        resolve_core_proposal(repo, approval["proposal_id"], "approve")


def test_v14_legacy_proposal_id_and_target_validation(memory_cfg: AppConfig) -> None:
    repo = memory_cfg.memory_repo
    path = repo / "proposals/2025-02-02-core-proposal.md"
    atomic_write_text(path, """# 旧提案

## 提案：更早的决策偏好

- **提出时间**：2025-02-02T00:00:00+08:00
- **来源客户端**：dream
- **标签**：无
- **审批状态**：`pending`（请人工审阅）

### 建议内容

**目标文件**：`core/decision_style.md`

**提出理由**：重复出现。

旧建议正文。
""")
    legacy, = list_pending_proposals(repo)
    assert legacy["proposal_id"].startswith("prop_legacy_")
    assert (legacy["target_file"], legacy["reason"], legacy["suggested_markdown"]) == (
        "decision_style.md", "重复出现。", "旧建议正文。",
    )
    append_core_proposal(repo, "其他建议", "其他正文。")
    assert list_pending_proposals(repo)[0]["proposal_id"] == legacy["proposal_id"]
    assert resolve_core_proposal(repo, legacy["proposal_id"], "approve")["target_path"] == "core/decision_style.md"
    assert "- 旧建议正文。" in (repo / "core/decision_style.md").read_text(encoding="utf-8")

    proposal, = list_pending_proposals(repo)
    modern_path = repo / proposal["rel_path"]
    atomic_write_text(modern_path, modern_path.read_text(encoding="utf-8").replace("`preferences.md`\n", "`../unsafe.md`\n"))
    with pytest.raises(ValueError, match="白名单"):
        resolve_core_proposal(repo, proposal["proposal_id"], "approve")
    assert not (repo / "unsafe.md").exists() and list_pending_proposals(repo)[0]["status"] == "pending"


@pytest.mark.parametrize("edit", [False, True], ids=["stored-suggestion", "edited-content"])
def test_v14_b04_legacy_proposal_list_and_approval_redact_secrets(memory_cfg: AppConfig, edit: bool) -> None:
    """旧手工提案和审批编辑均不能将可识别凭据带入核心或索引。"""
    cfg = memory_cfg
    root = cfg.memory_repo
    title_key = "sk-" + "a" * 24
    reason_key = "sk-" + "b" * 24
    body_key = "sk-" + "c" * 24
    edited_key = "sk-" + "d" * 24
    path = root / "proposals/2025-02-02-core-proposal.md"
    raw = atomic_write_text(path, f"""# 旧提案

## 提案：交付规范 {title_key}

- **提出时间**：2025-02-02T00:00:00+08:00
- **来源客户端**：dream
- **标签**：无
- **审批状态**：`pending`（请人工审阅）

### 建议内容

**目标文件**：`core/preferences.md`

**提出理由**：多次确认 {reason_key}

旧建议保留检查项。示例 {body_key}
""")
    proposal, = list_pending_proposals(root)
    assert proposal["title"] == "交付规范 [REDACTED:API_KEY]"
    assert proposal["reason"] == "多次确认 [REDACTED:API_KEY]"
    assert proposal["suggested_markdown"] == "旧建议保留检查项。示例 [REDACTED:API_KEY]"
    assert path.read_bytes() == raw
    edited = (f"以编辑版为准。示例 {edited_key}",) if edit else ()
    outcome = resolve_core_proposal(root, proposal["proposal_id"], "approve", *edited)
    assert outcome["status"] == "approved" and not list_pending_proposals(root)
    expected = "以编辑版为准。示例" if edit else "旧建议保留检查项。示例"
    core = (root / outcome["target_path"]).read_text(encoding="utf-8")
    assert f"- {expected} [REDACTED:API_KEY]" in core
    for key in (title_key, reason_key, body_key, edited_key):
        assert key not in core
    sync_index(cfg)
    with open_db(cfg) as conn:
        indexed = get_document_row(conn, "core/preferences.md")["body"]
        assert f"{expected} [REDACTED:API_KEY]" in indexed
        assert not any(key in indexed for key in (title_key, reason_key, body_key, edited_key))


def test_dream_wait_lock_waits_for_release_and_cli_exits_nonzero_on_locked(memory_cfg: AppConfig) -> None:
    """遇锁等待可在收割释放后无缝接力；超时仍被锁时 dream CLI 返回非 0、harvest CLI 仍返回 0。"""
    import threading

    from personal_memory.cli import main

    cfg = memory_cfg
    ready = threading.Event()
    release = threading.Event()

    def hold_lock() -> None:
        with DreamLock(cfg.memory_repo, purpose="harvest"):
            ready.set()
            release.wait(timeout=5)

    holder = threading.Thread(target=hold_lock, daemon=True)
    holder.start()
    assert ready.wait(timeout=3)
    try:
        assert run_dream(cfg, skip_harvest=True, skip_llm=True, wait_lock_seconds=0.05)["status"] == "locked"
        assert main(["--repo", str(cfg.memory_repo), "dream", "--skip-harvest", "--skip-llm"]) == 1
        assert main(["--repo", str(cfg.memory_repo), "harvest", "--dry-run"]) == 0
        threading.Timer(0.25, release.set).start()
        report = run_dream(cfg, skip_harvest=True, skip_llm=True, wait_lock_seconds=3.0)
        assert report["status"] == "success"
    finally:
        release.set()
        holder.join(timeout=3)


def test_backfill_days_per_run_processes_one_calendar_day_at_a_time(memory_cfg: AppConfig) -> None:
    """配置或参数指定按单日倒序回溯时，每轮只消化最新 1 整天，不跨天抢啃。"""
    cfg = memory_cfg
    cfg.dream.backfill_days_per_run = 1
    _historical_input(cfg, "inb_day_1129", datetime(2026, 11, 29, 10, 0, tzinfo=CHINA_TZ))
    _historical_input(cfg, "inb_day_1128", datetime(2026, 11, 28, 10, 0, tzinfo=CHINA_TZ))
    first_seen: list[str] = []

    class _Recorder:
        tokens_used = 0

        def complete(self, system: str, user: str) -> str:
            payload = json.loads(user)
            first_seen.extend(item["event"] for item in payload["fragments"])
            self.tokens_used += 100
            return json.dumps(_with_batch_sources(_response(), payload), ensure_ascii=False)

    r1 = run_dream(cfg, skip_harvest=True, llm_client=_Recorder())
    assert r1["status"] == "success" and r1["inbox_consumed"] == 1
    assert first_seen == ["[发生日期: 2026-11-29]"]
    assert len(list((cfg.memory_repo / "inbox/backfill").glob("*.md"))) == 1

    second_seen: list[str] = []

    class _Recorder2:
        tokens_used = 0

        def complete(self, system: str, user: str) -> str:
            payload = json.loads(user)
            second_seen.extend(item["event"] for item in payload["fragments"])
            self.tokens_used += 100
            return json.dumps(_with_batch_sources(_response(), payload), ensure_ascii=False)

    r2 = run_dream(cfg, skip_harvest=True, llm_client=_Recorder2())
    assert r2["status"] == "success" and r2["inbox_consumed"] == 1
    assert second_seen == ["[发生日期: 2026-11-28]"]
    assert not list((cfg.memory_repo / "inbox/backfill").glob("*.md"))


def test_user_utterances_strips_codex_system_context_noise() -> None:
    """Codex 历史日志中的 <environment_context> 等系统块不得占用用户原话名额。"""
    body, = chunk_turns([
        HarvestTurn("user", "<environment_context>\n<current_date>2026-09-04</current_date>\n</environment_context>"),
        HarvestTurn("user", "<permissions instructions>auto</permissions instructions>风格别太油腻"),
        HarvestTurn("assistant", "收到。"),
        HarvestTurn("user", "<environment_context>未闭合的被截断尾块"),
    ])
    doc = MemoryDocument(
        id="inb_codex_noise", rel_path="inbox/backfill/demo.md", bucket="inbox",
        title="Codex 历史", body=body, created_at="2026-09-04T10:00:00+08:00",
    )
    payload = json.loads(build_user_prompt("demo", [doc], []))
    assert [item["content"] for item in payload["user_utterances"]] == ["风格别太油腻"]
