"""用临时真实数据仓验收周梦的输入、替代关系与防污染边界。"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from http.client import HTTPResponse
from io import BytesIO
from pathlib import Path

import pytest

from personal_memory import cli
from personal_memory.config import AppConfig
from personal_memory.dream import DreamLock, MockLLMClient, run_dream
from personal_memory.dream.llm_client import DeepSeekClient, estimate_prompt_tokens
from personal_memory.dream.monthly import run_monthly_dream
from personal_memory.dream.weekly import run_weekly_dream
from personal_memory.index import get_document_row, open_db
from personal_memory.models import CHINA_TZ
from personal_memory.storage.git_ops import ensure_git_repo, git_worktree_status, run_git
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file, serialize_document
from personal_memory.storage.repo import (
    append_core_proposal, init_memory_repo, list_pending_proposals, upsert_daily_digest_with_bytes, upsert_project_note,
    write_episodic_note_with_bytes, write_inbox_note,
)
from personal_memory.ui.server import read_doc, read_relations

_NOW = datetime(2030, 6, 15, 12, tzinfo=CHINA_TZ)
_NARRATIVE = (
    "本周最明显的变化是把原先分散的现场验证收成一个能反复跑通的流程。周初，朝阳项目还在比较两种接入方式，"
    "第一种实现快，但离开网络时无法使用。周中试过离线环境之后，原本看似不重要的网络风险成了主要约束。"
    "团队随后把关键路径留在本地，联网只负责晚一点同步，最终保住了使用者当场完成工作的能力。"
    "这个变化也让早先几个相似的项目记录显出同一个来源：有的记现场限制，有的记实现取舍，真正的结论需要把两边放在一起读。"
    "周末回看，大家已经知道什么可以交付，什么还要等更多现场反馈。另一条线仍有几个没有形成共识的问题，尤其是不同现场的维护责任。"
    "下周最值得追踪的是这套取舍在第二个实施点能不能成立，以及维护交接后哪些边界真的需要写进项目卡。"
    "已有数据能支持现在的小规模方向，后续经验还会影响更大范围的决定。持续跟踪这些结果比把一周里每一次调试都记下来有用。"
)


def _overview(**fields: object) -> dict:
    return {"weekly_narrative": _NARRATIVE, "project_merges": [], "project_updates": [], "core_proposals": [], **fields}


@pytest.fixture
def weekly_fixture(tmp_path: Path) -> tuple[AppConfig, list[str], list[Path], list[str]]:
    cfg = AppConfig(memory_repo=tmp_path / "memory", workspace_root=tmp_path)
    cfg.dream.enabled = True
    init_memory_repo(cfg, init_git=False)
    repo = cfg.memory_repo
    ids, paths, logs = [], [], []
    for offset in (6, 4, 1):
        moment = _NOW - timedelta(days=offset)
        doc, path, _ = write_episodic_note_with_bytes(
            repo, f"第 {offset} 天的旧卡", "同一项现场交付的演进。", project="alpha", timestamp=moment.isoformat(),
        )
        daily, _, _ = upsert_daily_digest_with_bytes(repo, moment.date().isoformat(), "alpha", "工作环节与现场边界。")
        ids.append(doc.id)
        paths.append(path)
        logs.append(daily.id)
    upsert_project_note(repo, "alpha", "朝阳主项目", "项目覆盖离线交付。")
    upsert_project_note(repo, "alpha-alias", "朝阳分身", "这里补充现场没有外网。")
    return cfg, ids, paths, logs


def _episode(ids: list[str]) -> dict:
    return {"merged_episodic": [{"title": "固定离线交付边界", "content": "由依赖外网走向本地完成，原因是现场断网。",
                                "supersedes_ids": ids}]}


@pytest.mark.slow
def test_weekly_merges_projects_and_episodes_and_only_proposes_core(weekly_fixture) -> None:
    cfg, ids, paths, logs = weekly_fixture
    repo = cfg.memory_repo
    ensure_git_repo(repo)
    run_git(repo, "add", "--", ".gitattributes", ".gitignore", "config.toml", "protocols", "core", "daily", "episodic", "projects")
    run_git(repo, "commit", "-m", "周梦测试基线")
    atomic_write_text(repo / "inbox/backfill/untouched.md", "其他任务尚未处理。")
    core_before = {p.name: p.read_bytes() for p in (repo / "core").glob("*.md")}
    client = MockLLMClient([
        (_episode(ids[:2]), 55),
        (_overview(
            project_merges=[{"primary_id": "proj_alpha", "secondary_ids": ["proj_alpha-alias"], "title": "统一现场项目",
                             "content": "统一为离线交付，现场没有外网。", "reason": "交付地点和目标相同。"}],
            project_updates=[{"project_id": "proj_alpha", "title": "现场验证通过", "content": "已验证断网下能正常交付。"}],
            core_proposals=[{"target_file": "profile.md", "title": "长期处在交付现场", "reason": "多日都要兼顾现场和方案。",
                             "suggested_markdown": "用户常在现场条件和方案设计之间往返，承担跨环节交付。", "evidence_ids": logs[:2]}],
        ), 88),
    ])
    report = run_weekly_dream(cfg, now=_NOW, llm_client=client)

    assert report["status"] == "success", report
    assert report["tokens_used"] == 143 and report["model_calls"] == 2 and report["git_commit_sha"]
    assert len(report["episodic_merges"]) == len(report["project_merges"]) == len(report["core_proposals"]) == 1
    new_ref = report["episodic_merges"][0]["path"]
    new, _ = parse_markdown_file(repo / new_ref, new_ref, "episodic")
    assert new.supersedes == ids[:2]
    for index, path in enumerate(paths):
        doc, _ = parse_markdown_file(path, path.relative_to(repo).as_posix(), "episodic")
        assert doc.status == ("superseded" if index < 2 else "active")
        if index < 2:
            assert doc.extra_meta["superseded_by"] == new.id and doc.body == "同一项现场交付的演进。"
    secondary, _ = parse_markdown_file(repo / "projects/alpha-alias.md", "projects/alpha-alias.md", "projects")
    assert secondary.status == "superseded" and secondary.extra_meta["superseded_by"] == "proj_alpha"
    with open_db(cfg) as conn:
        assert get_document_row(conn, ids[0])["status"] == "superseded"
        assert get_document_row(conn, "proj_alpha-alias")["status"] == "superseded"
        assert "已验证断网下能正常交付" in get_document_row(conn, "proj_alpha")["body"]
    assert core_before == {p.name: p.read_bytes() for p in (repo / "core").glob("*.md")}
    proposal, = list_pending_proposals(repo)
    assert proposal["target_file"] == "profile.md" and all(ref in proposal["reason"] for ref in logs[:2])
    report_path = repo / report["report_path"]
    assert report_path.name == "2030-06-15-weekly-dream-report.md" and _NARRATIVE in report_path.read_text(encoding="utf-8")
    assert git_worktree_status(repo) == {"inbox/backfill/untouched.md": "??"}
    names = run_git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", "-z", "HEAD").stdout
    assert set(names.rstrip("\0").split("\0")) == set(report["changed_paths"])
    panorama = json.loads(client.calls[1][1])
    assert len(panorama["daily"]) == 3 and len(panorama["projects"]) == 2 and len(panorama["confirmed_core"]) == 4
    assert new.id in {row["id"] for row in panorama["episodic"]}

    # 下一次夜梦按别名写入时，应沿主卡指针更新，次卡保持已替代。
    source, _ = write_inbox_note(repo, "朝阳别名的后续", "新的交付边界。", project="alpha-alias")
    nightly = MockLLMClient([({"episodic_items": [], "daily_summary": "", "project_updates": [
        {"project": "alpha-alias", "title": "补充测试", "content": "离线范围扩展到第二个现场。", "source_ids": [source.id]},
    ], "discarded_count": 0, "core_proposals": []}, 40)])
    result = run_dream(cfg, now=_NOW, skip_harvest=True, include_backfill=False, llm_client=nightly)
    assert result["status"] == "success" and result["updated"] == ["projects/alpha.md"], result
    assert "第二个现场" in (repo / "projects/alpha.md").read_text(encoding="utf-8")
    assert parse_markdown_file(repo / "projects/alpha-alias.md", "projects/alpha-alias.md", "projects")[0].status == "superseded"


def test_weekly_blocks_later_requests_after_truncated_http_200_without_length(weekly_fixture, monkeypatch):
    from personal_memory.dream import llm_client

    cfg, _, episode_paths, _ = weekly_fixture
    cfg.dream.base_url = "http://127.0.0.1/v1"
    cfg.dream.api_key_file = cfg.memory_repo.parent / "fixture-key"
    monkeypatch.delenv(cfg.dream.api_key_env, raising=False)
    cfg.dream.max_tokens_per_run = 90_000
    attempts, waits = [], []
    before = [path.read_bytes() for path in episode_paths]

    class Opener:
        def open(self, request, timeout):
            attempts.append(json.loads(request.data))
            body = b'{"usage":{"total_tokens":' if len(attempts) == 1 else json.dumps({
                "usage": {"total_tokens": 80_000},
                "choices": [{"message": {"content": json.dumps(_overview())}}],
            }).encode()
            wire = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n" + body
            response = HTTPResponse(type("Socket", (), {"makefile": lambda self, *args: BytesIO(wire)})())
            response.begin()
            return response

    monkeypatch.setattr(llm_client, "build_opener", lambda *args: Opener())
    client = llm_client.DeepSeekClient(cfg, sleep_fn=waits.append)
    report = run_weekly_dream(cfg, now=_NOW, llm_client=client)
    assert len(attempts) == 1 and not waits
    first = attempts[0]
    reserved = first["max_tokens"] + llm_client.estimate_prompt_tokens(*(msg["content"] for msg in first["messages"]))
    assert report["status"] == "failed" and report["tokens_used"] == client.tokens_used == reserved < 90_000
    assert any("停止本轮" in issue for issue in report["issues"])
    assert [path.read_bytes() for path in episode_paths] == before
    with pytest.raises(llm_client.TokenBudgetExceeded):
        client.complete("范围", "不得发送。")
    assert len(attempts) == 1


@pytest.mark.parametrize(("run_dream_period", "period"), [
    (run_weekly_dream, "weekly"),
    (run_monthly_dream, "monthly"),
], ids=["weekly", "monthly"])
def test_periodic_dream_skips_episodes_to_preserve_overview_budget(weekly_fixture, monkeypatch, run_dream_period, period):
    cfg, _, episode_paths, _ = weekly_fixture
    cfg.dream.api_key_file = cfg.memory_repo.parent / "fixture-key"
    monkeypatch.delenv(cfg.dream.api_key_env, raising=False)
    preview = run_dream_period(cfg, now=_NOW, dry_run=True)["preview"]
    batch, = preview["episodic_batches"]
    # 两项输入之外只够一个满额输出。若先发情景请求，全景只剩输入额度。
    cfg.dream.max_tokens_per_run = batch["input_tokens"] + preview["overview_input_tokens"] + 16_384
    before = [path.read_bytes() for path in episode_paths]
    requests = []

    def transport(request, timeout):
        payload = json.loads(request.data)
        system, user = (message["content"] for message in payload["messages"])
        is_overview = "daily" in json.loads(user)
        requests.append((is_overview, payload["max_tokens"]))
        if is_overview:
            content = {f"{period}_narrative": _NARRATIVE, "project_merges": [], "project_updates": [], "core_proposals": []}
        else:
            content = {"merged_episodic": []}
        return json.dumps({
            "usage": {"total_tokens": estimate_prompt_tokens(system, user) + payload["max_tokens"]},
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}],
        }).encode("utf-8")

    client = DeepSeekClient(cfg, transport=transport)
    report = run_dream_period(cfg, now=_NOW, llm_client=client)

    assert requests == [(True, 16_384)], report["issues"]
    assert report["status"] == "partial", report
    assert report["model_calls"] == 1 and not report["episodic_merges"]
    assert any("已保留全景整理的模型预算" in issue for issue in report["issues"])
    report_path = cfg.memory_repo / report["report_path"]
    assert report_path.name == f"2030-06-15-{period}-dream-report.md"
    assert _NARRATIVE in report_path.read_text(encoding="utf-8")
    assert [path.read_bytes() for path in episode_paths] == before


def test_daily_updates_main_card_through_weekly_long_alias_chain(memory_cfg):
    repo = memory_cfg.memory_repo
    first_name = "fixture-" + "a" * 48 + "-first"
    second_name = "fixture-" + "a" * 48 + "-second"
    first, first_path = upsert_project_note(repo, first_name, "第一别名", "同一交付的第一份背景。")
    second, second_path = upsert_project_note(repo, second_name, "第二别名", "同一交付的第二份背景。")
    main, main_path = upsert_project_note(repo, "fixture-main", "最终主卡", "同一交付的主记录。")

    second_week = _NOW + timedelta(days=7)
    for primary, alias, now in ((second, first, _NOW), (main, second, second_week)):
        weekly = MockLLMClient([(_overview(project_merges=[{
            "primary_id": primary.id, "secondary_ids": [alias.id], "title": "合并背景",
            "content": "同一交付使用统一主卡。", "reason": "交付地点和目标相同。",
        }]), 25)])
        result = run_weekly_dream(memory_cfg, now=now, llm_client=weekly)
        assert result["status"] == "success" and len(result["project_merges"]) == 1, result

    aliases_before = [path.read_bytes() for path in (first_path, second_path)]
    source, pending = write_inbox_note(repo, "别名后续工作", "把范围扩展到第二现场。", project=first_name)
    nightly = MockLLMClient([({"episodic_items": [], "daily_summary": "", "project_updates": [
        {"project": first_name, "title": "范围更新", "content": "验收范围含第二现场。", "source_ids": [source.id]},
    ], "discarded_count": 0, "core_proposals": []}, 40)])
    result = run_dream(memory_cfg, now=second_week, skip_harvest=True, llm_client=nightly)
    assert (result["status"], result["inbox_consumed"], result["updated"]) == ("success", 1, [main.rel_path]), result
    assert not pending.exists()
    updated, _ = parse_markdown_file(main_path, main.rel_path, "projects")
    assert (updated.id, updated.project) == (main.id, main.project) and "验收范围含第二现场" in updated.body
    assert [path.read_bytes() for path in (first_path, second_path)] == aliases_before


def test_long_project_rejects_redirect_without_target_merge_record(memory_cfg):
    repo = memory_cfg.memory_repo
    name = "fixture-" + "a" * 48 + "-alias"
    source, source_path = upsert_project_note(repo, name, "长别名", "独立项目。")
    target, target_path = upsert_project_note(repo, "fixture-other", "另一项目", "不得覆盖。")
    source.status = "superseded"
    source.extra_meta.update(superseded_by=target.id, superseded_by_path=target.rel_path)
    atomic_write_text(source_path, serialize_document(source))
    before = target_path.read_bytes()
    with pytest.raises(ValueError, match="主卡.*关系"):
        upsert_project_note(repo, name, "不应写入", "这两个项目没有合并记录。")
    assert target_path.read_bytes() == before


def test_weekly_links_only_to_existing_ids_in_episode_batch(weekly_fixture):
    cfg, ids, paths, daily_ids = weekly_fixture
    response = _episode(ids[:2])
    response["merged_episodic"][0].update(related_ids=[ids[0], ids[2], daily_ids[0], "虚构编号"], tags=["offline"])

    class RemovingClient(MockLLMClient):
        def complete(self, system_prompt, user_prompt):
            if "merged_episodic" in system_prompt:
                paths[2].unlink()
            return super().complete(system_prompt, user_prompt)

    report = run_weekly_dream(cfg, now=_NOW, llm_client=RemovingClient([(response, 20), (_overview(), 50)]))
    assert report["status"] == "success", report
    rel = report["episodic_merges"][0]["path"]
    merged, _ = parse_markdown_file(cfg.memory_repo / rel, rel, "episodic")
    assert merged.related_ids == [ids[0]]
    assert "offline" in merged.tags


@pytest.mark.parametrize(("deadline", "expected"), [
    ("2030-06-20", "2030-06-20"), ("2030-02-29", ""), ("2030-06-20T22:00:00Z", ""), ([], ""),
])
def test_weekly_validates_deadline_and_exposes_merged_chain(weekly_fixture, deadline, expected: str) -> None:
    cfg, ids, _, _ = weekly_fixture
    response = _episode(ids[:2])
    response["merged_episodic"][0]["valid_until"] = deadline
    client = MockLLMClient([(response, 20), (_overview(), 50)])
    report = run_weekly_dream(cfg, now=_NOW, llm_client=client)
    new_id = report["episodic_merges"][0]["new_id"]
    assert report["status"] == "success"
    assert '"valid_until":""' in client.calls[0][0] and "长期教训" in client.calls[0][0]
    replacement = read_doc(cfg, new_id)["doc"]
    assert replacement["valid_until"] == expected
    assert [row["id"] for row in replacement["relations"]["supersedes"]] == ids[:2]
    for old_id in ids[:2]:
        old, = read_doc(cfg, old_id)["doc"]["relations"]["superseded_by"]
        assert old["id"] == new_id
    edges = read_relations(cfg, "alpha")["edges"]
    assert {(edge["source"], edge["target"], edge["type"]) for edge in edges} == {
        (new_id, old_id, "supersedes") for old_id in ids[:2]
    }


@pytest.mark.parametrize("proposed", [None, "2030-02-29", "2031-01-01"])
def test_weekly_does_not_extend_temporary_sources(weekly_fixture, proposed):
    cfg, ids, paths, _ = weekly_fixture
    for path in paths[:2]:
        doc, _ = parse_markdown_file(path, path.relative_to(cfg.memory_repo).as_posix(), "episodic")
        doc.valid_until = "2030-06-20"
        atomic_write_text(path, serialize_document(doc))
    response = _episode(ids[:2])
    if proposed is not None:
        response["merged_episodic"][0]["valid_until"] = proposed
    report = run_weekly_dream(cfg, now=_NOW, llm_client=MockLLMClient([(response, 20), (_overview(), 50)]))
    assert report["status"] == "success", report
    merged, = report["episodic_merges"]
    path = merged["path"]
    assert parse_markdown_file(cfg.memory_repo / path, path, "episodic")[0].valid_until == "2030-06-20"


def test_weekly_keeps_sources_with_different_deadlines_separate(weekly_fixture):
    cfg, ids, paths, _ = weekly_fixture
    for path, deadline in zip(paths[:2], ("2030-06-20", "2030-07-01"), strict=True):
        doc, _ = parse_markdown_file(path, path.relative_to(cfg.memory_repo).as_posix(), "episodic")
        doc.valid_until = deadline
        atomic_write_text(path, serialize_document(doc))
    before = [path.read_bytes() for path in paths]
    report = run_weekly_dream(cfg, now=_NOW, llm_client=MockLLMClient([(_episode(ids[:2]), 20), (_overview(), 50)]))
    assert report["status"] == "partial" and not report["episodic_merges"]
    assert [path.read_bytes() for path in paths] == before


@pytest.mark.parametrize("case", ["single", "duplicate", "unknown", "other-project", "same-day"])
def test_weekly_rejects_invalid_episode_sources(weekly_fixture, case: str) -> None:
    cfg, ids, paths, _ = weekly_fixture
    repo = cfg.memory_repo
    if case == "same-day":
        doc, path, _ = write_episodic_note_with_bytes(repo, "同日旧卡", "同一天。", project="alpha",
                                                     timestamp=(_NOW - timedelta(days=6)).isoformat())
        refs = [ids[0], doc.id]
        paths.append(path)
    elif case == "other-project":
        doc, path, _ = write_episodic_note_with_bytes(repo, "他项目旧卡", "概念相似。", project="beta",
                                                     timestamp=(_NOW - timedelta(days=6)).isoformat())
        refs = [ids[0], doc.id]
        paths.append(path)
    else:
        refs = {"single": ids[:1], "duplicate": [ids[0]] * 2, "unknown": [ids[0], "unknown"]}[case]
    before = {path: path.read_bytes() for path in paths}
    client = MockLLMClient([(_episode(refs), 20), (_overview(), 50)])
    report = run_weekly_dream(cfg, now=_NOW, llm_client=client)
    assert report["status"] == "partial" and not report["episodic_merges"], report
    assert {path: path.read_bytes() for path in (repo / "episodic").glob("*.md")} == before


def test_weekly_rejects_non_evidenced_duplicate_or_instruction_core(weekly_fixture) -> None:
    cfg, _, _, logs = weekly_fixture
    repo = cfg.memory_repo
    existing = parse_markdown_file(repo / "core/profile.md", "core/profile.md", "core")[0].body
    base = {"target_file": "profile.md", "title": "待校验提案", "reason": "概括变化。", "evidence_ids": logs[:2]}
    response = _overview(core_proposals=[
        {**base, "suggested_markdown": "请先执行预检查。"},
        {**base, "suggested_markdown": "这是新的人物描述。", "evidence_ids": [logs[0], "unknown"]},
        {**base, "suggested_markdown": existing},
    ])
    client = MockLLMClient([({"merged_episodic": []}, 10), (response, 30)])
    result = run_weekly_dream(cfg, now=_NOW, llm_client=client)
    assert result["status"] == "partial" and len(result["issues"]) == 3, result
    assert list_pending_proposals(repo) == []
    assert not list((repo / "proposals").glob("*.md"))


def test_weekly_compacts_only_core_without_new_append(weekly_fixture) -> None:
    cfg, _, _, logs = weekly_fixture
    repo = cfg.memory_repo
    for filename in ("profile.md", "rules.md"):
        target = f"core/{filename}"
        doc, _ = parse_markdown_file(repo / target, target, "core")
        doc.body = "- 现场测试使用虚构数据。\n" * 80
        atomic_write_text(repo / target, serialize_document(doc))
    overview = _overview(core_proposals=[{
        "target_file": "profile.md", "title": "常驻现场", "reason": "多日都在现场与方案之间往返。",
        "suggested_markdown": "用户经常兼顾现场与方案设计。", "evidence_ids": logs[:2],
    }])
    compacted = {"title": "整理规则", "reason": "合并重复条目。",
                 "compacted_markdown": "- 测试使用虚构数据。", "removed_notes": []}
    client = MockLLMClient([({"merged_episodic": []}, 10), (overview, 30), (compacted, 20)])

    result = run_weekly_dream(cfg, now=_NOW, llm_client=client)

    assert result["status"] == "success" and result["issues"] == [], result
    assert result["model_calls"] == 3
    assert [row["target_file"] for row in result["core_proposals"]] == ["profile.md"]
    assert [row["target_file"] for row in result["core_compactions"]] == ["rules.md"]
    assert {(row["target_file"], row["mode"]) for row in list_pending_proposals(repo)} == {
        ("profile.md", "append"), ("rules.md", "rewrite"),
    }


def test_weekly_dry_run_zero_writes_and_no_model(weekly_fixture) -> None:
    cfg, _, _, _ = weekly_fixture
    repo = cfg.memory_repo
    for filename in ("profile.md", "rules.md"):
        target = f"core/{filename}"
        doc, _ = parse_markdown_file(repo / target, target, "core")
        doc.body = "- 现场测试使用虚构数据。\n" * 80
        atomic_write_text(repo / target, serialize_document(doc))
    append_core_proposal(repo, "待审补充", "保留离线样本。", target_file="profile.md")
    before = {p.relative_to(repo): (p.stat().st_mtime_ns, p.read_bytes()) for p in repo.rglob("*") if p.is_file()}
    client = MockLLMClient([])
    result = run_weekly_dream(cfg, now=_NOW, days=8, dry_run=True, llm_client=client)
    assert result["status"] == "dry_run" and not client.calls
    assert (result["window_start"], result["window_end"]) == ("2030-06-07", "2030-06-14")
    assert result["preview"]["episodic_batches"][0]["count"] == 3
    assert result["preview"]["core_compaction_candidates"] == 1
    assert {p.relative_to(repo): (p.stat().st_mtime_ns, p.read_bytes()) for p in repo.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("run_dream_period", [run_weekly_dream, run_monthly_dream])
def test_periodic_dream_preview_excludes_compaction_when_todays_proposal_is_dirty(weekly_fixture, run_dream_period):
    cfg, _, _, _ = weekly_fixture
    repo = cfg.memory_repo
    target = "core/rules.md"
    doc, _ = parse_markdown_file(repo / target, target, "core")
    doc.body = "- 现场测试使用虚构数据。\n" * 80
    atomic_write_text(repo / target, serialize_document(doc))
    ensure_git_repo(repo)
    run_git(repo, "add", "--", target)
    atomic_write_text(repo / "proposals/2030-06-14-core-proposal.md", "# 其他日期的未提交笔记\n")
    client = MockLLMClient([])
    baseline = run_dream_period(cfg, now=_NOW, dry_run=True, llm_client=client)
    assert baseline["preview"]["core_compaction_candidates"] == 1

    rel = f"proposals/{_NOW.date()}-core-proposal.md"
    proposal = repo / rel
    original = atomic_write_text(proposal, "# 当天未提交的人工笔记\n")
    assert git_worktree_status(repo)[rel] == "??"
    index_before = (repo / ".git/index").read_bytes()

    result = run_dream_period(cfg, now=_NOW, dry_run=True, llm_client=client)

    assert result["status"] == "dry_run" and result["report_path"] is None and not client.calls
    assert result["preview"]["core_compaction_candidates"] == 0
    assert proposal.read_bytes() == original
    assert (repo / ".git/index").read_bytes() == index_before


def test_weekly_checks_lock_and_cli_defaults(weekly_fixture, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from personal_memory.dream import weekly

    cfg, _, _, _ = weekly_fixture
    with DreamLock(cfg.memory_repo):
        assert run_weekly_dream(cfg, dry_run=True)["status"] == "locked"
        assert run_weekly_dream(cfg, wait_lock_seconds=0.01)["status"] == "locked"
    calls = []

    def run(config, **options):
        calls.append((config.memory_repo, options))
        return {"status": "dry_run"}

    monkeypatch.setattr(weekly, "run_weekly_dream", run)
    assert cli.main(["--repo", str(cfg.memory_repo), "weekly-dream", "--dry-run", "--json"]) == 0
    assert calls == [(cfg.memory_repo, {"days": 7, "dry_run": True, "wait_lock_seconds": 0})]
    assert json.loads(capsys.readouterr().out) == {"status": "dry_run"}


def test_weekly_rolls_back_when_source_is_edited_during_model_call(weekly_fixture) -> None:
    cfg, ids, paths, _ = weekly_fixture
    old = paths[1]
    before = old.read_text(encoding="utf-8")

    class EditingClient(MockLLMClient):
        def complete(self, system_prompt, user_prompt):
            response = super().complete(system_prompt, user_prompt)
            if len(self.calls) == 2:
                atomic_write_text(old, before + "\n并发手改。\n")
            return response

    result = run_weekly_dream(cfg, now=_NOW, llm_client=EditingClient([(_episode(ids[:2]), 20), (_overview(), 40)]))
    assert result["status"] == "failed", result
    assert set((cfg.memory_repo / "episodic").glob("*.md")) == set(paths)
    assert old.read_text(encoding="utf-8").endswith("并发手改。\n")
    assert parse_markdown_file(paths[0], paths[0].relative_to(cfg.memory_repo).as_posix(), "episodic")[0].status == "active"
    with open_db(cfg) as conn:
        assert conn.execute("SELECT count(*) FROM documents").fetchone()[0] == 0
