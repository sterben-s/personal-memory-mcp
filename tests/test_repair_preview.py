"""Exercise the public CLI with only fictional Markdown in temporary repositories."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from personal_memory.cli import main
from personal_memory.harvest.base import HarvestTurn, chunk_turns


ANCHOR = "必须保留双向校验完成后的蓝色纸鹤编号"
COMPLETION = "，验收以后再把纸鹤交给值班员。"
SOURCE = "inb_20260101_00112233"
CARD = "mem_20260101_112233"


def _markdown(repo, path, body, **metadata):
    file = repo / path
    file.parent.mkdir(parents=True, exist_ok=True)
    header = yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False)
    file.write_text(f"---\n{header}---\n\n{body}\n", encoding="utf-8")
    return file


def _card(repo, card_id=CARD, *, tail=ANCHOR, length=400, path=None, **metadata):
    return _markdown(
        repo, path or f"episodic/{card_id}.md", "摘要。" * ((length - len(tail)) // 3)
        + "摘" * ((length - len(tail)) % 3) + tail,
        **{"id": card_id, "title": "标题也应隐藏", "status": "active", "source_agent": "dream", **metadata},
    )


def _source(repo, body, source_id=SOURCE, *, path=None, **metadata):
    return _markdown(
        repo, path or f"inbox/processed/2026-01/{source_id}.md", body,
        **{"id": source_id, "kind": "harvest_chunk", "source_agent": "codex", **metadata},
    )


def _report(repo, capsys, *args):
    code = main(["--repo", str(repo), "repair-preview", "--json", *args])
    streams = capsys.readouterr()
    assert code == 0, streams.err
    assert streams.err == ""
    return json.loads(streams.out)


def _snapshot(repo):
    return {p.relative_to(repo).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns) if p.is_file() else None
            for p in repo.rglob("*")}


def test_candidates_are_active_daily_dream_cards_with_old_lengths(tmp_path, capsys):
    _card(tmp_path, length=399, tail="用户强调" + ANCHOR)
    plain = "mem_20260101_001122"
    _card(tmp_path, plain)
    _card(tmp_path, "mem_20260101_112234", length=398)
    _card(tmp_path, "mem_20260101_112235", length=401)
    _card(tmp_path, "mem_20260101_112236", tail="「句子完整。」")
    _card(tmp_path, "mem_20260101_112237", status="superseded")
    _card(tmp_path, "mem_20260101_112238", status="archived")
    _card(tmp_path, "mem_20260101_112239", source_agent="weekly-dream")
    _card(tmp_path, "mem_20260101_112240", source_agent="manual")
    _card(tmp_path, "mem_20260101_112241", path="archive/archived.md")
    _card(tmp_path, "mem_20260101_112242", tail="强调" + "前" * 40)
    _card(tmp_path, "mem_20260101_112243", tail="Why " + ANCHOR, valid_until="2099-01-01")
    _card(tmp_path, "mem_20260101_112244", valid_until="2000-01-01")
    bad_source = tmp_path / "inbox/processed/invalid.md"
    bad_source.parent.mkdir(parents=True)
    bad_source.write_bytes(b"\xff")

    report = _report(tmp_path, capsys)

    assert report["candidate_count"] == 4
    assert report["priority_count"] == 2
    rows = report["candidates"]
    assert [(row["card_id"], row["body_chars"]) for row in rows] == [
        (CARD, 399), ("mem_20260101_112243", 400), (plain, 400), ("mem_20260101_112242", 400),
    ]
    assert rows[0]["priority_terms"] == ["用户", "强调"]
    assert rows[1]["priority_terms"] == ["Why"]
    assert rows[3]["priority_terms"] == []
    assert all(row["reason"] == "comparison_not_requested" for row in rows)
    assert report["unreadable_sources"] == 0
    assert ANCHOR not in str(report)
    assert "标题也应隐藏" not in str(report)


def test_declared_source_takes_precedence_and_requires_opt_in_for_text(tmp_path, capsys):
    _card(tmp_path, source_ids=[SOURCE])
    _source(tmp_path, "用户：" + ANCHOR + COMPLETION)
    _source(tmp_path, "用户：" + ANCHOR + "，另一份无关原片。", "inb_20260101_00112234")

    row = _report(tmp_path, capsys, "--compare")["candidates"][0]

    assert row["status"] == "evidence_found"
    assert row["method"] == "source_ids"
    assert row["source"]["id"] == SOURCE
    assert row["source"]["line"] == 7
    assert row["source"]["overlap_chars"] >= 16
    assert "snippet" not in row
    assert COMPLETION not in str(row)

    selected = _report(tmp_path, capsys, "--show", CARD)["candidates"][0]
    assert ANCHOR + COMPLETION in selected["snippet"]
    assert len(selected["snippet"]) <= 60
    assert selected["suggestion"]


@pytest.mark.parametrize(("role", "fence"), [("assistant", "```"), ("user", "~~~")])
def test_exact_match_skips_role_prefixed_fence_and_reads_real_reply(tmp_path, capsys, role, fence):
    _card(tmp_path, source_ids=[SOURCE])
    body, = chunk_turns([
        HarvestTurn("user", "保留真实开场。"),
        HarvestTurn("assistant", f"虚构对话示例。\n\n用户：{ANCHOR}，只是示例。"),
        HarvestTurn(role, f"{fence}text\n\n用户：{ANCHOR}，仍是示例。"),
        HarvestTurn("user", ANCHOR + COMPLETION),
    ])
    source = _source(tmp_path, body)
    row = _report(tmp_path, capsys, "--show", CARD)["candidates"][0]
    assert row["status"] == "evidence_found"
    assert row["snippet"] == ANCHOR + COMPLETION
    assert source.read_text(encoding="utf-8").splitlines()[row["source"]["line"] - 1] == "用户：" + ANCHOR + COMPLETION


@pytest.mark.parametrize("declared", [False, True])
def test_unmarked_assistant_example_cannot_supply_exact_evidence(tmp_path, capsys, declared):
    _card(tmp_path, **({"source_ids": [SOURCE]} if declared else {}))
    _source(tmp_path, f"用户：先数木匣。\n\n助手：虚构对话示例。\n\n用户：{ANCHOR}{COMPLETION}")

    row = _report(tmp_path, capsys, "--show", CARD)["candidates"][0]
    assert row["status"] == "pending_review"
    assert "source" not in row and "suggestion" not in row


@pytest.mark.parametrize(("tail", "original"), [
    ("[REDACTED:API_KEY]", "[REDACTED:API_KEY]"),
    ("[REDACTED:GITHUB_TOKEN]仍要复核", "[REDACTED:GITHUB_TOKEN]仍要复核"),
    ("ED:GITHUB_TOKEN]仍要复核", "[REDACTED:GITHUB_TOKEN]仍要复核"),
    ("[REDACTED:PRIVATE_KEY", "[REDACTED:PRIVATE_KEY 应留待核对"),
])
def test_redaction_marker_cannot_supply_exact_evidence(tmp_path, capsys, tail, original):
    _card(tmp_path, tail=tail, source_ids=[SOURCE])
    _source(tmp_path, f"用户：{original}{COMPLETION}")

    row = _report(tmp_path, capsys, "--show", CARD)["candidates"][0]
    assert (row["status"], row["reason"]) == ("pending_review", "no_reliable_overlap")
    assert "source" not in row and "suggestion" not in row


@pytest.mark.parametrize("declared", [False, True])
@pytest.mark.parametrize(("agent", "from_path", "status", "reason"), [
    ("claude-code", False, "pending_review", "no_reliable_overlap"),
    ("claude-code", True, "pending_review", "source_project_conflict"),
    ("codex", False, "pending_review", "source_project_conflict"),
])
def test_old_claude_directory_label_can_only_offer_manual_clue(
    tmp_path, capsys, declared, agent, from_path, status, reason,
):
    _card(tmp_path, project="虚构项目", **({"source_ids": [SOURCE]} if declared else {}))
    _source(tmp_path, f"用户：{ANCHOR}{COMPLETION}", source_agent=agent,
            project=" " + "1234567890abcdef" * 2 + " ", project_from_path=from_path)

    row = _report(tmp_path, capsys, "--show", CARD)["candidates"][0]
    assert (row["status"], row["reason"]) == (status, reason if declared else "no_reliable_overlap")
    assert "source" not in row and "suggestion" not in row
    if agent == "claude-code" and not from_path:
        clue, = row["manual_review"]["clues"]
        assert clue["id"] == SOURCE and ANCHOR + COMPLETION in clue["snippet"]
    else:
        assert "manual_review" not in row


def test_path_confirmed_claude_project_can_supply_exact_evidence(tmp_path, capsys):
    project = "1234567890abcdef" * 2
    _card(tmp_path, project=project, source_ids=[SOURCE])
    _source(tmp_path, f"用户：{ANCHOR}{COMPLETION}", source_agent="claude-code",
            project=project, project_from_path=True, kind="backfill_chunk")

    row = _report(tmp_path, capsys, "--compare")["candidates"][0]
    assert (row["status"], row["reason"]) == ("evidence_found", "unique_user_overlap")


@pytest.mark.parametrize('declared', [True, False])
def test_uncertain_second_continuation_blocks_unique_evidence(tmp_path, capsys, declared):
    _card(tmp_path, **({'source_ids': [SOURCE]} if declared else {}))
    _source(tmp_path, f'用户：{ANCHOR}{COMPLETION}\n\n助手：供参考。\n\n用户：{ANCHOR}，请撤回。')
    row = _report(tmp_path, capsys, '--show', CARD)['candidates'][0]
    assert (row['status'], row['reason']) == ('pending_review', 'ambiguous_overlap')
    assert 'source' not in row and 'suggestion' not in row
    assert row['manual_review']['ambiguous']
    assert len(row['manual_review']['clues']) == 2


def test_legacy_fallback_matches_unique_specific_user_tail(tmp_path, capsys):
    _card(tmp_path, project="虚构项目")
    _source(tmp_path, "用户：" + ANCHOR + COMPLETION)
    _source(tmp_path, "助手：" + ANCHOR + "，这只是设想。", "inb_20260101_00112234")
    _source(tmp_path, "用户：" + ANCHOR + COMPLETION, "inb_20260101_00112235", project="别的项目")

    row = _report(tmp_path, capsys, "--compare")["candidates"][0]

    assert row["status"] == "evidence_found"
    assert row["method"] == "specific_overlap"
    assert row["source"]["id"] == SOURCE


@pytest.mark.parametrize(
    ("scenario", "reason"),
    [
        ("missing", "source_missing"),
        ("duplicate_id", "duplicate_source_id"),
        ("assistant_only", "no_explicit_user_line"),
        ("unrelated", "no_reliable_overlap"),
        ("ambiguous", "ambiguous_overlap"),
        ("repeat_in_line", "ambiguous_overlap"),
        ("no_continuation", "no_continuation"),
        ("generic", "no_reliable_overlap"),
        ("malformed_ids", "invalid_source_ids"),
        ("conflicting_project", "source_project_conflict"),
    ],
)
def test_uncertain_cases_stay_pending(tmp_path, capsys, scenario, reason):
    fallback = scenario in {"ambiguous", "repeat_in_line", "generic"}
    metadata = {} if fallback else {"source_ids": [SOURCE]}
    tail = "待确认" * 12 if scenario == "generic" else ANCHOR
    if scenario == "malformed_ids":
        metadata["source_ids"] = "../../outside.md"
    if scenario == "conflicting_project":
        metadata["project"] = "虚构项目"
    _card(tmp_path, tail=tail, **metadata)

    user_line = "用户：" + tail + COMPLETION
    if scenario == "missing":
        _source(tmp_path, user_line, "inb_20260101_00112234")
        _source(tmp_path, user_line, path="inbox/pending/not-processed.md")
    elif scenario == "assistant_only":
        _source(tmp_path, f"助手：{tail}{COMPLETION}\n用户：{tail}{COMPLETION}\n\n"
                f"```text\n\n用户：{tail}{COMPLETION}\n\n```\n\n> 用户：{tail}{COMPLETION}")
    elif scenario == "unrelated":
        _source(tmp_path, "用户：先清点这一箱虚构蓝色小球。")
    elif scenario == "no_continuation":
        _source(tmp_path, "用户：" + tail)
    elif scenario == "repeat_in_line":
        _source(tmp_path, user_line + tail + "，重复出现。")
    else:
        _source(tmp_path, user_line, project="其他项目" if scenario == "conflicting_project" else "")
        if scenario in {"duplicate_id", "ambiguous"}:
            _source(tmp_path, "用户：" + tail + "，交给另一名值班员。",
                    SOURCE if scenario == "duplicate_id" else "inb_20260101_00112234", path="inbox/processed/other.md")

    row = _report(tmp_path, capsys, "--show", CARD)["candidates"][0]

    assert row["status"] == "pending_review"
    assert row["reason"] == reason
    assert "snippet" not in row
    assert "suggestion" not in row


def test_show_keeps_other_cards_private_and_redacts_before_clipping(tmp_path, capsys):
    other = "mem_20260101_112234"
    _card(tmp_path, source_ids=[SOURCE])
    _card(tmp_path, other, source_ids=[SOURCE])
    secret = "sk-fictitious01234567890"
    email = "fictional-person@example.test"
    _source(tmp_path, f"用户：{ANCHOR}，交还纸鹤。{secret} {email}")

    rows = _report(tmp_path, capsys, "--compare", "--show", CARD)["candidates"]

    assert [row["card_id"] for row in rows if "snippet" in row] == [CARD]
    snippet = rows[0]["snippet"]
    assert len(snippet) <= 60
    assert "交还纸鹤" in snippet
    assert "sk-fictitious" not in snippet
    assert "fictional-person" not in snippet
    assert "脱敏" in snippet or "REDACTED" in snippet

    assert main(["--repo", str(tmp_path), "repair-preview", "--show", CARD]) == 0
    streams = capsys.readouterr()
    assert streams.err == ""
    assert "断句候选 2 张" in streams.out
    assert streams.out.count("脱敏片段") == 1
    assert "尚未比对原片" in streams.out
    assert "sk-fictitious" not in streams.out


def test_duplicate_card_id_is_pending_even_if_only_one_is_a_candidate(tmp_path, capsys):
    _card(tmp_path, source_ids=[SOURCE])
    _card(tmp_path, length=398, path="episodic/other.md")
    _source(tmp_path, "用户：" + ANCHOR + COMPLETION)

    row = _report(tmp_path, capsys, "--compare")["candidates"][0]

    assert row["status"] == "pending_review"
    assert row["reason"] == "duplicate_card_id"


def test_unreadable_source_prevents_legacy_match_from_claiming_uniqueness(tmp_path, capsys):
    _card(tmp_path)
    file = _source(tmp_path, "用户：" + ANCHOR + COMPLETION)
    file.with_name("unreadable.md").write_bytes(b"\xff")

    report = _report(tmp_path, capsys, "--compare")

    assert report["unreadable_sources"] == 1
    assert report["candidates"][0]["reason"] == "source_scan_incomplete"


def test_hard_linked_source_is_not_read(tmp_path, capsys):
    repo = tmp_path / "repo"
    _card(repo, source_ids=[SOURCE])
    original = _source(tmp_path / "outside", "用户：" + ANCHOR + COMPLETION)
    linked = repo / "inbox/processed/linked.md"
    linked.parent.mkdir(parents=True)
    linked.hardlink_to(original)

    assert _report(repo, capsys, "--compare")["candidates"][0]["reason"] == "source_missing"


def test_linked_inbox_ancestor_and_episodic_subdirectory_are_not_traversed(tmp_path, capsys):
    repo = tmp_path / "repo"
    outside = tmp_path / "outside"
    _card(repo, source_ids=[SOURCE])
    _card(outside, "mem_20260101_000000")
    _source(outside, "用户：" + ANCHOR + COMPLETION)
    for link, target in ((repo / "inbox", outside / "inbox"),
                         (repo / "episodic/linked", outside / "episodic")):
        if os.name == "nt":
            result = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(target)],
                                    cwd=tmp_path, capture_output=True, timeout=15)
            assert result.returncode == 0, result.stderr
        else:
            link.symlink_to(target, target_is_directory=True)

    report = _report(repo, capsys, "--compare")

    assert report["candidate_count"] == 1
    assert report["candidates"][0]["reason"] == "source_missing"
    assert main(["--repo", str(repo / "episodic/linked"), "repair-preview"]) == 1
    assert str(outside) not in capsys.readouterr().err


def test_symbolic_linked_source_is_not_read(tmp_path, capsys):
    repo = tmp_path / "repo"
    outside = tmp_path / "outside"
    _card(repo, source_ids=[SOURCE])
    target = _source(outside, "用户：" + ANCHOR + COMPLETION)
    linked_source = repo / "inbox/processed/linked.md"
    linked_source.parent.mkdir(parents=True)
    try:
        linked_source.symlink_to(target)
        (repo / "episodic/linked-folder").symlink_to(outside / "episodic", target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Symbolic links require Windows Developer Mode or administrator privilege")
        raise
    _card(outside, "mem_20260101_000000")

    report = _report(repo, capsys, "--compare")

    assert report["candidate_count"] == 1
    assert report["candidates"][0]["reason"] == "source_missing"
    assert main(["--repo", str(repo / "episodic/linked-folder"), "repair-preview"]) == 1
    assert str(outside) not in capsys.readouterr().err


def test_cli_in_subprocess_reads_only_markdown_and_preserves_snapshot(tmp_path):
    repo = tmp_path / "isolated"
    _card(repo, source_ids=[SOURCE])
    _source(repo, "用户：" + ANCHOR + COMPLETION)
    (repo / "config.toml").write_text("invalid toml [[[", encoding="utf-8")
    (repo / ".git").mkdir()
    (repo / ".git/index").write_bytes(b"fictional index")
    (repo / "memory.sqlite3").write_bytes(b"fictional database")
    before = _snapshot(repo)
    env = {**os.environ, "PERSONAL_MEMORY_REPO": str(tmp_path / "forbidden"), "PYTHONIOENCODING": "utf-8"}
    source = Path(__file__).resolve().parents[1] / "src"
    env["PYTHONPATH"] = str(source)

    result = subprocess.run(
        [sys.executable, "-B", "-m", "personal_memory.cli", "--repo", str(repo),
         "repair-preview", "--compare", "--json"],
        cwd=tmp_path, env=env, capture_output=True, encoding="utf-8", timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert json.loads(result.stdout)["candidates"][0]["status"] == "evidence_found"
    assert ANCHOR not in result.stdout
    assert _snapshot(repo) == before
    assert not (tmp_path / "forbidden").exists()


def test_unknown_show_selector_is_not_echoed(tmp_path, capsys):
    _card(tmp_path)
    code = main(["--repo", str(tmp_path), "repair-preview", "--show", "fictional-private-selection"])
    streams = capsys.readouterr()
    assert code == 1
    assert "fictional-private-selection" not in streams.err + streams.out


CLUE_PHRASE = "盘点紫檀柜台底部的铜铃清单"
PARAPHRASED_TAIL = f"{CLUE_PHRASE}。其余盘点顺序留待下次再逐项核实"


def test_manual_clues_locate_paraphrase_with_opt_in_redacted_excerpt(tmp_path, capsys):
    _card(tmp_path, tail=PARAPHRASED_TAIL, project="虚构项目")
    _source(tmp_path, f"用户：明天安排{CLUE_PHRASE}，先找木匣。sk-fictitious01234567890")

    scanned = _report(tmp_path, capsys)["candidates"][0]
    assert "manual_review" not in scanned
    row = _report(tmp_path, capsys, "--compare")["candidates"][0]
    assert (row["status"], row["reason"]) == ("pending_review", "no_reliable_overlap")
    assert "source" not in row and "suggestion" not in row
    manual = row["manual_review"]
    assert manual["notice"] == "只供人工核对，不可据此自动补写"
    assert manual["ambiguous"] is False
    assert [(clue["id"], clue["line"]) for clue in manual["clues"]] == [(SOURCE, 7)]
    assert CLUE_PHRASE not in str(row)
    assert "snippet" not in manual["clues"][0]

    shown = _report(tmp_path, capsys, "--show", CARD)["candidates"][0]
    snippet = shown["manual_review"]["clues"][0]["snippet"]
    assert CLUE_PHRASE in snippet and "先找木匣" in snippet
    assert len(snippet) <= 60
    assert "sk-fictitious" not in snippet
    assert "REDACTED" in snippet or "脱敏" in snippet


def test_manual_clues_cap_ambiguous_locations_and_exclude_duplicate_and_invalid_sources(tmp_path, capsys):
    _card(tmp_path, tail=PARAPHRASED_TAIL, project="虚构项目")
    _source(tmp_path, f"用户：先{CLUE_PHRASE}")
    _source(tmp_path, "助手：另一个同号文件。", path="inbox/processed/duplicate.md")
    _source(tmp_path, f"用户：先{CLUE_PHRASE}", "invalid/path")
    _source(tmp_path, f"用户：先{CLUE_PHRASE}", "inb_20260101_00112222", kind="explicit_note")
    for suffix in (34, 35, 36):
        _source(tmp_path, f"用户：{CLUE_PHRASE}后归还第{suffix}号钥匙。", f"inb_20260101_001122{suffix}")

    assert main(["--repo", str(tmp_path), "repair-preview", "--compare"]) == 0
    streams = capsys.readouterr()
    assert streams.err == ""
    assert "多义" in streams.out and "只供人工核对，不可据此自动补写" in streams.out
    assert CLUE_PHRASE not in streams.out
    row = _report(tmp_path, capsys, "--compare")["candidates"][0]
    assert row["manual_review"]["ambiguous"] is True
    assert [clue["id"] for clue in row["manual_review"]["clues"]] == ["inb_20260101_00112234", "inb_20260101_00112235"]


def test_manual_clues_exclude_assistant_fences_other_projects_templates_and_weak_overlap(tmp_path, capsys):
    template = "请根据实际情况进行处理"
    placeholder = "此处填写详细工作内容说明"
    repeated = "甲乙丙丁戊甲乙丙丁戊"
    short = "湖畔红枫木雕小船桨"
    mixed = "abcd河岸柳树木桥"
    _card(tmp_path, tail=f"{PARAPHRASED_TAIL}。{template}。[{placeholder}]。{repeated}。{short}。{mixed}", project="虚构项目")
    weak = f"{template}。{placeholder}。{repeated}。{short}。{mixed}"
    _source(tmp_path, f"助手：{CLUE_PHRASE}\n\n```text\n\n用户：{CLUE_PHRASE}\n\n```\n\n"
            f"用户：```text\n\n用户：{CLUE_PHRASE}\n\n```\n\n用户：{weak}")
    _source(tmp_path, f"用户：{CLUE_PHRASE}", "inb_20260101_00112234", project="另一个项目")
    _source(tmp_path, f"用户：{weak}", "inb_20260101_00112235")

    row = _report(tmp_path, capsys, "--show", CARD)["candidates"][0]

    assert row["status"] == "pending_review"
    assert "manual_review" not in row


@pytest.mark.parametrize(("scenario", "reason"), [
    ("exact", "unique_user_overlap"),
    ("incomplete", "source_scan_incomplete"),
    ("declared_conflict", "source_project_conflict"),
])
def test_manual_clues_do_not_downgrade_exact_results_or_blockers(tmp_path, capsys, scenario, reason):
    metadata = {"source_ids": [SOURCE], "project": "虚构项目"} if scenario == "declared_conflict" else {}
    tail = f"{CLUE_PHRASE}。{ANCHOR}" if scenario == "exact" else PARAPHRASED_TAIL
    _card(tmp_path, tail=tail, **metadata)
    original = _source(tmp_path, f"用户：{CLUE_PHRASE}。{ANCHOR}{COMPLETION}",
                       project="冲突项目" if scenario == "declared_conflict" else "")
    if scenario == "incomplete":
        original.with_name("unreadable.md").write_bytes(b"\xff")

    row = _report(tmp_path, capsys, "--compare")["candidates"][0]

    assert row["reason"] == reason
    assert row["status"] == ("evidence_found" if scenario == "exact" else "pending_review")
    assert "manual_review" not in row


def test_manual_clues_share_one_read_per_source_and_preserve_snapshot(tmp_path):
    repo = tmp_path / "isolated"
    _card(repo, tail=PARAPHRASED_TAIL)
    _card(repo, "mem_20260101_112234", tail=f"{CLUE_PHRASE}。{ANCHOR}")
    first = _source(repo, f"用户：{CLUE_PHRASE}。{ANCHOR}{COMPLETION}")
    second = _source(repo, "用户：先数这箱虚构蓝色小球。", "inb_20260101_00112234")
    (repo / "config.toml").write_text("invalid toml [[[", encoding="utf-8")
    before = _snapshot(repo)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    script = """
import os
import sys
from collections import Counter
from personal_memory.cli import main

counts = Counter()
repo, *originals = sys.argv[1:]

def record_open(event, args):
    if event == 'open' and isinstance(args[0], str) and os.path.normcase(args[0]) in originals:
        counts[os.path.normcase(args[0])] += 1

sys.addaudithook(record_open)
code = main(['--repo', repo, 'repair-preview', '--compare', '--json'])
assert counts == Counter(originals), counts
raise SystemExit(code)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(repo), os.path.normcase(first), os.path.normcase(second)],
        cwd=tmp_path, env=env, capture_output=True, encoding="utf-8", timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    rows = {row["card_id"]: row for row in json.loads(result.stdout)["candidates"]}
    assert rows[CARD]["manual_review"]["clues"][0]["id"] == SOURCE
    assert rows["mem_20260101_112234"]["status"] == "evidence_found"
    assert CLUE_PHRASE not in result.stdout
    assert _snapshot(repo) == before
