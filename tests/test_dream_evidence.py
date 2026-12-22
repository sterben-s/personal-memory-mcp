"""虚构原片、脚本回复与临时仓，验证进入偏好建模前的来源与积压处理。"""

import json

import pytest

from personal_memory.dream import run_dream
from personal_memory.dream.llm_client import LLMClientError
from personal_memory.harvest.base import HarvestTurn, chunk_turns
from personal_memory.storage.markdown_io import parse_markdown_file
from personal_memory.storage.repo import list_pending_proposals, write_inbox_note


class Replies:
    def __init__(self, respond):
        self.tokens_used = 0
        self.calls = []
        self.respond = respond

    def complete(self, system, prompt):
        ids = [f["id"] for f in json.loads(prompt)["fragments"]]
        self.calls.append(ids)
        self.tokens_used += 80
        return self.respond(ids)


def collect(cfg, text, session="one"):
    return write_inbox_note(cfg.memory_repo, "虚构对话", f"用户：{text}\n\n助手：你总是坐火车。",
                            kind="harvest_chunk", session_id=session, project="fiction")


def extract(cfg, client):
    return run_dream(cfg, skip_harvest=True, llm_client=client, include_backfill=False)


def output(ids, **fields):
    return {"episodic_items": [dict(title="交通方式", content="已确定出行选项。", source_ids=ids) | fields],
            "project_updates": [], "core_proposals": [], "discarded_count": 0}


def read_card(cfg, report):
    path, = report["created"]
    return parse_markdown_file(cfg.memory_repo / path, path, "episodic")[0]


@pytest.mark.parametrize("case", ["missing", "assistant", "partial", "summary", "unsafe_label", "fake_title"])
def test_dream_refuses_untraceable_or_misattributed_claims(memory_cfg, case):
    statement = "只有出差时我才坐火车，平时坐汽车。"
    doc, path = collect(memory_cfg, statement)
    original = path.read_bytes()
    result = output([doc.id])
    item = result["episodic_items"][0]
    if case == "missing":
        del item["source_ids"]
    elif case == "assistant":
        item.update(evidence_kind="user_quote", content="你总是坐火车。")
    elif case == "partial":
        item.update(evidence_kind="user_quote", content="平时坐汽车。")
    elif case == "summary":
        item.update(content="用户总是坐火车。")
    elif case == "fake_title":
        item.update(title="用户永远选择汽车")
    else:
        item.update(evidence_kind="confirmed")
    report = extract(memory_cfg, Replies(lambda ids: result))
    assert report["status"] == "failed" and not report["created"]
    assert path.read_bytes() == original and not report["processed"]


@pytest.mark.parametrize("case", ["work-summary", "peer-quote", "peer-core", "preference-summary"])
def test_wechat_work_facts_pass_but_peer_preferences_lack_user_evidence(memory_cfg, case):
    def collect_wechat(session, *turns):
        body, = chunk_turns(turns)
        return write_inbox_note(memory_cfg.memory_repo, "虚构展台沟通", body, project="wechat-work",
                                source_agent="wechat", kind="harvest_chunk", session_id=session)

    peer_quote = "我喜欢纸质验收单。"
    doc, path = collect_wechat(
        "work", HarvestTurn("assistant", f"[对方·样例同事] {peer_quote}"),
        HarvestTurn("user", "展台原型已验收，我负责在6月18日补交照片。"),
    )
    small_talk, small_talk_path = collect_wechat("greeting", HarvestTurn("user", "早上好。"))
    summary = "展台原型已验收，待用户于6月18日补交照片。"
    result = output([doc.id], title="展台验收", content=summary, evidence_kind="summary")
    result.update(discarded_ids=[small_talk.id], discarded_count=1)
    item = result["episodic_items"][0]
    if case == "peer-quote":
        item.update(evidence_kind="user_quote", content=peer_quote)
    elif case == "preference-summary":
        item["content"] = "用户偏好纸质验收单。"
    elif case == "peer-core":
        quote = "我喜欢纸质验收表。"
        second, _ = collect_wechat("another", HarvestTurn("user", quote))
        result["core_proposals"] = [dict(
            title="验收单样式", reason="两次提到", target_file="preferences.md",
            suggested_markdown="喜欢纸质验收单。", source_ids=[doc.id, second.id], user_quotes=[peer_quote, quote],
        )]

    original = path.read_bytes()
    report = extract(memory_cfg, Replies(lambda ids: result))
    assert not list_pending_proposals(memory_cfg.memory_repo)
    if case == "work-summary":
        assert report["status"] == "success" and report["inbox_consumed"] == 2
        card = read_card(memory_cfg, report)
        assert card.body == summary and card.extra_meta["evidence_kind"] == "summary"
        assert card.extra_meta["source_ids"] == [doc.id]
    else:
        reason = {
            "peer-quote": "完整用户轮次一致",
            "peer-core": "核心依据须为可核对的完整用户表态",
            "preference-summary": "个人偏好需另列完整用户原话",
        }[case]
        assert report["status"] == "failed" and reason in report["failed_batches"][0]["reason"]
        assert not report["created"] and not report["processed"]
        assert path.read_bytes() == original and small_talk_path.is_file()


@pytest.mark.parametrize("kind", ["user_quote", "temporary", "inference", "summary"])
def test_dream_keeps_kind_and_complete_utterance(memory_cfg, kind):
    source = "只有出差时我才坐火车，平时坐汽车。"
    doc, path = collect(memory_cfg, source)
    report = extract(memory_cfg, Replies(lambda ids: output(ids, evidence_kind=kind, content=source)))
    assert report["status"] == "success" and not path.exists()
    card = read_card(memory_cfg, report)
    assert card.extra_meta["source_ids"] == [doc.id]
    assert card.extra_meta["evidence_kind"] == kind and source in card.body
    if kind in ("temporary", "inference"):
        assert ("临时" if kind == "temporary" else "推测") in card.title


@pytest.mark.parametrize("case", ["valid", "assistant", "same-session", "temporary", "one-source", "duplicate"])
def test_core_proposal_requires_independent_user_turns(memory_cfg, case):
    first = "我喜欢早班车。"
    second = {"temporary": "仅这次选早班车。", "duplicate": first}.get(case, "我一般订早班车。")
    a, p1 = collect(memory_cfg, first)
    b, p2 = collect(memory_cfg, second, "one" if case == "same-session" else "two")
    result = output([a.id])
    result.update(daily_summary='核对班次。', summary_source_ids=[a.id, b.id])
    result["core_proposals"] = [
        dict(title="班次", reason="分次确认", target_file="preferences.md", suggested_markdown="喜欢早班车。",
             source_ids=[a.id] if case == "one-source" else [a.id, b.id],
             user_quotes=[first] if case == "one-source" else [first, "你总是坐火车。" if case == "assistant" else second])
    ]
    report = extract(memory_cfg, Replies(lambda ids: result))
    proposals = list_pending_proposals(memory_cfg.memory_repo)
    assert not (memory_cfg.memory_repo / "core/preferences.md").exists()
    if case == "valid":
        assert report["status"] == "success"
        assert all(part in proposals[0]["reason"] for part in [a.id, b.id, first, second])
    else:
        assert not proposals and p1.exists() and p2.exists() and not report["created"]


def test_invalid_output_is_retried_in_smaller_batches_only_on_next_run(memory_cfg):
    docs = [collect(memory_cfg, f"记录{i}。", str(i)) for i in range(5)]
    bad = Replies(lambda ids: output(ids, content="原文未完，"))
    failed = extract(memory_cfg, bad)
    assert len(bad.calls) == 1 and failed["inbox_consumed"] == 0
    assert all(path.is_file() for _, path in docs)
    good = Replies(lambda ids: dict(output(ids[:1]), daily_summary='已按会话核对。', summary_source_ids=ids))
    recovered = extract(memory_cfg, good)
    assert max(map(len, good.calls)) <= 3
    assert sorted(doc.id for doc, _ in docs) == sorted(id_ for ids in good.calls for id_ in ids)
    assert recovered["status"] == "success" and recovered["inbox_consumed"] == 5
    assert recovered["tokens_used"] == len(good.calls) * 80


def test_transport_with_unknown_cost_stops_before_later_groups(memory_cfg):
    _, original = collect(memory_cfg, "甲。")
    _, other = write_inbox_note(memory_cfg.memory_repo, "乙", "乙。", project="other")

    def fail(ids):
        raise LLMClientError("fixture-only")

    client = Replies(fail)
    report = extract(memory_cfg, client)
    assert report["status"] == "failed" and len(client.calls) == 1
    assert original.exists() and other.exists() and "fixture-only" not in str(report)


def test_weekly_same_fragment_twice_does_not_prove_a_preference():
    from datetime import date
    from personal_memory.dream.weekly import _core_plan

    result = {"core_proposals": [dict(target_file="preferences.md", title="班次", reason="两日记录",
                                     suggested_markdown="喜欢早班车。", evidence_ids=["log", "card"])]}
    days = {"log": date(2030, 5, 1), "card": date(2030, 5, 2)}
    issues = []
    assert not _core_plan(result, days, [], [], issues, origins={"log": {"a"}, "card": {"a", "b"}})
    assert len(issues) == 1 and "同一原片" in issues[0]
    assert _core_plan(result, days, [], [], [], origins={"log": {"a"}, "card": {"b"}})


def test_daily_and_project_keep_source_references(memory_cfg):
    doc, _ = collect(memory_cfg, "试制版交付。")
    report = extract(memory_cfg, Replies(lambda ids: dict(
        output(ids), daily_summary="交付完成。", summary_source_ids=ids,
        project_updates=[dict(title="进度", content="试制版交付。", source_ids=ids)])))
    assert report["status"] == "success"
    for key, bucket in [("daily", "daily"), ("updated", "projects")]:
        rel, = report[key]
        card, _ = parse_markdown_file(memory_cfg.memory_repo / rel, rel, bucket)
        assert list(card.extra_meta["source_refs"].values()) == [[doc.id]]


def test_repeated_failure_is_paused_and_can_be_released(memory_cfg):
    _, path = collect(memory_cfg, "原件保留。")
    original = path.read_bytes()
    bad = Replies(lambda ids: output(ids, project="different"))
    for _ in range(3):
        assert extract(memory_cfg, bad)["status"] == "failed"
    recovery = Replies(output)
    paused = extract(memory_cfg, recovery)
    assert paused["held_count"] == 1 and not recovery.calls and path.read_bytes() == original
    _, fresh = collect(memory_cfg, "另一份正常原片。")
    result = extract(memory_cfg, recovery)
    assert result["held_count"] == 1 and result["inbox_consumed"] == 1
    assert not fresh.exists() and path.read_bytes() == original
    result = run_dream(memory_cfg, skip_harvest=True, llm_client=recovery, retry_held=True)
    assert result["inbox_consumed"] == 1 and not path.exists()


@pytest.mark.parametrize("channel", ["project", "daily", "tags", "default"])
def test_condition_cannot_be_promoted_by_a_different_channel(memory_cfg, channel):
    doc, path = collect(memory_cfg, "我只有出差才坐火车。")
    result = output([doc.id])
    if channel == "project":
        result["project_updates"] = [dict(title="交通", content="用户总是坐火车。", source_ids=[doc.id])]
    elif channel == "daily":
        result.update(daily_summary="用户总是坐火车。", summary_source_ids=[doc.id])
    elif channel == "tags":
        result["episodic_items"][0]["tags"] = ["用户总是坐火车"]
    else:
        result["episodic_items"][0]["content"] = "出行默认坐火车。"
    report = extract(memory_cfg, Replies(lambda ids: result))
    assert report["status"] == "failed" and path.exists() and not report["created"]


@pytest.mark.parametrize("explicit", [True, False])
def test_pending_fragment_cannot_roll_back_newer_manual_corrections(memory_cfg, explicit):
    from datetime import datetime, timedelta

    from personal_memory.mcp_server.tools import memory_bootstrap, memory_correct, memory_write
    from personal_memory.models import CHINA_TZ
    from personal_memory.storage.markdown_io import atomic_write_text, serialize_document

    project = "fiction"
    doc, path = collect(memory_cfg, "从南门走。")
    doc.extra_meta["event_time"] = (datetime.now(CHINA_TZ) - timedelta(days=4)).isoformat()
    atomic_write_text(path, serialize_document(doc))
    card = memory_write(memory_cfg, "project", "路线", "从南门走。", project=project)
    decision = memory_write(memory_cfg, "episodic", "路线", "从南门走。", project=project)
    memory_correct(memory_cfg, card["id"], "supersede", new_content="改从北门走。")
    latest = memory_correct(memory_cfg, decision["id"], "supersede", new_content="改从北门走。")
    reply = output([doc.id], content="从南门走。", supersedes_ids=[latest["replacement_id"]] if explicit else [])
    reply["project_updates"] = [dict(title="路线", content="从南门走。", source_ids=[doc.id])]
    processed = extract(memory_cfg, Replies(lambda ids: reply))
    assert processed["inbox_consumed"] == 1 and not processed["superseded"]
    snapshot = memory_bootstrap(memory_cfg, project=project, project_only=True)
    assert "北门" in snapshot["current_project"]["summary"]
    assert [d["id"] for d in snapshot["recent_project_decisions"]] == [latest["replacement_id"]]


@pytest.mark.parametrize("text", ["系统默认端口是 8021。", "用户要求保留「旧版『仅限离线』参数」。"])
def test_technical_limits_are_not_personal_preferences(memory_cfg, text):
    write_inbox_note(memory_cfg.memory_repo, "技术约束", text, project="fixture")
    card = read_card(memory_cfg, extract(memory_cfg, Replies(lambda ids: output(ids, content=text))))
    assert card.body == text and card.extra_meta["evidence_kind"] == "summary"


@pytest.mark.parametrize("case", ["implicit", "retracted"])
def test_conditional_or_withdrawn_quotes_are_not_defaults(memory_cfg, case):
    notes = []
    quotes = ["我出差才坐火车，休假坐大巴。", "我去外地办事才坐火车，其他时间坐大巴。"]
    if case == "retracted":
        quotes = ["我喜欢乘火车。", "我喜欢铁路出行。"]
    for n, quote in enumerate(quotes):
        turns = [HarvestTurn("user", quote)]
        if case == "retracted":
            turns += [HarvestTurn("assistant", "好。"), HarvestTurn("user", "刚才我说错了，别记。")]
        body, = chunk_turns(turns)
        doc, _ = write_inbox_note(memory_cfg.memory_repo, "出行", body, kind="harvest_chunk",
                                  project="fiction", session_id=f"trial{n}")
        notes.append(doc.id)
    result = output(notes)
    result["core_proposals"] = [
        dict(title="交通", reason="两次提到", target_file="preferences.md", suggested_markdown="出行默认坐火车。",
             source_ids=notes, user_quotes=quotes)
    ]
    report = extract(memory_cfg, Replies(lambda ids: result))
    assert report["status"] == "failed" and not report["proposals"] and not report["processed"]


@pytest.mark.parametrize(("source_project", "target_project", "expected_protection"), [
    ("museum", "museum", True),
    ("", "museum", True),
    ("", "park", False),
])
def test_replaying_a_grandparent_respects_correction_chain_and_target_project(
    memory_cfg, source_project, target_project, expected_protection,
):
    from datetime import datetime, timedelta

    from personal_memory.mcp_server.tools import memory_bootstrap, memory_correct, memory_read, memory_write
    from personal_memory.models import CHINA_TZ
    from personal_memory.storage.markdown_io import atomic_write_text, serialize_document

    first = "从南门入园。"
    doc, path = write_inbox_note(memory_cfg.memory_repo, "原路线", "用户：" + first, kind="harvest_chunk",
                                 project=source_project, session_id="route")
    doc.extra_meta["event_time"] = (datetime.now(CHINA_TZ) - timedelta(days=4)).isoformat()
    original = atomic_write_text(path, serialize_document(doc))
    ref = memory_write(memory_cfg, "episodic", "原路线", first, project="museum")["id"]
    for content in ("改从北门入园。", "改从东门入园。"):
        ref = memory_correct(memory_cfg, ref, "supersede", new_content=content)["replacement_id"]

    report = extract(memory_cfg, Replies(
        lambda ids: output(ids, content=first, project=target_project, evidence_kind="user_quote")
    ))
    assert report["status"] == "success" and report["inbox_consumed"] == 1
    assert (memory_cfg.memory_repo / report["processed"][0]).read_bytes() == original
    assert report["protected_corrections"] == int(expected_protection)
    assert len(report["created"]) == int(not expected_protection)
    assert memory_read(memory_cfg, ref)["status"] == "active"
    decisions = memory_bootstrap(memory_cfg, project="museum", project_only=True)["recent_project_decisions"]
    assert [row["id"] for row in decisions] == [ref]
