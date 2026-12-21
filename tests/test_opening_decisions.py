"""只用虚构项目检查按需取项目决定。"""

import os
from datetime import datetime, timedelta

import pytest

from personal_memory.mcp_server.tools import memory_bootstrap, memory_correct, memory_write
from personal_memory.models import CHINA_TZ
from personal_memory.storage.markdown_io import atomic_write_text, serialize_document
from personal_memory.storage.repo import write_episodic_note, write_inbox_note


def _pending_at(cfg, text, when, *, mtime_ns=None):
    doc, path = write_inbox_note(cfg.memory_repo, "调整", text, project="北仓")
    doc.updated_at = doc.created_at = when.isoformat(timespec="seconds")
    atomic_write_text(path, serialize_document(doc))
    if mtime_ns is not None:
        os.utime(path, ns=(mtime_ns, mtime_ns))
    return doc.id


@pytest.mark.parametrize("days_ago", [3, 0])
def test_newer_formal_decision_precedes_older_pending_even_in_same_second(memory_cfg, days_ago):
    cfg = memory_cfg
    current, path = write_episodic_note(cfg.memory_repo, "凭证要求", "发货凭证只用纸质版。", project="北仓")
    when = datetime.fromisoformat(current.updated_at)
    _pending_at(cfg, "发货凭证以后只用电子版。", when - timedelta(days=days_ago),
                mtime_ns=path.stat().st_mtime_ns - 1_000_000 if not days_ago else None)
    for project_only in (True, False):
        decisions = memory_bootstrap(cfg, project="北仓", project_only=project_only)["recent_project_decisions"]
        assert decisions[0]["id"] == current.id and "纸质版" in decisions[0]["summary"]


def test_short_topic_checks_low_salience_card_even_outside_first_three(memory_cfg):
    cfg = memory_cfg
    _pending_at(cfg, "日报改用乙。", datetime.now(CHINA_TZ) - timedelta(days=3))
    for title in ("印刷", "物流", "库存"):
        memory_write(cfg, "episodic", title, title + "保持原样。", project="北仓", salience=1)
    current = memory_write(cfg, "episodic", "汇报", "日报用甲。", project="北仓", salience=0.1)
    decisions = memory_bootstrap(cfg, project="北仓", project_only=True)["recent_project_decisions"]
    assert len(decisions) == 3 and current["id"] in {d["id"] for d in decisions}
    assert all("乙" not in d["summary"] for d in decisions)


@pytest.mark.parametrize("replacement", ["发货凭证用纸质版。", "用纸质版。"])
def test_explicit_change_after_correction_can_take_first_place(memory_cfg, replacement):
    cfg = memory_cfg
    other = memory_write(cfg, "episodic", "印刷", "包装印刷用彩色。", project="北仓")
    printing = memory_correct(cfg, other["id"], "supersede", new_content="包装印刷用黑白。")
    old = memory_write(cfg, "episodic", "凭证", "发货凭证用扫描件。", project="北仓")
    fix = memory_correct(cfg, old["id"], "supersede", new_content=replacement)
    new = memory_write(cfg, "inbox", "新要求", "发货凭证以后只用电子版。", project="北仓")
    decisions = memory_bootstrap(cfg, project="北仓", project_only=True)["recent_project_decisions"]
    assert [d["id"] for d in decisions] == [new["id"], fix["replacement_id"], printing["replacement_id"]]
    assert decisions[0]["source_kind"] == "explicit_note"


def test_unrelated_decisions_keep_their_slots_when_pending_value_is_outdated(memory_cfg):
    cfg = memory_cfg
    now = datetime.now(CHINA_TZ)
    packing = _pending_at(cfg, "茶叶包装防潮以后只用铝罐。", now - timedelta(days=4))
    _pending_at(cfg, "发货凭证以后只用电子版。", now - timedelta(days=3))
    current = memory_write(cfg, "episodic", "凭证", "发货凭证用纸质版。", project="北仓")
    printing = memory_write(cfg, "episodic", "印刷", "茶叶包装印刷用彩色。", project="北仓")
    decisions = memory_bootstrap(cfg, project="北仓", project_only=True)["recent_project_decisions"]
    assert {d["id"] for d in decisions} == {packing, current["id"], printing["id"]}


def test_project_opening_surfaces_recent_explicit_change_without_raw_chat(memory_cfg):
    cfg = memory_cfg
    for n in range(4):
        memory_write(cfg, "episodic", f"旧渠道{n}", "原来每周三收货。", project="木工课", salience=1)
    write_inbox_note(cfg.memory_repo, "旧原片", "以后周一。", kind="harvest_chunk", project="木工课")
    write_inbox_note(cfg.memory_repo, "其他项目", "以后周五。", project="陶艺课")
    write_inbox_note(cfg.memory_repo, "已过期", "周一收货。", valid_until="2001-01-01", project="木工课")
    new = memory_write(cfg, "inbox", "新渠道", "现在改成周四收货。", project="木工课")
    for project_only in (True, False):
        result = memory_bootstrap(cfg, project="木工课", project_only=project_only)
        decisions = result["recent_project_decisions"]
        assert len(decisions) == 3
        assert decisions[0]["id"] == new["id"] and "周四" in decisions[0]["summary"]
        assert decisions[0]["source_kind"] == "explicit_note"
        assert all(row["title"].startswith("旧渠道") for row in decisions[1:])
    assert "新渠道" not in str(memory_bootstrap(cfg))


def test_project_opening_skips_meeting_chatter_and_temporary_overrides(memory_cfg):
    cfg = memory_cfg
    p = {"project": "北仓"}
    memory_write(cfg, "episodic", "包装", "茶叶包装防潮用纸袋。", **p)
    new = memory_write(cfg, "inbox", "新做法", "茶叶包装防潮现在统一改用铝罐。", **p)
    for text in ("会议室临时借给隔壁。", "本次临时改用布袋，下次照旧。", "以后是否改用纸盒？"):
        memory_write(cfg, "inbox", "临时安排", text, **p)
    decisions = memory_bootstrap(cfg, project_only=True, **p)["recent_project_decisions"]
    assert decisions[0]["id"] == new["id"]
    assert len(decisions) == 2


def test_no_incidental_inbox_content_in_project_opening(memory_cfg):
    memory_write(memory_cfg, "inbox", "参观预约", "今天先借会议室，明天再说。", project="西仓")
    assert not memory_bootstrap(memory_cfg, project_only=True, project="西仓")["recent_project_decisions"]
