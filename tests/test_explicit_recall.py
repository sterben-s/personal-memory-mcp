"""跨端主动入箱后，整理前也能找到同一决定。只用虚构仓和内存向量。"""

import pytest

from personal_memory.index import embeddings
from personal_memory.mcp_server import tools
from personal_memory.mcp_server.activation import activate_memories
from personal_memory.storage.markdown_io import atomic_write_text, serialize_document
from personal_memory.storage.repo import write_inbox_note

TOPIC = "茶叶包装防潮"
CHANGE = "茶叶包装防潮现在统一改用铝罐。"


class OldFavored:
    model_name = "fixture"

    def embed_query(self, text):
        return [1, 0]

    def embed_documents(self, docs):
        return [[0.6, 0.8] if "铝罐" in doc else [1, 0] for doc in docs]


@pytest.mark.parametrize("vectors", ["none", "old_only", "both"])
@pytest.mark.parametrize("query,decision", [
    (TOPIC, None), ("茶叶包装防潮怎么做", ""), ("明早寄新茶", "茶叶包装防潮怎么做"),
])
def test_new_decision_survives_top_one(memory_cfg, monkeypatch, vectors, query, decision):
    cfg = memory_cfg
    tools.memory_write(cfg, "episodic", TOPIC, "茶叶包装防潮用纸袋。", project="北仓", salience=1)
    backend = OldFavored()
    if vectors == "old_only":
        embeddings.sync_embeddings(cfg, backend=backend)
    new = tools.memory_write(cfg, "inbox", "更改", CHANGE, project="北仓", source_agent="fixture", salience=0.1)
    if vectors != "none":
        cfg.embedding.enabled = True
        cfg.embedding.model = backend.model_name
        monkeypatch.setattr(embeddings, "cached_local_backend", lambda _: backend)
        monkeypatch.setattr(embeddings, "create_embedding_backend", lambda _: backend)
        if vectors == "both":
            embeddings.sync_embeddings(cfg, backend=backend)
    if decision is None:
        result = tools.memory_search(cfg, query, top_k=1, project="北仓")
    else:
        result = activate_memories(cfg, query, decision, top_k=1, project="北仓")
        assert result["retrieval"] == ("lexical" if vectors == "none" else "hybrid_available")
    hit, = result["hits"]
    assert hit["id"] == new["id"] and "铝罐" in hit["snippet"]
    assert hit["bucket"] == "inbox" and hit["source_kind"] == "explicit_note"
    assert tools._estimate_tokens(result) <= cfg.search.search_max_tokens


def test_pending_needs_verified_origin_and_body_match_before_shortlist(memory_cfg):
    cfg = memory_cfg
    for kind in ("harvest_chunk", "backfill_chunk", "", "other", "explicit_note"):
        obj, path = write_inbox_note(cfg.memory_repo, TOPIC, "kind: explicit_note " + CHANGE,
                                     project="北仓", kind=kind)
        if kind == "":
            obj.extra_meta.clear()
        if kind == "explicit_note":
            obj.status = "superseded"
        atomic_write_text(path, serialize_document(obj))
    tools.memory_write(cfg, "inbox", TOPIC, CHANGE, project="北仓", valid_until="2001-01-01")
    tools.memory_write(cfg, "inbox", TOPIC, CHANGE, project="南仓")
    for i in range(13):
        tools.memory_write(cfg, "inbox", TOPIC, f"茶叶价格改用新算法{i}", project="北仓", salience=1)
    assert not activate_memories(cfg, "明早寄新茶", TOPIC, project="北仓")["hits"]
    new = tools.memory_write(cfg, "inbox", "更新", CHANGE, project="北仓")
    hit, = activate_memories(cfg, "明早寄新茶", TOPIC, project="北仓")["hits"]
    assert hit["id"] == new["id"] and hit["matched_by"] == ["next_step"]
    assert not activate_memories(cfg, "明早寄新茶", TOPIC, project="北仓", subject="小林")["hits"]
    assert not activate_memories(cfg, "明早寄新茶", TOPIC, project="北仓", tier_filter="hot")["hits"]
    cfg.search.search_max_tokens = 125
    tiny = activate_memories(cfg, "明早寄新茶", TOPIC, project="北仓")
    assert tiny["budget_truncated"] and not tiny["hits"] and tools._estimate_tokens(tiny) <= 125


def test_older_pending_change_does_not_override_newer_card(memory_cfg):
    cfg = memory_cfg
    doc, path = write_inbox_note(cfg.memory_repo, TOPIC, CHANGE, project="北仓")
    doc.updated_at = doc.created_at = "2001-01-01T00:00:00+08:00"
    atomic_write_text(path, serialize_document(doc))
    current = tools.memory_write(cfg, "episodic", "正式要求", "茶叶包装防潮用纸袋。", project="北仓")
    for result in (tools.memory_search(cfg, TOPIC, project="北仓", top_k=1),
                   activate_memories(cfg, "明早寄新茶", TOPIC, project="北仓", top_k=1)):
        assert result["hits"][0]["id"] == current["id"]


def test_matching_title_and_vector_do_not_turn_unrelated_text_into_decision(memory_cfg, monkeypatch):
    cfg = memory_cfg
    current = tools.memory_write(cfg, "episodic", "寄送", "茶叶包装防潮用纸袋。", project="北仓")
    tools.memory_write(cfg, "inbox", TOPIC, "现在统一改用电子发票。", project="北仓")
    cfg.embedding.enabled = True
    backend = OldFavored()
    embeddings.sync_embeddings(cfg, backend=backend)
    monkeypatch.setattr(embeddings, "cached_local_backend", lambda _: backend)
    hits = activate_memories(cfg, "寄新茶", TOPIC, project="北仓")["hits"]
    assert [h["id"] for h in hits] == [current["id"]]


@pytest.mark.parametrize("other", [
    "茶叶包装现在统一改用青色印刷。", "茶叶包装防潮是否改用塑料袋？",
    "茶叶包装防潮暂不改用塑料袋。", "茶叶包装防潮的会议挪到周四。",
])
def test_weaker_match_or_undecided_note_does_not_replace_decision(memory_cfg, other):
    cfg = memory_cfg
    current = tools.memory_write(cfg, "episodic", "寄送", "茶叶包装防潮用纸袋。", project="北仓")
    tools.memory_write(cfg, "inbox", TOPIC, other, project="北仓", salience=1)
    assert tools.memory_search(cfg, TOPIC, project="北仓", top_k=1)["hits"][0]["id"] == current["id"]
    hits = activate_memories(cfg, "寄新茶", TOPIC, project="北仓")["hits"]
    assert [h["id"] for h in hits] == [current["id"]]


def test_origin_checked_again_when_markdown_changes(memory_cfg):
    cfg = memory_cfg
    doc, path = write_inbox_note(cfg.memory_repo, TOPIC, CHANGE)
    assert activate_memories(cfg, TOPIC, "")["hits"]
    doc.extra_meta["kind"] = "harvest_chunk"
    atomic_write_text(path, serialize_document(doc))
    assert not activate_memories(cfg, TOPIC, "")["hits"]
    doc.extra_meta.update(kind="explicit_note", event_time="2001-01-01")
    atomic_write_text(path, serialize_document(doc))
    assert not activate_memories(cfg, TOPIC, "")["hits"]


def test_many_old_cards_cannot_exhaust_all_slots(memory_cfg):
    cfg = memory_cfg
    for i in range(14):
        tools.memory_write(cfg, "episodic", TOPIC, f"茶叶包装防潮用纸袋{i}。", salience=1)
    new = tools.memory_write(cfg, "inbox", "寄送", CHANGE, salience=0.1)
    assert tools.memory_search(cfg, TOPIC, top_k=1)["hits"][0]["id"] == new["id"]
    assert activate_memories(cfg, "寄茶叶", TOPIC, top_k=1)["hits"][0]["id"] == new["id"]


@pytest.mark.parametrize("case", ["title", "expired", "passive"])
def test_ordinary_search_does_not_prefer_noise_over_body_evidence(memory_cfg, case):
    cfg = memory_cfg
    current = tools.memory_write(cfg, "episodic", "寄送", "茶叶包装防潮用纸袋。", project="北仓", salience=0.1)
    write_inbox_note(cfg.memory_repo, TOPIC, "会议时间改为上午。" if case == "title" else CHANGE,
                     project="北仓", salience=1, valid_until="2001-01-01" if case == "expired" else "",
                     kind="harvest_chunk" if case == "passive" else "explicit_note")
    assert tools.memory_search(cfg, TOPIC, project="北仓", top_k=1)["hits"][0]["id"] == current["id"]


def test_same_topic_clutter_cannot_push_decision_out_of_pending_lane(memory_cfg):
    cfg = memory_cfg
    tools.memory_write(cfg, "episodic", TOPIC, "茶叶包装防潮用纸袋。")
    new = tools.memory_write(cfg, "inbox", "寄送", CHANGE)
    for i in range(6):
        tools.memory_write(cfg, "inbox", TOPIC, f"茶叶包装防潮会议第{i}次。")
    assert activate_memories(cfg, "明早寄新茶", TOPIC, top_k=1)["hits"][0]["id"] == new["id"]


def test_change_on_original_task_must_not_displace_separate_next_decision(memory_cfg):
    cfg = memory_cfg
    formal = tools.memory_write(cfg, "episodic", "包装", "茶叶包装防潮用纸袋。", project="北仓")
    tools.memory_write(cfg, "inbox", "发货", "茶叶寄送现在统一改用快递。", project="北仓")
    hit, = activate_memories(cfg, "茶叶寄送", TOPIC, project="北仓", top_k=1)["hits"]
    assert hit["id"] == formal["id"]


@pytest.mark.parametrize("correct_inbox", [True, False])
@pytest.mark.parametrize("mode", ["ordinary", "direct", "indirect"])
@pytest.mark.parametrize("cached", [False, True])
def test_manual_correction_wins_same_topic_even_when_question_names_old_value(
    memory_cfg, monkeypatch, correct_inbox, mode, cached,
):
    cfg = memory_cfg
    formal = tools.memory_write(cfg, "episodic", TOPIC, TOPIC + "用纸袋。", project="北仓", salience=1)
    pending = tools.memory_write(cfg, "inbox", TOPIC, CHANGE, project="北仓", salience=0.1)
    if cached:
        backend = OldFavored()
        embeddings.sync_embeddings(cfg, backend=backend)
    replaced, remaining = (pending, formal) if correct_inbox else (formal, pending)
    fixed = tools.memory_correct(cfg, replaced["id"], "supersede", new_content=TOPIC + "用陶罐。")
    if cached:
        cfg.embedding.enabled = True
        cfg.embedding.model = backend.model_name
        monkeypatch.setattr(embeddings, "cached_local_backend", lambda _: backend)
        monkeypatch.setattr(embeddings, "create_embedding_backend", lambda _: backend)
    query = TOPIC if correct_inbox else TOPIC + "改用铝罐了吗"
    if mode == "ordinary":
        hit, = tools.memory_search(cfg, query, project="北仓", top_k=1)["hits"]
    elif mode == "direct":
        hit, = activate_memories(cfg, query, "", project="北仓", top_k=1)["hits"]
    else:
        hit, = activate_memories(cfg, "明早寄新茶", query, project="北仓", top_k=1)["hits"]
    assert hit["id"] == fixed["replacement_id"] and "陶罐" in hit["snippet"]
    history = tools.memory_search(cfg, query, project="北仓")["hits"]
    assert history[0]["id"] == fixed["replacement_id"]
    assert remaining["id"] in {h["id"] for h in history}
    assert replaced["id"] not in {h["id"] for h in history}


@pytest.mark.parametrize("content,prefer_pending", [
    ("本次临时改用塑料袋，下次照旧。", False), ("的会议改为周五。", False), ("以后只用铝罐。", True),
])
def test_only_durable_changes_get_priority(memory_cfg, content, prefer_pending):
    cfg = memory_cfg
    old = tools.memory_write(cfg, "episodic", TOPIC, TOPIC + "用纸袋。", project="北仓")
    pending = tools.memory_write(cfg, "inbox", TOPIC, TOPIC + content, project="北仓")
    expected = pending if prefer_pending else old
    assert tools.memory_search(cfg, TOPIC, top_k=1)["hits"][0]["id"] == expected["id"]
    assert activate_memories(cfg, "明早寄新茶", TOPIC, top_k=1)["hits"][0]["id"] == expected["id"]


def test_explicit_change_is_a_durable_statement_not_a_schedule_or_hypothesis():
    from personal_memory.index.search import is_explicit_change

    assert is_explicit_change("发货凭证以后只用电子版。")
    assert is_explicit_change("校验规则现在统一改为双人复核。")
    for text in ("本次临时改用备用库，下次照旧", "复核会议改为周五", "建议改用备用库", "是否以后只用电子版"):
        assert not is_explicit_change(text)


def test_correction_priority_stays_on_topic_and_later_change_can_still_win(memory_cfg):
    cfg = memory_cfg
    old = tools.memory_write(cfg, "episodic", TOPIC, TOPIC + "用纸袋。")
    other = tools.memory_write(cfg, "episodic", "印刷", "茶叶包装印刷使用彩印。")
    tools.memory_correct(cfg, other["id"], "supersede", new_content="茶叶包装印刷使用黑白印刷。")
    assert activate_memories(cfg, "明早寄新茶", TOPIC, top_k=1)["hits"][0]["id"] == old["id"]
    tools.memory_correct(cfg, old["id"], "supersede", new_content=TOPIC + "用陶罐。")
    new = tools.memory_write(cfg, "inbox", "更改", CHANGE)
    assert tools.memory_search(cfg, TOPIC, top_k=1)["hits"][0]["id"] == new["id"]
    assert activate_memories(cfg, "明早寄新茶", TOPIC, top_k=1)["hits"][0]["id"] == new["id"]


def test_correction_of_another_task_cannot_displace_next_decision(memory_cfg):
    cfg = memory_cfg
    formal = tools.memory_write(cfg, "episodic", "包装", "茶叶包装防潮用纸袋。")
    other = tools.memory_write(cfg, "episodic", "寄送", "茶叶寄送采用物流。")
    tools.memory_correct(cfg, other["id"], "supersede", new_content="茶叶寄送采用快递。")
    hit, = activate_memories(cfg, "茶叶寄送", TOPIC, top_k=1)["hits"]
    assert hit["id"] == formal["id"]


def test_current_question_prefers_latest_correction_over_old_formal_value(memory_cfg):
    cfg = memory_cfg
    formal = tools.memory_write(cfg, "episodic", TOPIC, TOPIC + "用纸袋。", project="北仓")
    pending = tools.memory_write(cfg, "inbox", TOPIC, TOPIC + "改用铝罐。", project="北仓")
    fixed = tools.memory_correct(cfg, pending["id"], "supersede", new_content=TOPIC + "改用陶罐。")
    hit, = activate_memories(cfg, "明早寄新茶", TOPIC + "还是用纸袋吗", project="北仓", top_k=1)["hits"]
    assert hit["id"] == fixed["replacement_id"] and "陶罐" in hit["snippet"]
    assert formal["id"] != hit["id"]


def test_correction_keeps_topic_anchor_when_replacement_shortens_body(memory_cfg):
    cfg = memory_cfg
    old = tools.memory_write(cfg, "episodic", TOPIC, TOPIC + "用纸袋。", project="北仓")
    tools.memory_correct(cfg, old["id"], "supersede", new_content="茶叶包装改用陶罐。")
    hit, = activate_memories(cfg, "明早寄新茶", TOPIC + "改用铝罐了吗", project="北仓", top_k=1)["hits"]
    assert "陶罐" in hit["snippet"]


@pytest.mark.parametrize("query,change", [
    (TOPIC + "还是用纸袋吗", "以后只用铝罐。"), (TOPIC, "以后都装铝罐。"),
    ("日报", "以后只用电子版。"), ("饮品", "以后只用果汁。"),
])
def test_ordinary_search_prefers_durable_change_on_exact_topic(memory_cfg, query, change):
    topic = query.removesuffix("还是用纸袋吗")
    old = {"日报": "用纸质版。", "饮品": "用汽水。"}.get(topic, "用纸袋。")
    tools.memory_write(memory_cfg, "episodic", topic, topic + old, project="北仓", salience=1)
    new = tools.memory_write(memory_cfg, "inbox", "更改", topic + change, project="北仓", salience=0.1)
    hit, = tools.memory_search(memory_cfg, query, top_k=1, project="北仓")["hits"]
    assert hit["id"] == new["id"]


@pytest.mark.parametrize("note", [
    "今天改用铝罐。", "这批改用铝罐。", "以后改用铝罐。\n\n只是建议，尚未决定。",
    "的背景。\n发货凭证改用电子版。", "的背景。发货凭证改用电子版。",
    "以后改用铝罐。" + "需评估费用。" * 50 + "只是建议，尚未决定。",
])
def test_limitations_outside_display_excerpt_still_apply(memory_cfg, note):
    old = tools.memory_write(memory_cfg, "episodic", "要求", TOPIC + "用纸袋。", project="北仓", salience=0.1)
    tools.memory_write(memory_cfg, "inbox", TOPIC, TOPIC + note, project="北仓", salience=1)
    hit, = tools.memory_search(memory_cfg, TOPIC, top_k=1, project="北仓")["hits"]
    assert hit["id"] == old["id"]


@pytest.mark.parametrize("intermediate", [False, True])
def test_search_recovers_only_current_text_via_superseded_topic(memory_cfg, intermediate):
    old = tools.memory_write(memory_cfg, "episodic", "寄送", TOPIC + "用纸袋。", project="北仓")
    ref = old["id"]
    if intermediate:
        ref = tools.memory_correct(memory_cfg, ref, "supersede", new_content="改用铝罐。")["replacement_id"]
    fixed = tools.memory_correct(memory_cfg, ref, "supersede", new_content="改用陶罐。")
    hits = tools.memory_search(memory_cfg, TOPIC, project="北仓")["hits"]
    assert [h["id"] for h in hits] == [fixed["replacement_id"]]
    assert hits[0]["snippet"] == "改用陶罐。"
    assert "纸袋" not in str(hits) and "铝罐" not in str(hits)
    assert not tools.memory_search(memory_cfg, TOPIC, project="南仓")["hits"]
    assert not tools.memory_search(memory_cfg, "纸袋", project="北仓")["hits"]


def test_short_topic_does_not_promote_a_change_without_project_filter(memory_cfg):
    old = tools.memory_write(memory_cfg, "episodic", "日报", "日报用纸质版。", project="北仓", salience=1)
    tools.memory_write(memory_cfg, "inbox", "更改", "日报改用电子版。", project="北仓", salience=0.1)
    assert tools.memory_search(memory_cfg, "日报")["hits"][0]["id"] == old["id"]


def test_old_title_alone_cannot_attach_unrelated_correction_to_topic(memory_cfg):
    old = tools.memory_write(memory_cfg, "episodic", TOPIC, "发货凭证用纸质版。", project="北仓")
    tools.memory_correct(memory_cfg, old["id"], "supersede", new_content="改用电子版。")
    assert not tools.memory_search(memory_cfg, TOPIC, project="北仓")["hits"]


def test_newer_formal_decision_outranks_earlier_correction(memory_cfg):
    old = tools.memory_write(memory_cfg, "episodic", "寄送", TOPIC + "用纸袋。", project="北仓")
    tools.memory_correct(memory_cfg, old["id"], "supersede", new_content=TOPIC + "用铝罐。")
    latest = tools.memory_write(memory_cfg, "episodic", "新要求", TOPIC + "用陶罐。", project="北仓")
    hit, = tools.memory_search(memory_cfg, TOPIC, top_k=1, project="北仓")["hits"]
    assert hit["id"] == latest["id"]


def test_correction_cannot_win_by_shared_long_prefix(memory_cfg):
    topic = "陶瓷展品运输包装"
    packaging = tools.memory_write(memory_cfg, "episodic", topic, topic + "用木箱。", project="北仓")
    old = tools.memory_write(memory_cfg, "episodic", "保险", "陶瓷展品运输保险买甲险。", project="北仓")
    tools.memory_correct(memory_cfg, old["id"], "supersede", new_content="陶瓷展品运输保险改买乙险。")
    hit, = tools.memory_search(memory_cfg, topic, top_k=1, project="北仓")["hits"]
    assert hit["id"] == packaging["id"]


def test_schedule_location_change_cannot_become_durable_topic_decision(memory_cfg):
    cfg = memory_cfg
    formal = tools.memory_write(cfg, "episodic", TOPIC, TOPIC + "用纸袋。", project="北仓")
    tools.memory_write(cfg, "inbox", "会议安排", TOPIC + "的会议地点改为二楼。", project="北仓")
    from personal_memory.index.search import is_explicit_change
    assert not is_explicit_change(TOPIC + "的会议地点改为二楼。")
    hit, = activate_memories(cfg, "明早寄新茶", TOPIC, project="北仓", top_k=1)["hits"]
    assert hit["id"] == formal["id"]
