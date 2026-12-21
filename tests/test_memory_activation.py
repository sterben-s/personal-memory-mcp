"""只用虚构数据检查前瞻检索，覆盖有无向量、边界与空结果。"""

import json

import pytest

from personal_memory.index import embeddings
from personal_memory.mcp_server import tools


def activate(cfg, query, next_step, **options):
    from personal_memory.mcp_server.activation import activate_memories

    return activate_memories(cfg, query, next_step, **options)


def test_next_decision_can_recover_constraint_and_read_anchor(memory_cfg):
    cfg = memory_cfg
    body = "旧样品的尺寸记录。" * 50 + "\n包装防潮要求用密封罐，避免纸袋。"
    note = tools.memory_write(cfg, "episodic", "样品交接", body)
    q = "新茶明早寄出，帮我准备一下"
    assert not tools.memory_search(cfg, q)["hits"]
    result = activate(cfg, q, "包装防潮要求")
    hit, = result["hits"]
    assert hit["id"] == note["id"]
    assert "密封罐" in hit["snippet"] and "防潮" in hit["snippet"]
    assert hit["match_offset"] > 300
    assert "密封罐" in tools.memory_read(cfg, hit["id"], offset=hit["match_offset"])["content"]
    assert hit["matched_by"] == ["next_step"]
    assert result["total_returned"] == 1


def test_keep_current_and_exact_scope(memory_cfg):
    cfg = memory_cfg
    old = tools.memory_write(cfg, "episodic", "春季", "茶叶包装防潮只用旧纸袋。", project="北仓")
    latest = tools.memory_correct(cfg, old["id"], "supersede", new_content="茶叶包装防潮用铝罐。")
    for target, project, until in [
        ("episodic", "南仓", None), ("episodic", "北仓", "2001-01-01"), ("inbox", "北仓", None),
    ]:
        tools.memory_write(cfg, target, "茶叶包装防潮", "茶叶包装防潮用作废条款。", project=project, valid_until=until)
    result = activate(cfg, "寄茶叶", "茶叶包装防潮", project="北仓")
    assert [h["id"] for h in result["hits"]] == [latest["replacement_id"]]
    assert "铝罐" in result["hits"][0]["snippet"]
    assert all(x not in str(result) for x in ("作废条款", "旧纸袋"))
    assert not activate(cfg, "寄茶叶", "茶叶包装防潮", project="西仓")["hits"]
    assert not activate(cfg, "寄茶叶", "茶叶包装防潮", tier_filter="cold")["hits"]


def test_weak_generic_overlap_is_not_usable(memory_cfg):
    cfg = memory_cfg
    tools.memory_write(cfg, "episodic", "偏好记录", "用户比较喜欢安静的早晨，如何处理要看情况。")
    out = activate(cfg, "打印机卡纸怎么处理", "用户打印设备有哪些偏好")
    assert not out["hits"] and out["total_returned"] == 0
    assert not activate(cfg, "  ", "安静的早晨")["hits"]


def test_entity_guard_budget_and_deduplication(memory_cfg):
    cfg = memory_cfg
    text = "姑姑喜欢有手工环节的陶瓷课程。"
    for title in ("陶瓷课程", "礼物"):
        tools.memory_write(cfg, "episodic", title, text)
    result = activate(cfg, "给姑姑报班", "陶瓷课程", subject="姑姑")
    assert len(result["hits"]) == 1
    assert not activate(cfg, "给叔叔报班", "陶瓷课程", subject="叔叔")["hits"]
    assert not activate(cfg, "给姑姑报班", "陶瓷课程", top_k=0)["hits"]
    assert result["hits"][0]["use"] == "verify_context"
    cfg.search.search_max_tokens = 125
    tiny = activate(cfg, "给姑姑报班" * 500, "陶瓷课程")
    assert tiny["budget_truncated"]
    assert tools._estimate_tokens(tiny) <= 125


def test_old_project_history_not_activated(memory_cfg):
    cfg = memory_cfg
    card = tools.memory_write(cfg, "project", "交通", "商务出行安排按船票核销。", project="橙子")
    tools.memory_correct(cfg, card["id"], "supersede", new_content="现在只报销地铁。")
    assert not activate(cfg, "商务出行安排", "船票核销", project="橙子")["hits"]


def test_limited_search_does_not_send_probes_to_remote(memory_cfg, monkeypatch):
    cfg = memory_cfg
    doc = tools.memory_write(cfg, "episodic", "营地", "野营生火要求自带防火毯。")
    cfg.embedding.enabled = True
    cfg.embedding.provider = "openai-compatible"

    def no_remote(*args, **kwargs):
        pytest.fail("前瞻检索不能访问远端")

    monkeypatch.setattr(embeddings, "create_embedding_backend", no_remote)
    result = activate(cfg, "野营生火", "防火毯", subject="野营")
    assert result["hits"][0]["id"] == doc["id"]


def test_multiple_hits_are_bounded_and_not_instructions(memory_cfg):
    cfg = memory_cfg
    for n in range(5):
        tools.memory_write(cfg, "episodic", "亲子活动经费", f"亲子活动经费口径第{n}版。")
    resp = activate(cfg, "亲子活动经费", "活动经费", top_k=1000)
    assert 0 < len(resp["hits"]) <= 3
    assert all(h["use"] == "verify_context" for h in resp["hits"])
    assert "授权" in resp["guidance"]
    assert json.dumps(resp, ensure_ascii=False).count("第0版") <= 1


def test_specific_decision_beats_topic_only_and_does_not_recommend_weaker_cards(memory_cfg, monkeypatch):
    cfg = memory_cfg
    tools.memory_write(cfg, "episodic", "订票", "剧院下午两点开门，现场可取票。")
    good = tools.memory_write(cfg, "episodic", "观演安排", "看话剧时我会坐在过道旁。")
    tools.memory_write(cfg, "episodic", "订票记录", "电影票的座位号印在票根上。")

    class Backend:
        model_name = "fixture"

        def embed_query(self, question):
            return [0, 1, 0] if "偏好" in question else [1, 0, 0]

        def embed_documents(self, docs):
            vectors = []
            for doc in docs:
                x, y = (0.65, 0.63) if "过道" in doc else (0.66, 0.48)
                vectors.append([x, y, (1 - x*x - y*y) ** 0.5])
            return vectors

    cfg.embedding.enabled = True
    cfg.embedding.min_score = 0.35
    backend = Backend()
    embeddings.sync_embeddings(cfg, backend=backend)
    monkeypatch.setattr(embeddings, "cached_local_backend", lambda _: backend)
    result = activate(cfg, "剧院订票帮我挑个座位", "选剧场座位有什么个人偏好")
    assert [h["id"] for h in result["hits"]] == [good["id"]]


def test_slow_cold_start_does_not_queue_repeated_loads(memory_cfg, monkeypatch):
    from threading import Event

    cfg = memory_cfg
    cfg.embedding.enabled = True
    started, release = Event(), Event()
    calls = []

    class Cold(embeddings.LocalFastEmbedBackend):
        def _model(self, *, wait=False):
            calls.append(True)
            started.set()
            release.wait(5)
            raise ValueError("缺少模型文件")

    backend = Cold("slow", cfg.memory_repo, local_files_only=True)
    monkeypatch.setattr(embeddings, "cached_local_backend", lambda _: backend)
    try:
        assert embeddings.activation_backend(cfg) is None
        assert started.is_set()
        assert embeddings.activation_backend(cfg) is None
    finally:
        release.set()
        embeddings._REFRESH_POOL.submit(lambda: None).result(timeout=3)
    assert len(calls) == 1


def test_avoid_weak_single_word_and_ambiguous_person(memory_cfg):
    cfg = memory_cfg
    tools.memory_write(cfg, "episodic", "偏好", "姑姑爱陶艺体验。")
    assert not activate(cfg, "给叔叔过寿", "陶艺体验", subject="叔叔")["hits"]
    assert not activate(cfg, "明天是否下雨", "偏好")["hits"]


def test_exact_original_still_works_when_expansion_is_unhelpful(memory_cfg):
    n = tools.memory_write(memory_cfg, "episodic", "自带物品", "水彩课程用冷压纸。")
    assert activate(memory_cfg, "水彩课程", "开课时间和课前准备")["hits"][0]["id"] == n["id"]


def test_subject_is_an_identity_not_a_prefix(memory_cfg):
    tools.memory_write(memory_cfg, "episodic", "美术课程", "Anna喜欢陶艺体验。")
    assert not activate(memory_cfg, "Ann想上课", "陶艺体验", subject="Ann")["hits"]


def test_subject_filter_precedes_shortlist(memory_cfg):
    for i in range(14):
        tools.memory_write(memory_cfg, "episodic", "陶艺体验", f"其他人{i}报名陶艺体验。", salience=1.0)
    good = tools.memory_write(memory_cfg, "episodic", "课程", "Ann想试试陶艺体验。", salience=0.1)
    hits = activate(memory_cfg, "周末上课", "陶艺体验", subject="Ann")["hits"]
    assert [entry["id"] for entry in hits] == [good["id"]]


def test_cross_project_provenance_is_not_dropped(memory_cfg):
    from personal_memory.storage.repo import write_episodic_note_with_bytes

    write_episodic_note_with_bytes(memory_cfg.memory_repo, "合并", "茶叶包装防潮用纸罐。",
                                   source_agent="monthly-dream", extra_meta={"source_projects": ["北仓", "南仓"]})
    hit, = activate(memory_cfg, "寄茶叶", "茶叶包装防潮", project="北仓")["hits"]
    assert hit["source_projects"] == ["北仓", "南仓"]
    unscoped, = activate(memory_cfg, "寄茶叶", "茶叶包装防潮")["hits"]
    assert unscoped["source_projects"] == ["北仓", "南仓"]


def test_nonmatching_subject_sentence_cannot_supply_a_hint(memory_cfg):
    tools.memory_write(memory_cfg, "episodic", "亲友", "Ann喜欢看书。Anna喜欢陶艺体验。")
    assert not activate(memory_cfg, "周末的活动", "陶艺体验", subject="Ann")["hits"]


def test_one_incidental_word_and_weak_semantic_scores_are_not_two_independent_clues(memory_cfg, monkeypatch):
    cfg = memory_cfg
    tools.memory_write(cfg, "episodic", "缝纫课", "作业要拍缝线收尾的一段。")

    class Weak:
        model_name = "weak"

        def embed_documents(self, docs):
            return [[1, 0] for _ in docs]

        def embed_query(self, text):
            x = 0.51 if "摩擦" in text else 0.45
            return [x, (1 - x*x) ** 0.5]

    cfg.embedding.enabled = True
    backend = Weak()
    embeddings.sync_embeddings(cfg, backend=backend)
    monkeypatch.setattr(embeddings, "cached_local_backend", lambda _: backend)
    assert not activate(cfg, "写一段小朋友听得懂的科普", "摩擦后为何梳子吸纸屑")["hits"]


def test_cold_model_cannot_block_first_activation(memory_cfg, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    cfg = memory_cfg
    tools.memory_write(cfg, "episodic", "制作提醒", "陶艺体验记得带围裙。")
    tools.memory_search(cfg, "陶艺体验")
    cfg.embedding.enabled = True
    cfg.embedding.model = "delayed"
    started, release = Event(), Event()

    class Cold(embeddings.LocalFastEmbedBackend):
        def _model(self, *, wait=False):
            started.set()
            release.wait(5)
            raise ValueError("本地模型未完成初始化")

    backend = Cold("delayed", cfg.memory_repo, local_files_only=True)
    monkeypatch.setattr(embeddings, "cached_local_backend", lambda _: backend)
    from personal_memory.index import open_db

    with open_db(cfg) as conn:
        conn.execute("INSERT INTO embedding_cache_profile VALUES (1, 'local:delayed', 2)")
        conn.execute("""INSERT INTO document_embeddings SELECT id, 'local:delayed', 2, zeroblob(8),
                        content_sha256, '' FROM documents""")
    with ThreadPoolExecutor(1) as pool:
        try:
            future = pool.submit(activate, cfg, "陶艺体验", "携带物品")
            assert started.wait(3)
            reply = future.result(timeout=2)
            assert "围裙" in reply["hits"][0]["snippet"]
            assert reply["retrieval"] == "lexical"
        finally:
            release.set()


def test_common_family_reference_preserves_applicable_sentences(memory_cfg):
    cfg = memory_cfg
    tools.memory_write(cfg, "episodic", "家中电子设备",
                       "爸爸喜欢用平板下棋。给他设置时，桌面只留棋盘。妈妈则用平板看剧。")
    tools.memory_write(cfg, "episodic", "借用", "朋友的爸爸平板下棋要两种软件。")
    found = activate(cfg, "我爸想在平板上下棋", "怎么设置平板桌面", subject="我爸")
    assert len(found["hits"]) == 1
    assert "只留棋盘" in found["hits"][0]["snippet"]
    assert "看剧" not in found["hits"][0]["snippet"]


def test_subject_alone_is_not_evidence(memory_cfg):
    tools.memory_write(memory_cfg, "episodic", "美术", "小林喜欢水彩。")
    assert not activate(memory_cfg, "小林今晚的饮食建议", "小林", subject="小林")["hits"]


def test_family_evidence_reaches_consequence_after_comma(memory_cfg):
    tools.memory_write(memory_cfg, "episodic", "家中设备",
                       "爸爸下棋时只用一款应用，广告太多容易误点。以后帮他布置平板，我定的是主屏只留一个图标。")
    hit, = activate(memory_cfg, "想给我爸布置下棋的平板", "他怎么操作", subject="我爸")["hits"]
    assert "主屏只留一个图标" in hit["snippet"]
    assert not hit["snippet"].endswith("，")


def test_dont_inherit_another_family_preference_after_comma(memory_cfg):
    tools.memory_write(memory_cfg, "episodic", "家中设备", "爸爸喜欢下棋，妈妈喜欢陶艺课程。")
    assert not activate(memory_cfg, "周末安排", "陶艺课程", subject="我爸")["hits"]


def test_parallel_clauses_about_different_people(memory_cfg):
    tools.memory_write(memory_cfg, "episodic", "艺术", "Ann 喜欢摄影，Anna 喜欢陶艺体验。")
    assert not activate(memory_cfg, "周末活动", "陶艺体验", subject="Ann")["hits"]


def test_outdated_project_details_cannot_crowd_out_current_evidence(memory_cfg):
    cfg = memory_cfg
    for i in range(11):
        doc = tools.memory_write(cfg, "project", "瓷器防震", "瓷器防震旧规范。", project=f"旧项目{i}")
        tools.memory_correct(cfg, doc["id"], "supersede", new_content="只寄布艺。")
    good = tools.memory_write(cfg, "project", "寄件", "瓷器防震用气泡垫。", project="新库", salience=0.1)
    result = activate(cfg, "周五发货", "瓷器防震")
    assert [h["id"] for h in result["hits"]] == [good["id"]]


def test_over_budget_change_cannot_leave_only_the_old_decision(memory_cfg):
    cfg = memory_cfg
    tools.memory_write(cfg, "episodic", "寄件", "发货凭证用纸质版。")
    new = tools.memory_write(cfg, "inbox", "调整", "发货凭证改用电子版。" + "说明。" * 85)
    assert activate(cfg, "准备寄件", "发货凭证", top_k=1)["hits"][0]["id"] == new["id"]
    cfg.search.search_max_tokens = 240
    result = activate(cfg, "准备寄件", "发货凭证")
    assert tools._estimate_tokens(result) <= 240
    assert result["budget_truncated"] and not result["hits"]
    assert result["total_returned"] == 0


@pytest.mark.parametrize("question,topic,project", [
    ("发货凭证还是用纸质版吗", "发货凭证", ""), ("凭证", "凭证", "北仓"),
])
def test_question_about_old_value_or_short_topic_keeps_the_new_change(memory_cfg, question, topic, project):
    tools.memory_write(memory_cfg, "episodic", topic, topic + "用纸质版。", salience=1, project=project)
    new = tools.memory_write(memory_cfg, "inbox", "调整", topic + "改用电子版。", salience=0.1, project=project)
    hit, = activate(memory_cfg, "准备寄件", question, top_k=1, project=project)["hits"]
    assert hit["id"] == new["id"] and "电子版" in hit["snippet"]
    assert hit["matched_by"] == ["next_step"]


def test_project_short_topic_old_value_question_keeps_new_change(memory_cfg):
    cfg = memory_cfg
    scope = {"project": "北仓"}
    tools.memory_write(cfg, "episodic", "日报", "日报用甲。", **scope)
    new = tools.memory_write(cfg, "inbox", "调整", "日报改用乙。", **scope)
    question = "日报还是用甲吗"
    ordinary, = tools.memory_search(cfg, question, top_k=1, **scope)["hits"]
    focused, = activate(cfg, "整理日报", question, top_k=1, **scope)["hits"]
    assert ordinary["id"] == focused["id"] == new["id"]
    assert "乙" in ordinary["snippet"] and "甲" not in ordinary["snippet"]


def test_statement_with_a_late_qualification_does_not_displace_formal_decision(memory_cfg):
    cfg = memory_cfg
    current = tools.memory_write(cfg, "episodic", "寄件", "发货凭证用纸质版。")
    tools.memory_write(cfg, "inbox", "调整", "发货凭证改用电子版。" + "说明。" * 85 + "只是建议，尚未决定。")
    hit, = activate(cfg, "准备寄件", "发货凭证", top_k=1)["hits"]
    assert hit["id"] == current["id"]


def test_shared_long_prefix_cannot_move_a_correction_to_another_topic(memory_cfg):
    cfg = memory_cfg
    current = tools.memory_write(cfg, "episodic", "包装", "陶瓷展品运输包装用木箱。", salience=0.1)
    old = tools.memory_write(cfg, "episodic", "保险", "陶瓷展品运输保险买甲险。")
    tools.memory_correct(cfg, old["id"], "supersede", new_content="陶瓷展品运输保险改买乙险。")
    hit, = activate(cfg, "准备寄件", "陶瓷展品运输包装", top_k=1)["hits"]
    assert hit["id"] == current["id"]


@pytest.mark.parametrize("gap", ["", "说明。" * 100 + "\n"])
def test_background_topic_cannot_borrow_a_change_from_another_sentence(memory_cfg, gap):
    cfg = memory_cfg
    current = tools.memory_write(cfg, "episodic", "寄件", "发货凭证用纸质版。", project="北仓")
    tools.memory_write(cfg, "inbox", "发货凭证", "发货凭证的背景。" + gap + "包装材料改用气泡垫。", project="北仓")
    hit, = activate(cfg, "准备寄件", "发货凭证", top_k=1, project="北仓")["hits"]
    assert hit["id"] == current["id"]


def test_repeated_topic_locates_actual_change_beyond_the_first_excerpt(memory_cfg):
    cfg = memory_cfg
    tools.memory_write(cfg, "episodic", "寄件", "发货凭证用纸质版。")
    prefix = "发货凭证的背景。" + "说明。" * 180 + "\n"
    new = tools.memory_write(cfg, "inbox", "调整", prefix + "发货凭证改用电子版。")
    hit, = activate(cfg, "准备寄件", "发货凭证", top_k=1)["hits"]
    assert hit["id"] == new["id"] and "改用电子版" in hit["snippet"]
    assert hit["match_offset"] >= len(prefix)
    assert "电子版" in tools.memory_read(cfg, new["id"], offset=hit["match_offset"])["content"]


def test_short_manual_correction_uses_only_current_text_as_evidence(memory_cfg):
    cfg = memory_cfg
    tools.memory_write(cfg, "episodic", "包装", "茶叶包装防潮用纸袋。")
    old = tools.memory_write(cfg, "inbox", "寄件", "小林的茶叶包装防潮改用铝罐。")
    fixed = tools.memory_correct(cfg, old["id"], "supersede", new_content="用陶罐。")
    hit, = activate(cfg, "准备寄件", "茶叶包装防潮还是用纸袋吗", top_k=1)["hits"]
    assert hit["id"] == fixed["replacement_id"] and hit["snippet"] == "用陶罐。"
    assert hit["match_offset"] == 0 and "铝罐" not in str(hit)
    assert not activate(cfg, "准备寄件", "茶叶包装防潮", subject="小林")["hits"]


def test_exact_short_next_step_wins_over_unrelated_task_change_within_project(memory_cfg):
    current = tools.memory_write(memory_cfg, "episodic", "寄送", "凭证用纸质版。", project="北仓")
    tools.memory_write(memory_cfg, "inbox", "包装", "茶叶包装防潮改用铝罐。", project="北仓")
    hit, = activate(memory_cfg, "茶叶包装防潮", "凭证", top_k=1, project="北仓")["hits"]
    assert hit["id"] == current["id"]


def test_unscoped_short_next_step_cannot_displace_an_exact_task_change(memory_cfg):
    tools.memory_write(memory_cfg, "episodic", "寄送", "凭证用纸质版。", project="北仓")
    change = tools.memory_write(memory_cfg, "inbox", "包装", "茶叶包装防潮改用铝罐。", project="南仓")
    hit, = activate(memory_cfg, "茶叶包装防潮", "凭证", top_k=1)["hits"]
    assert hit["id"] == change["id"]


def test_unscoped_short_next_step_does_not_promote_pending_notes(memory_cfg):
    tools.memory_write(memory_cfg, "inbox", "调整", "凭证改用电子版。", project="北仓")
    assert not activate(memory_cfg, "准备寄件", "凭证")["hits"]
