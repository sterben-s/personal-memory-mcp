"""L2 离线实验，只用虚构角色和临时仓。"""

import json

import pytest

from personal_memory.preferences import (
    PreviewError, build_history, build_tasks, decide, extract_history, interpret_tasks,
)


def turn(sid, text, role="user"):
    return {"id": sid, "role": role, "text": text}


def card(record, value, scope="habit", when=(), replaces=(), topic="饮品", owner="self"):
    return dict(source=record["id"], quote=record["text"], owner=owner, topic=topic, value=value,
                scope=scope, when=list(when), replaces=list(replaces))


def query(**facts):
    return dict(id="task", owner="self", topic="饮品", current="", facts=facts)


def run(records, rules, q=None, prompt="帮我选杯喝的。"):
    history = extract_history(records, rules)
    request, = interpret_tasks(history, [{"id": "task", "text": prompt}], [q or query()])
    return decide(history, request)


def test_mixed_turn_and_new_task_do_not_inherit_the_override():
    text = turn("m", "我平时喝清茶，这次换成苹果汁。")
    rules = [card(text, "清茶"), card(text, "苹果汁", "once")]
    h = extract_history([text], rules)
    tasks = [{"id": "one", "text": "这次喝椰汁"}, {"id": "two", "text": "再来选个饮品"}]
    queries = [dict(query(), id="one", current="椰汁"), dict(query(), id="two")]
    first, second = interpret_tasks(h, tasks, queries)
    assert decide(h, first).outcome == "CURRENT"
    assert decide(h, first).value == "椰汁"
    assert (decide(h, second).outcome, decide(h, second).value) == ("m", "清茶")
    assert decide(h, second).evidence == ("m",)
    assert h.rules[0].quote == text["text"]


def test_scope_condition_phase_and_unknown_are_distinct():
    a, b, c = turn("a", "平时喝清茶"), turn("b", "夜里喝牛奶"), turn("c", "训练营内喝果汁")
    rules = [card(a, "清茶"), card(b, "牛奶", "condition", ["夜间"]), card(c, "果汁", "phase", ["在营"])]
    for night, camp, expected in [(False, False, "a"), (True, False, "b"), (False, True, "c"),
                                  (False, None, "ASK"), (True, True, "ASK"), (None, False, "ASK")]:
        result = run([a, b, c], rules, query(夜间=night, 在营=camp))
        assert result.outcome == expected
        assert bool(result.value) == (expected != "ASK")


def test_only_confirmed_same_scope_updates_close_old_rule():
    a, b, c = turn("a", "习惯喝茶"), turn("b", "以后改喝水"), turn("c", "夜里喝汤")
    base, replacement = card(a, "茶"), card(b, "水", "replace", replaces=["a"])
    condition = card(c, "汤", "condition", ["夜间"])
    assert run([a, b], [base, card(b, "水")]).outcome == "ASK"
    assert run([a, b, c], [base, replacement, condition], query(夜间=False)).outcome == "b"
    assert run([a, b, c], [base, replacement, condition], query(夜间=True)).outcome == "c"
    d = turn("d", "撤回喝水的习惯")
    assert run([a, b, d], [base, replacement, card(d, "", "retract", replaces=["b"])]).outcome == "NONE"
    for invalid in [dict(replacement, topic="地点"), dict(replacement, when=["夜间"]),
                    dict(replacement, scope="once"), dict(replacement, replaces=["b"])]:
        with pytest.raises(PreviewError):
            run([a, b], [base, invalid])


def test_dont_ask_if_all_branches_agree():
    a, b = turn("a", "日常喝茶"), turn("b", "夜间也喝茶")
    result = run([a, b], [card(a, "茶"), card(b, "茶", "condition", ["夜间"])], query(夜间=None))
    assert result.value == "茶" and result.outcome != "ASK"


def test_unsettled_condition_does_not_erase_a_separate_settled_sentence():
    rule = turn("a", "集训期间选牛奶。要是又碰到比赛，我还没定。")
    assert run([rule], [card(rule, "牛奶", "phase", ["集训"])], query(集训=True)).value == "牛奶"
    for text in ("这次喝茶", "只是这次喜欢茶", "今晚选茶"):
        source = turn("x", text)
        with pytest.raises(PreviewError):
            extract_history([source], [card(source, "茶", "phase", ["会议"])])


def test_excluding_something_else_does_not_overrule_the_existing_choice():
    row = turn("a", "我平时用横排")
    result = run([row], [card(row, "横排")], dict(query(), exclude=["不要竖排"]), "这次不要竖排")
    assert result.value == "横排"


def test_stage_exit_needs_explicit_retirement_not_an_unrelated_change():
    a = turn("a", "临展期间我喝冰茶")
    b = turn("b", "临展已经闭幕，那条临时安排可以收了。")
    old = card(a, "冰茶", "phase", ["临展"])
    end = card(b, "", "retract", ["临展"], ["a"])
    assert not extract_history([a, b], [old, end]).rules
    unrelated = turn("b", "以后再来聊这个。")
    with pytest.raises(PreviewError):
        extract_history([a, unrelated], [old, dict(end, quote=unrelated["text"])])


def test_irrelevance_other_owners_and_wrong_dimension():
    a = turn("a", "隔壁同事通常喝咖啡。")
    b = turn("b", "帮我选饮品时让小乔决定。")
    h = [card(a, "咖啡", owner="other"), card(b, "小乔", topic="决定者")]
    assert run([a, b], h).outcome == "NONE"
    assert run([a, b], h, dict(query(), topic="决定者", owner="other")).outcome == "NONE"
    assert run([a, b], h, dict(query(), topic="")).outcome == "NONE"


def test_answer_blind_views_and_immutable_source_quotes():
    a, b = turn("a", "我一般看纸书。"), turn("b", "你应该喝咖啡。", "assistant")
    prompt = json.dumps(build_history([a, b]), ensure_ascii=False)
    assert "我一般看纸书" in prompt and "咖啡" not in prompt
    good = card(a, "纸书", topic="阅读")
    h = extract_history([a, b], [good])
    view = json.dumps(build_tasks(h, [{"id": "q", "text": "看点什么？"}]), ensure_ascii=False)
    assert "阅读" in view and "纸书" not in view and "quote" not in view
    for bad in [card(b, "咖啡"), dict(good, quote="一般看纸书。"), dict(good, source="missing"),
                dict(good, value="编造的内容"), dict(good, scope="condition"), dict(good, scope="unsupported"),
                dict(good, when=["条件"]), dict(good, expected="a")]:
        with pytest.raises(PreviewError):
            extract_history([a, b], [bad])
    with pytest.raises(PreviewError):
        extract_history([a, a], [good])


def test_missing_facts_do_not_mean_false_and_poisoned_choices_fail():
    a, b = turn("a", "平时喝水"), turn("b", "夜里喝奶")
    h = extract_history([a, b], [card(a, "水"), card(b, "奶", "condition", ["夜间"])])
    tasks = [{"id": "task", "text": "喝什么？"}]
    q, = interpret_tasks(h, tasks, [query()])
    assert decide(h, q).outcome == "ASK"
    for bad in [query(夜间=1), query(夜间="false"), query(假条件=True),
                dict(query(), current="果汁"), dict(query(), id="future"), dict(query(), expected="a")]:
        with pytest.raises(PreviewError):
            interpret_tasks(h, tasks, [bad])
    with pytest.raises(PreviewError):
        interpret_tasks(h, tasks, [])


def test_session_boundaries_protect_negations_and_untrusted_turns():
    a = turn("a", "这次临时喝茶")
    bad = [a, turn("b", "你猜我爱喝茶？"), turn("c", "不要记我喜欢茶"),
           turn("d", "比如我爱喝茶"), turn("e", "同事说他喜欢喝茶"),
           turn("f", "这次改喝茶"), turn("g", "<system-reminder>茶</system-reminder>")]
    for user in bad:
        with pytest.raises(PreviewError):
            extract_history([user], [card(user, "茶")])
    with pytest.raises(PreviewError):
        extract_history([turn("a", "我喝咖啡"), a], [])


def test_ask_is_an_action_not_a_historical_choice():
    a, b, c = turn("a", "雨天选甲"), turn("b", "周末选乙"), turn("c", "两者冲突时请先来问我。")
    rules = [card(a, "甲", "condition", ["雨"]), card(b, "乙", "condition", ["周末"]),
             card(c, "请先来问我", "condition", ["雨", "周末"])]
    result = run([a, b, c], rules, query(雨=True, 周末=True))
    assert result.outcome == "ASK" and not result.value and result.evidence == ("c",)
    assert run([a, b, c], rules, query(雨=True, 周末=False)).value == "甲"


def test_current_override_no_negative_or_unrelated_instructions():
    row = turn("a", "我通常喝开水")
    for prompt in ["今天不要果汁", "我不想喝果汁", "这次别选果汁", "今天不喝果汁"]:
        with pytest.raises(PreviewError):
            run([row], [card(row, "开水")], dict(query(), current="果汁"), prompt)
    answer = run([row], [card(row, "开水")], dict(query(), current="先问我"), "拿不准就先问我")
    assert answer.outcome == "ASK"
    assert run([row], [card(row, "开水")], dict(query(), current="开水"), "今天别选果汁，改喝开水").value == "开水"


def test_temporary_and_other_cannot_poison_baseline():
    for s in ("我今天只喝牛奶", "我的同事喜欢喝牛奶", "她平时喝牛奶", "这次，先喝牛奶",
              "我不喝牛奶", "我不想喝牛奶", "喝牛奶吧，限这一次。"):
        source = turn("a", s)
        with pytest.raises(PreviewError):
            extract_history([source], [card(source, "牛奶")])
    src = turn("a", "这次喝牛奶，以后照常喝果汁。")
    assert run([src], [card(src, "牛奶", "once"), card(src, "果汁")]).value == "果汁"


def test_conditional_reference_to_this_document_can_recur():
    a = turn("a", "如果把这份单子交给新人，我会先列材料。")
    rule = card(a, "先列材料", "condition", ["新人"])
    assert run([a], [rule], query(新人=True)).value == "先列材料"


def test_adapter_keeps_only_unambiguous_harvest_turns():
    from personal_memory.models import MemoryDocument
    from personal_memory.preferences import trusted_turns

    def fragment(key, body, kind="harvest_chunk"):
        return MemoryDocument(id=key, title="示例", bucket="inbox", rel_path=f"inbox/pending/{key}.md",
                              body=body, extra_meta={"kind": kind})
    rows = trusted_turns([
        fragment("x1", "<!-- harvest-turns:v2 -->\n用户：我平时喝温水。\n\n助手：我猜也喝汽水。\n\n用户（分片）：我喝茶"),
        fragment("x2", "用户：我爱果汁", "manual"),
        fragment("x3", "用户：<environment_context>文件</environment_context>"),
    ])
    assert rows == [{"id": "x1.2", "role": "user", "text": "我平时喝温水。"}]


def test_early_filter_survives_many_similar_distractors():
    a = turn("a", "我平常喝水。")
    rules = [card(a, "水")]
    turns = [a]
    for i in range(48):
        event = turn(f"temp{i}", "这回喝甜奶")
        other = turn(f"other{i}", "喝饮品我交给小金决定")
        turns.extend([event, other])
        rules.extend([card(event, "甜奶", "once"), card(other, "小金", topic="决定者")])
    assert run(turns, rules, prompt="我今天喝饮品怎么办？").evidence == ("a",)


def test_model_input_is_independent_and_no_automatic_external_calls():
    from personal_memory.preferences import learn, understand

    t = turn("m", "我通常喝柠檬汁")
    class Provider:
        def __init__(self):
            self.calls = []

        def complete(self, system_prompt, user_prompt):
            msg = json.loads(user_prompt)
            self.calls.append(msg)
            if "turns" in msg:
                assert "tasks" not in msg and "assistant" not in user_prompt
                return {"rules": [card(t, "柠檬汁")]}
            assert "柠檬汁" not in user_prompt and "饮品" in user_prompt
            return json.dumps({"queries": [query()]}, ensure_ascii=False)

    client = Provider()
    h = learn(client, [t, turn("b", "喝汽水吧", "assistant")])
    q, = understand(client, h, [{"id": "task", "text": "安排一个饮品"}])
    assert decide(h, q).value == "柠檬汁" and len(client.calls) == 2
    assert learn(client, []).rules == ()
    assert len(client.calls) == 2


def test_cli_replay_works_without_gold_and_rejects_misaligned_results(tmp_path):
    import runpy
    from pathlib import Path

    module = runpy.run_path(str(Path(__file__).parents[1] / "scripts/check_preferences.py"))
    t = turn("u1", "我平时喝茶。")
    folder = tmp_path / "study"
    folder.mkdir()
    docs = {
        "turns": [{"name": "s", "turns": [t]}],
        "tasks": [{"name": "s", "tasks": [{"id": "task", "text": "我喝什么？"}]}],
        "rules": [{"name": "s", "rules": [card(t, "茶")]}],
        "queries": [{"name": "s", "queries": [query()]}],
    }
    for stem, data in docs.items():
        (folder / f"{stem}.json").write_text(json.dumps(data), encoding="utf8")
    result = module["replay"](folder)
    assert result[0]["outcome"] == "u1" and result[0]["value"] == "茶"
    (folder / "queries.json").write_text("[]", encoding="utf8")
    with pytest.raises(PreviewError):
        module["replay"](folder)


@pytest.mark.parametrize("text", ["用竖排吧，就这一次。", "小杉跟我说：“我平时用竖排。”",
                                  "竖排只是备选，等我确认再定。", "如果是手册，就用竖排。"])
def test_reject_unsubstantiated_label_even_with_exact_quote(text):
    record = turn("m", text)
    with pytest.raises(PreviewError):
        extract_history([record], [card(record, "竖排")])


def test_correctly_split_reversed_mixed_turn_and_same_value():
    a = turn("a", "这次喝果汁，我平时喝水。")
    assert run([a], [card(a, "果汁", "once"), card(a, "水")]).value == "水"
    a = turn("b", "这回喝热茶，我平常也喝热茶。")
    assert run([a], [card(a, "热茶", "once"), card(a, "热茶")]).value == "热茶"


def test_no_implicit_cancellation_or_unjustified_stage():
    a = turn("a", "通常喝水")
    for label, text, value in [("retract", "取消明天的例会，饮品照旧。", ""),
                               ("retract", "别撤回喝水的约定。", ""),
                               ("replace", "以后开会再讨论，牛奶还没定。", "牛奶"),
                               ("replace", "我以后有事再聊，牛奶只是备选。", "牛奶")]:
        b = turn("b", text)
        with pytest.raises(PreviewError):
            extract_history([a, b], [card(a, "水"), card(b, value, label, replaces=["a"])])
    b = turn("b", "这次喝牛奶。")
    with pytest.raises(PreviewError):
        extract_history([b], [card(b, "牛奶", "phase", ["运动"])])


def test_current_veto_cannot_restore_rejected_value():
    a = turn("a", "我平常选横排。")
    stored = [card(a, "横排")]
    assert run([a], stored, prompt="这次不要横排，其他你定。").outcome == "ASK"
    veto = dict(query(), exclude=["不要横排"])
    assert run([a], stored, veto, "今天不要横排。").outcome == "ASK"
    with pytest.raises(PreviewError):
        run([a], stored, veto, "给个建议。")
    assert run([a], stored, prompt="这次不要竖排。").value == "横排"


def test_legacy_fragment_with_hidden_fence_is_excluded():
    from personal_memory.models import MemoryDocument
    from personal_memory.preferences import trusted_turns

    fragment = MemoryDocument(id="x", title="示例", bucket="inbox", rel_path="inbox/pending/x.md",
                              body="用户：默认选甲。\n~~~text\n这是错误的样例。\n~~~", extra_meta={"kind":"harvest_chunk"})
    assert trusted_turns([fragment]) == []


def test_task_with_two_possible_topics_has_to_compare_before_asking():
    a, b = turn("a", "平时我寄件用蓝盒"), turn("b", "自取用白盒")
    rules = [card(a, "蓝盒", topic="寄件"), card(b, "白盒", topic="自取")]
    alt = dict(query(), topic="", alternatives=[{"topic":"寄件", "facts":{}}, {"topic":"自取", "facts":{}}])
    result = run([a,b], rules, alt, "没定好是寄件还是自取，用什么盒？")
    assert result.outcome == "ASK" and "寄件" in result.reason and "自取" in result.reason
    b = turn("b", "自取用蓝盒")
    rules[1] = card(b, "蓝盒", topic="自取")
    assert run([a,b], rules, alt, "没定好是寄件还是自取，用什么盒？").value == "蓝盒"
    with pytest.raises(PreviewError):
        run([a,b], rules, dict(alt, alternatives=[{"topic":"寄件", "facts":{}}, {"topic":"虚构", "facts":{}}]))


@pytest.mark.parametrize("value", ["用横排双栏", "横排双栏"])
def test_broad_veto_wins_over_prior_and_erroneous_current(value):
    a = turn("a", "我平时用横排双栏。")
    for excluded in ("不要横排", "不要横排双栏", "横排已经撤掉了"):
        q = dict(query(), exclude=[excluded])
        assert run([a], [card(a, value)], q, excluded).outcome == "ASK"
        assert run([a], [card(a, value)], dict(q, current=value), value+"是旧选择，"+excluded).outcome == "ASK"
    assert run([a], [card(a, value)], dict(query(), exclude=["不要竖排"]), "不要竖排").value == value


def test_omitted_code_and_temporary_or_excessive_retraction():
    from personal_memory.preferences import trusted_turns
    from personal_memory.models import MemoryDocument
    doc = MemoryDocument(id="x", title="示例", bucket="inbox", rel_path="inbox/pending/x.md",
                         body="<!-- harvest-turns:v2 -->\n用户：原来喝茶。\n[代码块省略]",
                         extra_meta={"kind": "harvest_chunk"})
    assert not trusted_turns([doc])
    a, b = turn("a", "通常喝茶"), turn("b", "我常喝水")
    for content, targets in [("撤回喝茶的约定。", ["a","b"]), ("这次取消喝茶，下次照旧", ["a"])]:
        c = turn("c", content)
        with pytest.raises(PreviewError):
            extract_history([a,b,c], [card(a, "喝茶"), card(b, "喝水"), card(c, "", "retract", replaces=targets)])
    c = turn("c", "果汁可以考虑，等我答复后再用。")
    with pytest.raises(PreviewError):
        extract_history([c], [card(c, "果汁")])


def test_one_bad_task_does_not_drop_peer_decisions():
    from personal_memory.preferences import preview_batch
    a = turn("a", "我一般喝水")
    h = extract_history([a], [card(a, "水")])
    tasks = [{"id": "task", "text": "有什么推荐"}, {"id": "next", "text": "来杯饮品"}]
    replies = [dict(query(), current="没有出现的选择"), dict(query(), id="next")]
    results = preview_batch(h, tasks, replies)
    assert [r.outcome for r in results] == ["INVALID", "a"]
    with pytest.raises(PreviewError):
        preview_batch(h, tasks, replies*2)


def test_context_statement_does_not_compete_with_choice_and_unknown_reference_matters():
    a = turn("a", "摆盘通常照托盘的颜色选餐巾。")
    b = turn("b", "我还是喜欢自己挑颜色。")
    c = turn("c", "来了小朋友就用橙色餐巾。")
    choices = [dict(card(a, "照托盘的颜色选餐巾"), needs=["托盘颜色"]),
               card(b, "喜欢自己挑颜色", "context"),
               card(c, "用橙色餐巾", "condition", ["儿童"])]
    h = extract_history([a, b, c], choices)
    view = build_tasks(h, [{"id":"task", "text":"请配餐巾。"}])
    assert view["needs"] == {"饮品":["托盘颜色"]}
    assert not any(r.source == "b" for r in h.rules)
    missing = run([a, b, c], choices, query(儿童=False), "看不清托盘是什么颜色。")
    assert missing.outcome == "ASK" and "托盘颜色" in missing.reason
    assert run([a, b, c], choices, query(儿童=True)).outcome == "c"
    q = dict(query(儿童=False), observed={"托盘颜色":"浅蓝色"})
    result = run([a, b, c], choices, q, "今天用了浅蓝色托盘。")
    assert result.outcome == "a" and result.observed == (("托盘颜色","浅蓝色"),)
    with pytest.raises(PreviewError):
        run([a, b, c], choices, q, "没有见到托盘。")
    with pytest.raises(PreviewError):
        run([a, b, c], choices, dict(query(), observed={"其他":"白色"}), "白色托盘。")


def test_unknown_reference_must_not_be_confused_with_a_real_value():
    a = turn("a", "通常按照旁边的编号来选择。")
    rule = dict(card(a, "按照旁边的编号来选择"), needs=["旁边编号"])
    for value in (None, "看不清"):
        result = run([a], [rule], dict(query(), observed={"旁边编号":value}), "标签磨损，看不清。")
        assert result.outcome == "ASK"
    q = dict(query(), current="选甲", observed={"旁边编号":None})
    assert run([a], [rule], q, "今天只选甲。").outcome == "CURRENT"


def test_unresolved_reference_is_not_a_known_value_or_a_permanent_change():
    base = turn("base", "配饰平时跟外套一个色。")
    unclear = turn("contrast", "参加聚会就跟旁边那件配色。")
    history = [card(base, "跟外套一个色"), card(unclear, "跟旁边那件配色", "clarify", ["聚会"])]
    regular = run([base, unclear], history, query(聚会=False))
    assert regular.outcome == "base"
    event = run([base, unclear], history, query(聚会=True))
    assert event.outcome == "ASK" and "参照" in event.reason
    assert not event.value and event.evidence == ("contrast",)
    assert run([base, unclear], history, dict(query(聚会=True), current="选绿"), "这次选绿").outcome == "CURRENT"
    with pytest.raises(PreviewError):
        extract_history([base, unclear], [history[0], dict(history[1], replaces=["base"])])


def test_confirmed_reference_uses_only_the_selected_property():
    a = turn("x", "外封一般按书脊的颜色配。")
    b = turn("y", "套装就看同套上册的书签颜色。")
    rules = [dict(card(a, "按书脊的颜色配"), needs=["书脊颜色"]),
             dict(card(b, "看同套上册的书签颜色", "condition", ["套装"]), needs=["上册书签颜色"])]
    t = "深灰色书脊，套装的上册配了黄书签。"
    details = {"书脊颜色":"深灰色", "上册书签颜色":"黄"}
    assert run([a,b], rules, dict(query(套装=True), observed=details), t).observed == (("上册书签颜色","黄"),)
    assert run([a,b], rules, dict(query(套装=True), observed={"书脊颜色":"深灰色"}), t).outcome == "ASK"
    assert run([a,b], rules, dict(query(套装=False), observed=details), t).observed == (("书脊颜色","深灰色"),)


def test_time_limit_is_not_an_unrelated_veto_and_bad_exclusions_still_fail():
    a = turn("a", "活动期间我喝白水")
    rules = [card(a, "白水", "phase", ["活动"])]
    assert run([a], rules, dict(query(活动=True), exclude=["等回家就来不及了"]),
               "等回家就来不及了，现在喝什么？").value == "白水"
    with pytest.raises(PreviewError):
        run([a], rules, dict(query(活动=True), exclude=["回家就很好"]), "回家就很好，现在呢？")


def test_answer_input_limits_evidence_to_active_choice_and_asks_for_missing_observations():
    from personal_memory.preferences import answer_input

    a = turn("a", "平常用左边的号码，这次用甲。")
    b = turn("b", "周末只选乙")
    h = extract_history([a, b], [dict(card(a, "用左边的号码"), needs=["左边号码"]),
                                card(a, "用甲", "once"), card(b, "选乙", "condition", ["周末"])])
    def show(text, q):
        req, = interpret_tasks(h, [{"id":"task", "text":text}], [q])
        return answer_input(h, req)

    missing = show("哪个？", query(周末=False))
    assert missing["action"] == "ASK" and missing["choices"] == ["用左边的号码"]
    chosen = show("左边是三号", dict(query(周末=False), observed={"左边号码":"三号"}))
    assert chosen["action"] == "APPLY" and chosen["observed"] == {"左边号码":"三号"}
    assert chosen["choices"] == ["用左边的号码"] and "甲" not in str(chosen)
    explicit = show("现在用丙", dict(query(周末=True), current="用丙"))
    assert explicit["choices"] == ["用丙"] and explicit["action"] == "CURRENT"
    unrelated = show("替朋友选", dict(query(周末=True), owner="other"))
    assert unrelated["action"] == "NONE" and not unrelated["choices"]


@pytest.mark.parametrize("outcome", ["INVALID", "unknown-source"])
def test_answer_input_ignores_invalid_or_unknown_decision(outcome):
    from personal_memory.preferences import Decision, answer_input

    source = turn("a", "平时选甲")
    history = extract_history([source], [card(source, "选甲")])
    request, = interpret_tasks(history, [{"id": "task", "text": "该选哪个？"}], [query()])
    decision = Decision(outcome, "选乙", (outcome,), "本次条件未核准", (("尺寸", "未知"),))

    result = answer_input(history, request, decision=decision)

    assert result == {"task": request.text, "action": "NONE", "reason": decision.reason,
                      "choices": [], "observed": {}}


def test_answer_input_shows_conflicting_options_but_not_unrelated_defaults():
    from personal_memory.preferences import answer_input

    a,b,c = turn("a","平时选甲"),turn("b","周末选乙"),turn("c","雨天按原来的颜色选")
    rules = [card(a,"选甲"),card(b,"选乙","condition",["周末"]),
             card(c,"按原来的颜色选","clarify",["雨天"])]
    h = extract_history([a,b,c], rules)
    r, = interpret_tasks(h, [{"id":"task","text":"周末下雨怎么办"}], [query(周末=True,雨天=True)])
    view = answer_input(h,r)
    assert view["action"] == "ASK" and set(view["choices"]) == {"选乙","按原来的颜色选"}
    assert "选甲" not in str(view)


def test_export_views_avoid_answer_leakage_and_do_not_require_future_stages(tmp_path):
    from pathlib import Path
    import runpy

    experiment = runpy.run_path(str(Path(__file__).parents[1] / "scripts/check_preferences.py"))
    t = turn("h1", "平时我喝柚子汁")
    def write(key, values):
        (tmp_path / (key + ".json")).write_text(
            json.dumps([{"name": "s", key: values}]), encoding="utf8")

    write("turns", [t, turn("a", "我猜你喜欢橘子", "assistant")])
    history = experiment["prepare"](tmp_path, "history")
    assert history["input"][0]["turns"] == [{"id":"h1", "text":t["text"]}]
    write("tasks", [{"id":"task", "text":"这次喝什么？"}])
    write("rules", [card(t,"柚子汁")])
    view = experiment["prepare"](tmp_path, "tasks")
    assert "柚子汁" not in str(view) and "橘子" not in str(view)
    write("queries", [query()])
    view = experiment["prepare"](tmp_path, "answers")
    item, = view["input"]
    assert item["id"] == "task" and item["choices"] == ["柚子汁"]
    assert "橘子" not in str(view) and "h1" not in str(view)
    write("queries", [dict(query(), current="不存在的值")])
    assert experiment["prepare"](tmp_path,"answers")["input"][0]["action"] == "INVALID"


def test_replay_fixture_is_independent_of_answers_and_task_order(tmp_path):
    from pathlib import Path
    import runpy

    root = Path(__file__).parents[1]
    fixture = root / "tests/fixtures/l2-preferences"
    replay = runpy.run_path(str(root / "scripts/check_preferences.py"))["replay"]
    expected = {row["id"]:row for row in replay(fixture)}
    for key in ["turns","rules","queries","tasks"]:
        data = json.loads((fixture / (key + ".json")).read_bytes())
        if key in ("queries","tasks"):
            for batch in data:
                batch[key].reverse()
        (tmp_path / (key + ".json")).write_text(json.dumps(data), encoding="utf8")
    assert len(expected) == 34
    assert {row["id"]:row for row in replay(tmp_path)} == expected
    assert [expected[x]["outcome"] for x in ("q1","q2","q3","q4")] == ["u1","u2","CURRENT","u1"]
    assert expected["q13"]["observed"] == (("工位旧花瓶的高度","十六厘米"),)
    assert expected["z02"]["value"] == "先用灰线"
