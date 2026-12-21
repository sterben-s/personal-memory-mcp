"""五层主链路骨架的隔离验收。"""

import pytest

from personal_memory.cognition import CognitivePipeline, Evidence
from personal_memory.preferences import PreferenceSession, PreviewError, extract_history, interpret_tasks


def turn(sid, text, role="user"):
    return {"id": sid, "role": role, "text": text}


def make_request(history, text="时间充足，这局怎么选？", *, task_id="task-a", topic="模式",
                 current="", owner="self", alternatives=()):
    task = {"id": task_id, "text": text}
    query = {"id": task_id, "owner": owner, "topic": topic, "current": current,
             "facts": {}, "alternatives": [{"topic": name, "facts": {}} for name in alternatives]}
    request, = interpret_tasks(history, [task], [query])
    return request


def test_pipeline_runs_all_layers_without_claiming_prediction_or_execution():
    source = turn("u1", "正式局平时选合作模式。")
    history = extract_history([source], [{
        "source": "u1", "quote": source["text"], "owner": "self", "topic": "模式",
        "value": "选合作模式", "scope": "habit", "when": [], "replaces": [], "needs": [],
    }])
    result = CognitivePipeline(PreferenceSession(history)).run(
        "时间充足，这局怎么选？",
        evidence=[Evidence("u1", "正式局平时选合作模式。")],
        preference_request=make_request(history), task_id="task-a",
        motivation_hypotheses=["可能重视稳定的开局方式"],
    )
    assert [layer.layer for layer in result.layers] == ["L1", "L2", "L3", "L4", "L5"]
    assert [layer.status for layer in result.layers] == ["ready", "ready", "hypothesis_only", "not_ready", "route_only"]
    assert result.answer_mode == "apply_preference"
    assert result.executable is False


def test_pipeline_without_preference_still_returns_explicit_skeleton_states():
    result = CognitivePipeline().run("安排一个普通任务")
    assert result.layers[0].status == "empty"
    assert result.layers[1].status == "unavailable"
    assert result.answer_mode == "ordinary"
    assert result.executable is False


def test_pipeline_can_explicitly_end_preference_task_after_returning_route():
    source = turn("u1", "正式局平时选合作模式。")
    history = extract_history([source], [{
        "source": "u1", "quote": source["text"], "owner": "self", "topic": "模式",
        "value": "选合作模式", "scope": "habit", "when": [], "replaces": [], "needs": [],
    }])
    session = PreferenceSession(history)
    pipeline = CognitivePipeline(session)
    result = pipeline.run(
        "时间充足，这局怎么选？",
        preference_request=make_request(history), task_id="task-a", end_task=True,
    )

    assert result.answer_mode == "apply_preference"
    assert session.task_id is None


def test_pipeline_keeps_current_override_for_same_task_then_clears_it():
    source = turn("u1", "正式局平时选合作模式。")
    history = extract_history([source], [{
        "source": "u1", "quote": source["text"], "owner": "self", "topic": "模式",
        "value": "选合作模式", "scope": "habit", "when": [], "replaces": [], "needs": [],
    }])
    session = PreferenceSession(history)
    pipeline = CognitivePipeline(session)

    initial = make_request(history, "这一局改用对抗模式。", current="改用对抗模式")
    current = pipeline.run(initial.text, preference_request=initial, task_id=initial.id)
    follow = make_request(history, "那就按刚才的安排继续。")
    follow_up = pipeline.run(follow.text, preference_request=follow, task_id=follow.id, carry_current=True)
    next_game = make_request(history, "新一局时间充足，怎么选？", task_id="task-b")
    finished = pipeline.run(next_game.text, preference_request=next_game, task_id=next_game.id,
                            carry_current=True, end_task=True)

    assert current.answer_mode == "respect_current"
    assert follow_up.answer_mode == "respect_current"
    assert dict(follow_up.layers[1].details)["carried_current"] is True
    assert follow_up.answer_input["task"] == follow.text
    assert follow_up.answer_input["action"] == "CURRENT"
    assert follow_up.answer_input["choices"] == ["改用对抗模式"]
    assert finished.answer_mode == "apply_preference"
    assert finished.answer_input["choices"] == ["选合作模式"]
    assert session.task_id is None


@pytest.fixture
def exports():
    turns = [turn("u1", "我的报价单平时导出为 PDF。"), turn("u2", "我的内部报告平时导出为 Markdown。")]
    history = extract_history(turns, [
        {"source": row["id"], "quote": row["text"], "owner": "self", "topic": topic,
         "value": value, "scope": "habit", "when": [], "replaces": []}
        for row, topic, value in zip(turns, ("报价单", "内部报告"), ("PDF", "Markdown"), strict=True)
    ])
    pipeline = CognitivePipeline(PreferenceSession(history))
    first = make_request(history, "这次报价单用 Excel。", topic="报价单", current="Excel")
    pipeline.run(first.text, preference_request=first, task_id=first.id)
    return pipeline, history


def test_override_only_follows_its_own_topic_and_owner(exports):
    pipeline, history = exports
    report = make_request(history, "内部报告呢？", topic="内部报告")
    result = pipeline.run(report.text, task_id=report.id, preference_request=report, carry_current=True)
    assert result.answer_input["choices"] == ["Markdown"]
    assert not dict(result.layers[1].details)["carried_current"]

    for owner in ("other", "unknown"):
        other = make_request(history, "同事的报价单不要 Excel。", topic="报价单", owner=owner)
        result = pipeline.run(other.text, task_id=other.id, preference_request=other, carry_current=True)
        assert result.answer_input["action"] == "NONE" and not result.answer_input["choices"]
        assert not dict(result.layers[1].details)["carried_current"]

    back = make_request(history, "我的报价单接着用刚才的格式。", topic="报价单")
    result = pipeline.run(back.text, task_id=back.id, preference_request=back, carry_current=True)
    assert result.answer_input["choices"] == ["Excel"]


def test_ambiguous_follow_up_cannot_be_resolved_by_an_unrelated_override(exports):
    pipeline, history = exports
    ambiguous = make_request(history, "那这份文件呢？", topic="", alternatives=("报价单", "内部报告"))
    result = pipeline.run(ambiguous.text, task_id=ambiguous.id, preference_request=ambiguous, carry_current=True)
    assert result.answer_mode == "clarify"
    assert result.answer_input["action"] == "ASK"
    assert not dict(result.layers[1].details)["carried_current"]
    identified = make_request(history, "说的是报价单。", topic="报价单")
    confirmed = pipeline.run(identified.text, task_id=identified.id, preference_request=identified, carry_current=True)
    assert confirmed.answer_input["choices"] == ["PDF"]


@pytest.mark.parametrize("carry", [True, False])
def test_veto_of_default_is_not_forgotten_when_the_user_only_adds_context(exports, carry):
    pipeline, history = exports

    def ask(text, current="", **flags):
        req = make_request(history, text, topic="报价单", current=current)
        return pipeline.run(text, task_id=req.id, preference_request=req, carry_current=carry, **flags).answer_input

    assert ask("报价单这次用 PDF。", "PDF")["action"] == "CURRENT"
    assert ask("这次不要 PDF 了。")["action"] == "ASK"
    again = ask("补充一下，客户在外地。")
    assert again["action"] == "ASK" and not again["choices"]
    assert ask("那就用 Excel。", "Excel")["choices"] == ["Excel"]
    assert ask("我重新确认了，改回 PDF。", "PDF")["choices"] == ["PDF"]
    assert ask("还是不要 PDF。", end_task=True)["action"] == "ASK"
    assert ask("另一个客户的报价单呢？")["choices"] == ["PDF"]


def test_single_clause_change_excludes_only_the_rejected_format(exports):
    pipeline, history = exports
    text = "这次不要 PDF 改用 Excel。"
    request, = interpret_tasks(history, [{"id": "task-a", "text": text}], [{
        "id": "task-a", "topic": "报价单", "owner": "self", "facts": {},
        "current": "Excel", "exclude": ["不要 PDF"],
    }])
    result = pipeline.run(text, task_id=request.id, preference_request=request)
    assert result.answer_input["action"] == "CURRENT"
    assert result.answer_input["choices"] == ["Excel"]
    follow = make_request(history, "这张报价单还是刚才的格式。", topic="报价单")
    result = pipeline.run(follow.text, task_id=follow.id, preference_request=follow, carry_current=True)
    assert result.answer_input["choices"] == ["Excel"]


@pytest.mark.parametrize("text", ["不要改用 Excel。", "不要再改用 Excel。", "不要把格式改为 Excel。"])
def test_negated_change_is_not_a_request_for_the_new_format(exports, text):
    pipeline, history = exports
    req = make_request(history, text, topic="报价单", current="Excel")
    result = pipeline.run(text, task_id=req.id, preference_request=req)
    assert result.answer_mode == "clarify"
    assert not result.answer_input["choices"]


def test_mismatched_question_cannot_change_or_end_active_task(exports):
    pipeline, history = exports
    stale = make_request(history, "报价单临时用图片。", topic="报价单", current="图片")
    with pytest.raises(PreviewError):
        pipeline.run("内部报告呢？", task_id=stale.id, preference_request=stale, end_task=True)
    follow = make_request(history, "我的报价单继续。", topic="报价单")
    result = pipeline.run(follow.text, task_id=follow.id, preference_request=follow, carry_current=True)
    assert result.answer_input["choices"] == ["Excel"]


@pytest.mark.parametrize("boundary", [{"task_id": "task-a", "end_task": True}, {"task_id": "task-b"}])
def test_boundary_without_a_preference_question_prevents_reuse(exports, boundary):
    pipeline, history = exports
    pipeline.run("好的，收尾。", **boundary)
    again = make_request(history, "再做一份报价单。", topic="报价单")
    result = pipeline.run(again.text, task_id=again.id, preference_request=again, carry_current=True)
    assert dict(result.layers[1].details)["started_new_task"]
    assert result.answer_input["choices"] == ["PDF"]
