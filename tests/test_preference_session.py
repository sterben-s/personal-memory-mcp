"""L2.3 多轮条件偏好的纯内存会话骨架。"""

import pytest

from personal_memory.preferences import (
    PreviewError,
    PreferenceSession,
    answer_input,
    extract_history,
    interpret_tasks,
)


def turn(sid, text, role="user"):
    return {"id": sid, "role": role, "text": text}


def card(record, value, scope="habit", when=(), replaces=(), topic="模式"):
    return dict(source=record["id"], quote=record["text"], owner="self", topic=topic,
                value=value, scope=scope, when=list(when), replaces=list(replaces))


def request(history, task_id, text, *, current="", short=False):
    task = {"id": task_id, "text": text}
    query = {
        "id": task_id,
        "owner": "self",
        "topic": "模式",
        "current": current,
        "facts": {"时间少于二十分钟": short},
        "exclude": [],
        "alternatives": [],
        "observed": {},
    }
    result, = interpret_tasks(history, [task], [query])
    return result


def make_history():
    base = turn("u1", "正式局平时选合作模式。")
    short = turn("u2", "正式局如果时间少于二十分钟，就用速玩模式。")
    rules = [
        card(base, "选合作模式"),
        card(short, "用速玩模式", "condition", ["时间少于二十分钟"]),
    ]
    return extract_history([base, short], rules)


def test_current_override_can_be_carried_inside_one_task_and_ends_explicitly():
    history = make_history()
    session = PreferenceSession(history)

    first = request(history, "task-a", "这局直接开对抗。", current="开对抗")
    result = session.evaluate(first, task_id="task-a")
    assert result.decision.outcome == "CURRENT"
    assert result.decision.value == "开对抗"
    assert result.carried_current is False

    follow_up = request(history, "task-a", "那就按刚才的决定继续。")
    result = session.evaluate(follow_up, task_id="task-a", carry_current=True)
    assert result.decision.outcome == "CURRENT"
    assert result.decision.value == "开对抗"
    assert result.carried_current is True

    session.finish_task()
    next_task = request(history, "task-b", "新一局时间很充足，怎么选？")
    result = session.evaluate(next_task, task_id="task-b", carry_current=True)
    assert result.decision.value == "选合作模式"
    assert result.carried_current is False


def test_new_task_boundary_clears_override_even_without_finish_call():
    history = make_history()
    session = PreferenceSession(history)
    current = request(history, "task-a", "这局开对抗。", current="开对抗")
    assert session.evaluate(current, task_id="task-a").decision.outcome == "CURRENT"

    new_task = request(history, "task-b", "这局时间很少，怎么选？", short=True)
    result = session.evaluate(new_task, task_id="task-b", carry_current=True)
    assert result.decision.value == "用速玩模式"
    assert result.carried_current is False


def test_session_is_in_memory_only_and_reports_task_transition():
    history = make_history()
    session = PreferenceSession(history)
    first = request(history, "a", "给个建议。")
    second = request(history, "b", "给个建议。")

    one = session.evaluate(first, task_id="a")
    two = session.evaluate(second, task_id="b")
    assert one.task_id == "a" and one.started_new_task is True
    assert two.task_id == "b" and two.started_new_task is True
    assert session.task_id == "b"
    assert not hasattr(session, "path")


def test_request_id_must_match_session_task_id():
    history = make_history()
    session = PreferenceSession(history)
    current = request(history, "request-a", "这局开对抗。", current="开对抗")
    with pytest.raises(PreviewError, match="请求编号与会话任务编号不一致"):
        session.evaluate(current, task_id="caller-b")


def test_reusing_id_after_finish_starts_a_clean_task():
    history = make_history()
    session = PreferenceSession(history)
    current = request(history, "task-a", "这局开对抗。", current="开对抗")
    session.evaluate(current, task_id="task-a")
    session.finish_task()

    new_task = request(history, "task-a", "新一局时间很充足，先按刚才的安排？")
    result = session.evaluate(new_task, task_id="task-a", carry_current=False)
    assert result.started_new_task is True
    assert result.carried_current is False
    assert result.decision.value == "选合作模式"


def test_end_task_clears_state_after_returning_the_decision():
    history = make_history()
    session = PreferenceSession(history)
    current = request(history, "task-a", "这局开对抗。", current="开对抗")

    result = session.evaluate(current, task_id="task-a", end_task=True)
    assert result.decision.value == "开对抗"
    assert session.task_id is None

    follow_up = request(history, "task-a", "继续刚才的安排。")
    result = session.evaluate(follow_up, task_id="task-a", carry_current=True)
    assert result.started_new_task is True
    assert result.carried_current is False
    assert result.decision.value == "选合作模式"


def test_mismatched_request_does_not_mutate_existing_task_state():
    history = make_history()
    session = PreferenceSession(history)
    current = request(history, "task-a", "这局开对抗。", current="开对抗")
    session.evaluate(current, task_id="task-a")

    mismatched = request(history, "other-request", "换一个编号试试。")
    with pytest.raises(PreviewError, match="请求编号与会话任务编号不一致"):
        session.evaluate(mismatched, task_id="caller-b", carry_current=True)

    follow_up = request(history, "task-a", "继续刚才的安排。")
    result = session.evaluate(follow_up, task_id="task-a", carry_current=True)
    assert result.started_new_task is False
    assert result.carried_current is True
    assert result.decision.value == "开对抗"


def test_carried_current_is_used_by_answer_input():
    history = make_history()
    session = PreferenceSession(history)
    current = request(history, "task-a", "这局开对抗。", current="开对抗")
    session.evaluate(current, task_id="task-a")

    follow_up = request(history, "task-a", "继续刚才的安排。")
    carried = session.evaluate(follow_up, task_id="task-a", carry_current=True)
    view = answer_input(history, follow_up, decision=carried.decision)

    assert view["action"] == "CURRENT"
    assert view["choices"] == ["开对抗"]


def test_ask_or_veto_clears_previous_current_override():
    history = make_history()
    session = PreferenceSession(history)
    current = request(history, "task-a", "这局开对抗。", current="开对抗")
    session.evaluate(current, task_id="task-a")

    ask = request(history, "task-a", "先问我是否开对抗。", current="先问我是否开对抗")
    assert session.evaluate(ask, task_id="task-a").decision.outcome == "ASK"

    follow_up = request(history, "task-a", "继续刚才的安排。")
    result = session.evaluate(follow_up, task_id="task-a", carry_current=True)

    assert result.decision.outcome != "CURRENT"
    assert result.decision.value == "选合作模式"


@pytest.mark.parametrize("carry", [True, False])
def test_text_veto_clears_previous_current_override_without_current_field(carry):
    history = make_history()
    session = PreferenceSession(history)
    current = request(history, "task-a", "这局开对抗。", current="开对抗")
    session.evaluate(current, task_id="task-a")

    veto = request(history, "task-a", "不要开对抗，先问清楚再决定。")
    stopped = session.evaluate(veto, task_id="task-a", carry_current=carry)
    assert not stopped.carried_current
    assert stopped.decision.outcome == "ASK"
    assert "开对抗" not in answer_input(history, veto, decision=stopped.decision)["choices"]

    follow_up = request(history, "task-a", "继续刚才的安排。")
    result = session.evaluate(follow_up, task_id="task-a", carry_current=True)
    assert not result.carried_current
    assert result.decision.value == "选合作模式"


def test_veto_blocks_only_one_option_and_only_until_the_task_ends():
    history = make_history()
    session = PreferenceSession(history)
    rejected = request(history, "a", "今天不要合作模式。")
    assert session.evaluate(rejected, task_id="a").decision.outcome == "ASK"
    uncertain = request(history, "a", "剩多久还不清楚。", short=None)
    result = session.evaluate(uncertain, task_id="a")
    view = answer_input(history, uncertain, decision=result.decision)
    assert view["choices"] == ["用速玩模式"]
    assert "conditional_choices" not in view
    short = request(history, "a", "只剩一刻钟。", short=True)
    assert session.evaluate(short, task_id="a").decision.value == "用速玩模式"
    restored = request(history, "b", "新一局时间够。")
    assert session.evaluate(restored, task_id="b").decision.value == "选合作模式"


def test_direct_confirmation_request_stops_carry_even_without_a_new_choice():
    history = make_history()
    session = PreferenceSession(history)
    session.evaluate(request(history, "a", "这局开对抗。", current="开对抗"), task_id="a")
    for text in ("不用问我，继续。", "同事问我比赛时间。"):
        still_active = session.evaluate(request(history, "a", text), task_id="a", carry_current=True)
        assert still_active.carried_current
    paused = session.evaluate(request(history, "a", "先问我再决定。"), task_id="a", carry_current=True)
    assert paused.decision.outcome == "ASK" and not paused.carried_current
    later = session.evaluate(request(history, "a", "现在怎么选？"), task_id="a", carry_current=True)
    assert not later.carried_current


def test_asking_about_a_missing_condition_does_not_reinstate_a_prior_choice():
    history = make_history()
    session = PreferenceSession(history)
    session.evaluate(request(history, "a", "这局开对抗。", current="开对抗"), task_id="a")
    uncertain = request(history, "a", "时间还没定，该怎么选？", short=None)
    assert session.evaluate(uncertain, task_id="a").decision.outcome == "ASK"
    resolved = request(history, "a", "确认了，只剩十五分钟。", short=True)
    follow_up = session.evaluate(resolved, task_id="a", carry_current=True)
    assert not follow_up.carried_current
    assert follow_up.decision.value == "用速玩模式"
