"""L2.3 留出场景。用虚构结构化任务检查阶段、他人意见和事项歧义。"""

from personal_memory.preferences import PreferenceSession, decide, extract_history, interpret_tasks


def turn(sid, text, role="user"):
    return {"id": sid, "role": role, "text": text}


def card(record, value, *, topic="模式", scope="habit", when=(), owner="self"):
    return {
        "source": record["id"],
        "quote": record["text"],
        "owner": owner,
        "topic": topic,
        "value": value,
        "scope": scope,
        "when": list(when),
        "replaces": [],
        "needs": [],
    }


def make_request(history, task_id, text, *, topic, facts=None, current="", alternatives=()):
    task = {"id": task_id, "text": text}
    query = {
        "id": task_id,
        "owner": "self",
        "topic": topic,
        "current": current,
        "facts": facts or {},
        "exclude": [],
        "alternatives": [{"topic": name, "facts": values} for name, values in alternatives],
        "observed": {},
    }
    result, = interpret_tasks(history, [task], [query])
    return result


def test_temporary_override_does_not_cross_phase_or_return_to_old_default():
    base = turn("u1", "平时开局选合作模式。")
    phase = turn("u2", "演示期就用速玩模式，演示结束后再按平时的选法。")
    history = extract_history([
        base,
        phase,
    ], [
        card(base, "选合作模式"),
        card(phase, "用速玩模式", scope="phase", when=("演示期",)),
    ])
    session = PreferenceSession(history)

    current = make_request(history, "task-a", "演示期这局直接开对抗吧。",
                           topic="模式", facts={"演示期": True}, current="直接开对抗吧")
    assert session.evaluate(current, task_id="task-a").decision.outcome == "CURRENT"
    session.finish_task()

    phase_task = make_request(history, "task-b", "现在还是演示期，怎么开？",
                              topic="模式", facts={"演示期": True})
    carried = session.evaluate(phase_task, task_id="task-b", carry_current=True)
    assert carried.started_new_task is True
    assert carried.carried_current is False
    assert carried.decision.value == "用速玩模式"
    session.finish_task()

    ordinary_task = make_request(history, "task-c", "演示结束了，怎么开？",
                                 topic="模式", facts={"演示期": False})
    ordinary = session.evaluate(ordinary_task, task_id="task-c", carry_current=True)
    assert ordinary.decision.value == "选合作模式"
    assert ordinary.carried_current is False


def test_other_persons_opinion_does_not_replace_users_preference():
    self_turn = turn("u1", "我平时喝清茶。")
    other_turn = turn("u2", "我朋友说他喜欢喝咖啡。")
    history = extract_history([
        self_turn,
        other_turn,
    ], [
        card(self_turn, "喝清茶", topic="饮品"),
        card(other_turn, "喜欢喝咖啡", topic="饮品", owner="other"),
    ])
    request = make_request(history, "task-a", "朋友提到了咖啡，帮我选饮品。", topic="饮品")
    result = decide(history, request)
    assert result.outcome == "u1"
    assert result.value == "喝清茶"


def test_ambiguous_task_between_two_topics_asks_instead_of_picking_one():
    breakfast = turn("u1", "早餐我通常喝粥。")
    overtime = turn("u2", "加班时我通常吃面包。")
    history = extract_history([
        breakfast,
        overtime,
    ], [
        card(breakfast, "喝粥", topic="早餐饮食"),
        card(overtime, "吃面包", topic="加班饮食"),
    ])
    request = make_request(
        history,
        "task-a",
        "早上又要加班，吃什么？",
        topic="",
        alternatives=(("早餐饮食", {}), ("加班饮食", {})),
    )
    result = decide(history, request)
    assert result.outcome == "ASK"
    assert "早餐饮食" in result.reason and "加班饮食" in result.reason
