"""L2.3 连续任务回放脚本的隔离验收。"""

import json
import runpy
from pathlib import Path

import pytest

from personal_memory.preferences import PreviewError

ROOT = Path(__file__).parents[1]
replay = runpy.run_path(str(ROOT / "scripts/check_preference_session.py"))["replay"]


def test_sequence_replay_preserves_explicit_task_boundaries():
    rows = replay(ROOT / "tests/fixtures/l2-preferences/sequence")
    assert [row["id"] for row in rows] == ["c1", "c2", "c3", "c4"]
    assert [row["outcome"] for row in rows] == ["u1", "u2", "CURRENT", "u2"]
    assert [row["started_new_task"] for row in rows] == [True, True, True, True]
    assert not any(row["carried_current"] for row in rows)


def write_dialogue(folder, *, carry=True):
    turns = [{"id": "u1", "role": "user", "text": "我的录音平时用领夹麦。"},
             {"id": "u2", "role": "user", "text": "遇到大风时用枪式麦加防风罩。"}]
    rules = [dict(source=r["id"], quote=r["text"], owner="self", topic="录音设备", value=value,
                  scope="condition" if when else "habit", when=when, replaces=[])
             for r, value, when in zip(turns, ("领夹麦", "枪式麦加防风罩"), ([], ["大风"]), strict=True)]
    # 每轮有独立编号。用同一个任务编号，检查明确收尾后能否从头开始。
    tasks = [
        {"id": "a", "text": "户外录音，风力还没确认。带哪套？"},
        {"id": "b", "text": "现场风很大，带什么？"},
        {"id": "c", "text": "这一场我想试试手持麦。"},
        {"id": "d", "text": "同事自己那场录音呢？", "carry_current": True},
        {"id": "e", "text": "回到我这场，最后拿哪支？", "carry_current": carry, "end_task": True},
        {"id": "f", "text": "下一场没风了，我带什么？", "carry_current": True},
    ]
    queries = [dict(id=t["id"], owner="other" if t["id"] == "d" else "self", topic="录音设备",
                    facts={"大风": wind}, current="手持麦" if t["id"] == "c" else "")
               for t, wind in zip(tasks, (None, True, True, None, True, False), strict=True)]
    for task in tasks:
        task["task_id"] = "recording"
    for key, data in dict(turns=turns, rules=rules, tasks=tasks, queries=queries[::-1]).items():
        (folder / f"{key}.json").write_text(json.dumps([{"name": "audio", key: data}], ensure_ascii=False),
                                           encoding="utf-8", newline="\n")


@pytest.mark.parametrize("carry", [True, False])
def test_dialogue_replays_the_actual_answer_input_and_preserves_files(tmp_path, monkeypatch, carry):
    write_dialogue(tmp_path, carry=carry)
    monkeypatch.setenv("PERSONAL_MEMORY_REPO", str(tmp_path / "unused"))
    monkeypatch.setenv("PERSONAL_MEMORY_CONFIG", str(tmp_path / "unused.toml"))

    def snapshot():
        return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None) for p in tmp_path.rglob("*")}

    before = snapshot()
    rows = replay(tmp_path)
    assert snapshot() == before
    assert [row["started_new_task"] for row in rows] == [True, False, False, False, False, True]
    assert [row["carried_current"] for row in rows] == [False, False, False, False, carry, False]
    views = [row["answer_input"] for row in rows]
    assert [v["action"] for v in views] == ["ASK", "APPLY", "CURRENT", "NONE", "CURRENT" if carry else "APPLY", "APPLY"]
    assert "大风" in views[0]["reason"]
    assert views[0]["conditional_choices"] == {"condition": "大风", "yes": "枪式麦加防风罩", "no": "领夹麦"}
    assert views[1]["choices"] == ["枪式麦加防风罩"]
    assert views[3]["choices"] == []
    assert views[4]["choices"] == (["手持麦"] if carry else ["枪式麦加防风罩"])
    assert views[4]["task"] == "回到我这场，最后拿哪支？"
    assert views[5]["choices"] == ["领夹麦"]
    assert all(row["executable"] is False for row in rows)


def test_dialogue_never_treats_a_string_as_permission_to_carry(tmp_path):
    write_dialogue(tmp_path, carry="false")
    with pytest.raises(PreviewError, match="carry_current"):
        replay(tmp_path)
