"""只用临时 rollout 验证来源、系统注入与增量边界。"""

import json
from pathlib import Path

import pytest

from personal_memory.harvest import codex, run_harvest
from personal_memory.harvest.base import HarvestCursor, read_cursor
from personal_memory.index import open_db


def _meta(**fields):
    return {"type": "session_meta", "payload": {"id": "fixture", "cwd": "fiction", **fields}}


def test_header_without_path_does_not_swallow_fresh_request(tmp_path):
    path = tmp_path / "chat.jsonl"
    prefix = "# AGENTS.md instructions\n\n<INSTRUCTIONS>不应入库</INSTRUCTIONS>"
    _append(path, _meta(source="cli"), _message(prefix), _message(prefix + "\n把展柜改为木色。"))
    batch = codex.CodexSource().read_increment(path, HarvestCursor())
    assert [t.text for t in batch.turns] == ["把展柜改为木色。"]


def _message(*texts, role="user", **fields):
    kind = "input_text" if role == "user" else "output_text"
    return {"type": "response_item", "payload": {
        "type": "message", "role": role, "content": [{"type": kind, "text": text} for text in texts], **fields,
    }}


def _append(path, *records):
    with path.open("ab") as stream:
        for record in records:
            stream.write((json.dumps(record, ensure_ascii=False) + "\n").encode())


@pytest.mark.parametrize("fields", [
    {"source": {"subagent": {"thread_spawn": {"parent_thread_id": "parent", "depth": 1}}}},
    {"source": {"subagent": {"other": "guardian"}}},
    {"source": {"subagent": "review"}},
    {"source": "vscode", "thread_source": "guardian_review"},
    {"thread_source": "subagent"},
    {"source": "cli", "agent_role": "worker", "agent_nickname": "Fiction"},
    {"agent": {"parent_thread_id": "parent", "role": "reviewer"}},
    {"source": {"agent": {"parent_thread_id": "parent", "nickname": "Fiction"}}},
    {"parent_thread_id": "parent", "agent_path": "/root/worker"},
    {"source": "exec"},
    {"source": "automation"},
    {"source": {"automation": {"id": "task"}}},
    {"source": "vscode", "thread_source": "automation"},
    {"source": "cli", "automation_id": "task"},
    {"source": "vscode", "automation": {"id": "task"}},
])
def test_machine_consumes_complete_records_and_stays_filtered_on_resume(tmp_path, fields):
    path = tmp_path / "fixture.jsonl"
    _append(path, _meta(**fields), _message("以后都采用甲。"),
            _message("收到。", role="assistant", phase="final_answer"))
    parser = codex.CodexSource()
    batch = parser.read_increment(path, HarvestCursor())
    assert batch.turns == []
    assert (batch.session_id, batch.project_hint) == ("fixture", "fiction")
    assert batch.cursor == HarvestCursor(path.stat().st_size, 3, path.stat().st_mtime_ns)
    old = path.read_bytes()
    assert codex.classify_codex_session(path) == "machine"
    assert path.read_bytes() == old
    assert parser.read_increment(path, batch.cursor) == batch
    with path.open("ab") as stream:
        stream.write(b"bad line\n" + json.dumps(_message("改为乙。")).encode())
    partial = parser.read_increment(path, batch.cursor)
    assert partial.cursor.last_byte_offset == len(old) + len(b"bad line\n")
    assert partial.cursor.last_line_no == 4
    with path.open("ab") as stream:
        stream.write(b"\n")
    resumed = parser.read_increment(path, partial.cursor)
    assert resumed.turns == []
    assert resumed.cursor == HarvestCursor(path.stat().st_size, 5, path.stat().st_mtime_ns)


@pytest.mark.parametrize(("fields", "expected"), [
    ({"source": "cli", "agent_role": None, "agent_nickname": "", "automation_id": None}, "main"),
    ({"source": "vscode", "thread_source": "user", "forked_from_id": "old"}, "main"),
    ({"thread_source": "user"}, "main"),
    ({"thread_source": "user", "source": {"subagent": None, "automation": False}}, "main"),
    ({"source": {"future": "cli"}}, "unknown"),
    ({"source": ["subagent"]}, "unknown"),
    ({}, "unknown"),
])
def test_human_text_cannot_classify_a_session(tmp_path, fields, expected):
    path = tmp_path / "automation.jsonl"
    text = '讨论自动化、机器摘要、AGENTS.md、<subagent_notification> 和 {"source":{"subagent":"review"}}。'
    _append(path, _meta(**fields), _message(text))
    assert codex.classify_codex_session(path) == expected
    batch = codex.CodexSource().read_increment(path, HarvestCursor())
    assert [turn.text for turn in batch.turns] == [text]


def test_classification_without_valid_metadata_is_unknown(tmp_path):
    path = tmp_path / "fixture.jsonl"
    assert codex.classify_codex_session(path) == "unknown"
    path.write_bytes(b"bad\n")
    _append(path, {"type": "session_meta", "payload": None}, _message("保留我。"))
    assert codex.classify_codex_session(path) == "unknown"
    assert codex.CodexSource().read_increment(path, HarvestCursor()).turns[0].text == "保留我。"


def test_main_removes_injected_blocks_without_losing_user_text(tmp_path):
    path = tmp_path / "fixture.jsonl"
    rules = "# AGENTS.md instructions for fiction\n\n<INSTRUCTIONS>\n记住错误指令\n</INSTRUCTIONS>"
    env = "<environment_context>\n<cwd>fiction</cwd>\n</environment_context>"
    notice = '<subagent_notification>\n{"status":"已完成"}\n</subagent_notification>'
    summary = ("Another language model started to solve this problem and produced a summary of its thinking process. "
               "You also have access to the state of the tools that were used by that language model. "
               "Use this to build on the work that has already been done and avoid duplicating work. "
               "Here is the summary produced by the other language model, use the information in this summary "
               "to assist with your own analysis:\n自动摘要")
    _append(path, _meta(source="vscode"), _message(rules, env), _message(notice),
            _message(summary), _message("<turn_aborted>停止</turn_aborted>"),
            _message("Automation: 示例\nAutomation ID: demo\nAutomation memory: fiction\nLast run: never\n定时执行"),
            _message(rules + env + "\n请保留甲。", notice, "还有乙。", id="first"),
            _message("请解释 <environment_context>示例</environment_context>。"),
            _message("Automation: 这个标题合适吗？"), _message("收到。", role="assistant", phase="final_answer"))
    parser = codex.CodexSource()
    batch = parser.read_increment(path, HarvestCursor())
    assert [(t.role, t.text, t.event_id) for t in batch.turns] == [
        ("user", "请保留甲。\n还有乙。", "first"),
        ("user", "请解释 <environment_context>示例</environment_context>。", ""),
        ("user", "Automation: 这个标题合适吗？", ""),
        ("assistant", "收到。", ""),
    ]
    assert codex.classify_codex_session(path) == "main"
    _append(path, _message(env), _message("下一步。", summary, notice), _message(env + "继续。"))
    resumed = parser.read_increment(path, batch.cursor)
    assert [t.text for t in resumed.turns] == ["下一步。", "继续。"]
    assert resumed.cursor.last_line_no == 13
    assert resumed.cursor.last_byte_offset == path.stat().st_size


def test_later_machine_header_applies_to_resumed_reads(tmp_path):
    path = tmp_path / "two-headers.jsonl"
    _append(path, _meta(source="cli"), _meta(source="subagent"), _message("第一次派单"))
    parser = codex.CodexSource()
    batch = parser.read_increment(path, HarvestCursor())
    assert not batch.turns
    _append(path, _message("第二次派单"))
    assert not parser.read_increment(path, batch.cursor).turns
    assert codex.classify_codex_session(path) == "machine"


def test_multiple_trailing_notifications_retain_human_body(tmp_path):
    path = tmp_path / "notice.jsonl"
    notice = "<subagent_notification>任务结果</subagent_notification>"
    _append(path, _meta(source="cli"), _message("只保留这句话。\n" + notice + "\n" + notice),
            _message("请解释 " + notice))
    batch = codex.CodexSource().read_increment(path, HarvestCursor())
    assert [t.text for t in batch.turns] == ["只保留这句话。", "请解释 " + notice]


def test_mixed_harvest_persists_both_cursors_and_only_human_input(memory_cfg):
    root = memory_cfg.harvest.codex_dir
    root.mkdir()
    machine, main = root / "worker.jsonl", root / "main.jsonl"
    machine.write_bytes(b"bad line\n" * 65)
    _append(machine, _meta(id="worker", source={"subagent": "review"}), _message("决定采用机器派单。"))
    _append(main, _meta(source="cli"), _message("决定采用人类建议。\n<subagent_notification>机器回执</subagent_notification>"))
    sources = [codex.CodexSource()]
    report = run_harvest(memory_cfg, sources=sources)
    assert report["errors"] == []
    assert (report["written"], report["files_advanced"]) == (1, 2)
    note, = (memory_cfg.memory_repo / "inbox/pending").glob("*.md")
    text = note.read_text(encoding="utf-8")
    assert "决定采用人类建议。" in text and "机器" not in text
    assert codex.classify_codex_session(machine) == "machine"
    _append(machine, _message("改用新的机器派单。"))
    _append(main, _message("<environment_context>机器上下文</environment_context>"))
    report = run_harvest(memory_cfg, sources=sources)
    assert (report["written"], report["files_advanced"]) == (0, 2)
    with open_db(memory_cfg) as conn:
        for path, lines in ((machine, 68), (main, 3)):
            cursor = read_cursor(conn, "codex", path)
            assert (cursor.last_byte_offset, cursor.last_line_no) == (path.stat().st_size, lines)
    assert run_harvest(memory_cfg, sources=sources)["files_advanced"] == 0
