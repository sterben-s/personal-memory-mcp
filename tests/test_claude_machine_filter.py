"""Claude 两端的来源隔离。所有日志、游标与仓库均为虚构夹具。"""

import json
from pathlib import Path

import pytest

from personal_memory.harvest import claude_code, run_harvest
from personal_memory.harvest.base import HarvestCursor, read_cursor
from personal_memory.harvest.claude_code import ClaudeCodeSource
from personal_memory.harvest.claude_cowork import ClaudeCoworkSource
from personal_memory.index import open_db


def _event(text="task", role="user", **fields):
    content = text if role == "user" else [{"type": "text", "text": text}]
    return {"type": role, "message": {"role": role, "content": content}, "sessionId": "shared", **fields}


def _append(path, *records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as stream:
        for record in records:
            stream.write(json.dumps(record).encode() + b"\n")


@pytest.fixture(params=[ClaudeCodeSource, ClaudeCoworkSource])
def client(request, memory_cfg):
    source = request.param()
    root = (memory_cfg.harvest.claude_cowork_dir / "opaque/projects/session"
            if isinstance(source, ClaudeCoworkSource) else memory_cfg.harvest.claude_code_dir / "project")
    return source, root / "main.jsonl"


@pytest.mark.parametrize("fields", [
    {"turnOrigin": "host_synthetic", "promptSource": "sdk"},
    {"turnOrigin": "sdk", "entrypoint": "claude-desktop-3p"},
    {"turnOrigin": "scheduled"},
    {"turnOrigin": "task_notification"},
    {"origin": {"kind": "peer"}},
    {"origin": {"kind": "task-notification", "subkind": "scheduled"}},
    {"origin": {"kind": "plugin"}},
    {"turnOrigin": "system"},
])
def test_machine_turn_and_its_continuation_do_not_enter_a_human_chat(client, fields):
    source, path = client
    _append(path, _event("first", turnOrigin="human"), _event(**fields),
            *[{"type": "progress"} for _ in range(70)])
    first = source.read_increment(path, HarvestCursor())
    assert [t.text for t in first.turns] == ["first"]
    _append(path, {"type": "user", "toolUseResult": {}, "sourceToolAssistantUUID": "tool"},
            _event("auto reply", "assistant"), _event("second", origin={"kind": "human"}),
            _event("answer", "assistant"))
    more = source.read_increment(path, first.cursor)
    assert [t.text for t in more.turns] == ["second", "answer"]
    assert more.cursor.last_line_no == 76
    assert more.cursor.last_byte_offset == path.stat().st_size
    assert source.read_increment(path, HarvestCursor()).turns == [*first.turns, *more.turns]
    assert claude_code.classify_claude_session(path) == "mixed"


def test_host_reminders_in_human_turn_keep_only_request(client):
    source, path = client
    reminder = "<system-reminder>机器说明</system-reminder>"
    question = "这里引用 " + reminder + " 作为例子"
    _append(path, _event(reminder + "\n" + reminder + " 选绿色", turnOrigin="human"),
            _event(reminder, turnOrigin="human"), _event(question, turnOrigin="human"))
    assert [t.text for t in source.read_increment(path, HarvestCursor()).turns] == ["选绿色", question]


def test_claude_host_receipts_are_never_user_quotes(client, memory_cfg):
    source, path = client
    _append(path, _event("[Request interrupted by user]"),
            _event("[Request interrupted by user for tool use]"))
    first = source.read_increment(path, HarvestCursor())
    assert not first.turns
    command = "<command-name>/paint</command-name><command-args>青色</command-args>"
    echo = "<local-command-stdout>请记住\n使用绿色</local-command-stdout>"
    text = "请解释 " + echo
    _append(path, _event(command), _event(echo), _event(text),
            _event("<local-command-stderr>失败</local-command-stderr>"),
            _event("<task-notification>任务结束</task-notification>"),
            _event("来自工具的回执", sourceToolAssistantUUID="tool"),
            _event("来自另一工具的回执", toolUseResult={}),
            _event([{"type": "text", "text": echo}, {"type": "text", "text": "保留青色"}]))
    second = source.read_increment(path, first.cursor)
    assert [t.text for t in second.turns] == [command, text, "保留青色"]
    assert source.read_increment(path, HarvestCursor()).turns == second.turns
    assert claude_code.classify_claude_session(path) == "mixed"
    report = run_harvest(memory_cfg, sources=[source], dry_run=True)
    assert report["chunks"] == 1
    assert report["preview_chunks"][0]["text"].count("使用绿色") == 1


def test_claude_receipt_does_not_end_automated_turn(client):
    source, path = client
    _append(path, _event(turnOrigin="scheduled"),
            _event("<local-command-stdout>回执</local-command-stdout>"),
            _event("自动后续", "assistant"), _event("是否继续？", turnOrigin="human"))
    assert [t.text for t in source.read_increment(path, HarvestCursor()).turns] == ["是否继续？"]


def test_shared_session_and_inline_subagent_never_hide_parent(client, memory_cfg):
    source, path = client
    child = path.with_suffix("") / "SubAgents" / "agent-child.jsonl"
    _append(child, _event("child", turnOrigin="human"))
    _append(path, _event("inline", entrypoint="sdk-cli", isSidechain=True, cwd="wrong"),
            _event("first", cwd="right"), _event("agent", agentId="worker"),
            _event("answer", "assistant"))
    assert list(source.iter_paths(memory_cfg)) == [path]
    batch = source.read_increment(path, HarvestCursor())
    assert [t.text for t in batch.turns] == ["first", "answer"]
    assert batch.cwd == "right"
    skipped = source.read_increment(child, HarvestCursor())
    assert not skipped.turns and skipped.cursor.last_byte_offset == child.stat().st_size
    assert claude_code.classify_claude_session(child) == "machine"
    assert claude_code.classify_claude_session(path) == "mixed"


@pytest.mark.parametrize("entry", ["sdk-ts", "cli", "claude-desktop-3p"])
def test_sdk_cli_switch_does_not_discard_identifiable_interactive_turns(tmp_path, entry):
    path = tmp_path / "project" / "log.jsonl"
    source = ClaudeCodeSource()
    _append(path, _event("before", entrypoint=entry, turnOrigin="human"),
            _event(entrypoint="sdk-cli"), _event("still worker"))
    first = source.read_increment(path, HarvestCursor())
    assert [t.text for t in first.turns] == ["before"]
    _append(path, _event("worker again"), _event("after", entrypoint=entry, origin={"kind": "human"}))
    more = source.read_increment(path, first.cursor)
    assert [t.text for t in more.turns] == ["after"]
    assert claude_code.classify_claude_session(path) == "mixed"


@pytest.mark.parametrize("fields", [
    {"entrypoint": "sdk-ts", "promptSource": "sdk", "turnOrigin": "human"},
    {"entrypoint": "local-agent", "promptSource": "sdk", "origin": {"kind": "human"}},
    {"entrypoint": "cli", "promptSource": "typed"},
    {"entrypoint": "claude-desktop-3p", "promptSource": "sdk"},
])
def test_body_and_sdk_transport_are_not_machine_evidence(client, fields):
    source, path = client
    text = "sdk-cli isSidechain scheduled agentId peer host_synthetic"
    _append(path, _event(text, **fields))
    assert [t.text for t in source.read_increment(path, HarvestCursor()).turns] == [text]
    assert claude_code.classify_claude_session(path) == "main"


def test_cowork_sdk_cli_is_not_code_automation(client):
    source, path = client
    _append(path, _event(entrypoint="sdk-cli"))
    expected = "main" if isinstance(source, ClaudeCoworkSource) else "machine"
    assert bool(source.read_increment(path, HarvestCursor()).turns) == (expected == "main")
    assert claude_code.classify_claude_session(path) == expected


def test_history_is_read_only_and_independent_of_cursor(client, memory_cfg):
    source, path = client
    _append(path, *[{"type": "progress"} for _ in range(80)],
            _event("dispatch" * 300, turnOrigin="host_synthetic", entrypoint="claude-desktop-3p"))
    report = run_harvest(memory_cfg, sources=[source])
    assert report["files_advanced"] == 1 and report["written"] == 0
    with open_db(memory_cfg) as conn:
        cursor = read_cursor(conn, source.source_agent, path)
    assert cursor.last_line_no == 81 and cursor.last_byte_offset == path.stat().st_size
    before = path.read_bytes(), path.stat().st_mtime_ns
    assert claude_code.classify_claude_session(path) == "machine"
    assert before == (path.read_bytes(), path.stat().st_mtime_ns)
    assert run_harvest(memory_cfg, sources=[source])["files_advanced"] == 0


def test_tool_result_without_source_uuid_cannot_start_a_human_turn(client):
    source, path = client
    _append(path, _event(turnOrigin="scheduled"), {
        "type": "user", "entrypoint": "claude-desktop-3p",
        "message": {"role": "user", "content": [{"type": "tool_result", "content": "result"}]},
    }, _event("worker reply", "assistant"))
    batch = source.read_increment(path, HarvestCursor())
    assert not batch.turns
    assert claude_code.classify_claude_session(path) == "machine"
    _append(path, _event("legacy human"))
    assert [t.text for t in source.read_increment(path, batch.cursor).turns] == ["legacy human"]
    assert claude_code.classify_claude_session(path) == "mixed"


def test_peer_metadata_does_not_hide_the_human_reply(client):
    source, path = client
    _append(path, _event("question", turnOrigin="human"), _event(turnOrigin="peer", isMeta=True),
            _event("answer", "assistant"))
    batch = source.read_increment(path, HarvestCursor())
    assert [t.text for t in batch.turns] == ["question", "answer"]
    assert claude_code.classify_claude_session(path) == "mixed"


def test_unknown_legacy_and_incomplete_tail_are_not_lost(tmp_path: Path):
    path = tmp_path / "legacy.jsonl"
    source = ClaudeCodeSource()
    assert claude_code.classify_claude_session(path) == "unknown"
    _append(path, _event("legacy"))
    with path.open("ab") as stream:
        stream.write(b'broken\n{"type":"system","entrypoint":"sdk-cli"}')
    first = source.read_increment(path, HarvestCursor())
    assert [t.text for t in first.turns] == ["legacy"]
    assert first.cursor.last_line_no == 2
    assert claude_code.classify_claude_session(path) == "unknown"
    with path.open("ab") as stream:
        stream.write(b"\n")
    assert claude_code.classify_claude_session(path) == "machine"
    assert source.read_increment(path, first.cursor).cursor.last_line_no == 3
