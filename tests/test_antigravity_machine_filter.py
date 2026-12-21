"""反重力主会话与子会话即便使用相同的 USER_INPUT 外壳也必须隔离。"""

import json

from personal_memory.harvest.antigravity import AntigravitySource
from personal_memory.harvest.base import HarvestCursor, run_harvest


def _log(directory, session, label, source):
    path = directory / session / ".system_generated/logs/transcript.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"type": "USER_INPUT", "content": f"<USER_REQUEST>请记住{label}</USER_REQUEST>"}
    if source is not None:
        record["source"] = source
    with path.open("a", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(record) + "\n")
    return path


def test_child_conversation_is_ignored_even_when_explicit(memory_cfg):
    directory = memory_cfg.harvest.antigravity_dir
    source = AntigravitySource()
    child = _log(directory, "child", "机器派工", "USER_EXPLICIT")
    main = _log(directory, "main", "主对话", "USER_EXPLICIT")
    meta = main.parents[1] / "subagents" / "child.json"
    meta.parent.mkdir()
    meta.write_text(json.dumps({"conversationId": "child", "subagentDescriptor": {"name": "example"}}))
    assert list(source.iter_paths(memory_cfg)) == [main]
    result = source.read_increment(child, HarvestCursor())
    assert not result.turns and result.cursor.last_byte_offset == child.stat().st_size
    report = run_harvest(memory_cfg, sources=[source], dry_run=True)
    assert report["chunks"] == 1
    assert "主对话" in str(report["preview_chunks"]) and "机器派工" not in str(report["preview_chunks"])


def test_user_event_origin_and_incremental_cursor(memory_cfg):
    directory = memory_cfg.harvest.antigravity_dir
    source = AntigravitySource()
    main = _log(directory, "real", "反重力子代理怎么用", "USER_EXPLICIT")
    first = source.read_increment(main, HarvestCursor())
    assert len(first.turns) == 1
    _log(directory, "real", "机器提醒", "SYSTEM")
    _log(directory, "real", "子任务", "AGENT")
    _log(directory, "real", "旧格式主会话", None)
    second = source.read_increment(main, first.cursor)
    assert [t.text for t in second.turns] == ["请记住旧格式主会话"]
    assert not source.read_increment(main, second.cursor).turns
