"""T10 四端日志增量采集、断点续传和离线命令验收。"""

from __future__ import annotations

import json
import os
import re
import socket
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from typing import Any
from uuid import UUID

import pytest

from personal_memory import cli
from personal_memory.config import AppConfig, load_config
from personal_memory.dream import DeepSeekClient, DreamLock, run_dream
from personal_memory.harvest import run_harvest
from personal_memory.harvest.antigravity import AntigravitySource
from personal_memory.harvest.base import (
    HarvestBatch, HarvestCursor, HarvestTurn, infer_project_slug, iter_harvest_user_turns, read_cursor, should_exclude_path,
)
from personal_memory.harvest.claude_code import ClaudeCodeSource
from personal_memory.harvest.claude_cowork import ClaudeCoworkSource
from personal_memory.index import embeddings, open_db
from personal_memory.mcp_server.tools import memory_search
from personal_memory.models import MemoryDocument
from personal_memory.storage.markdown_io import parse_markdown_file
from personal_memory.storage.repo import write_inbox_note


def test_harvest_excludes_common_credential_files(tmp_path: Path) -> None:
    """凭据名大小写无关，普通会话仍可扫描。"""
    for name in (".env", ".env.production", "SECRETS.JSON", "service-credentials.json", "test-accounts.json", "key.pem"):
        assert should_exclude_path(tmp_path / name, ())
    assert not should_exclude_path(tmp_path / "transcript.jsonl", ())
    assert should_exclude_path(tmp_path / "private" / "transcript.jsonl", ("private/*",))


def _append(path: Path, records: list[dict[str, Any]]) -> None:
    """以真实 JSONL 字节格式追加完整的临时事件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as stream:
        for record in records:
            stream.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))


def _anti_user(index: int, text: str) -> dict:
    """构造带请求外壳和元数据噪音的 Antigravity 用户事件。"""
    return {"type": "USER_INPUT", "step_index": index, "source": "USER_EXPLICIT", "status": "DONE",
            "content": f"<USER_REQUEST>{text}</USER_REQUEST><ADDITIONAL_METADATA>NOISE_metadata</ADDITIONAL_METADATA>"
                       "<USER_SETTINGS_CHANGE>NOISE_settings</USER_SETTINGS_CHANGE>"}


def _claude(role: str, content: object, event: str, **metadata: Any) -> dict:
    """构造 Claude 系主会话事件。"""
    return {"type": role, "uuid": event, "message": {"role": role, "content": content}, **metadata}


def _codex(role: str, content: str, identifier: str, phase: str | None = None) -> dict:
    """构造 Codex 消息及其文本块。"""
    block_type = "output_text" if role == "assistant" else "input_text"
    return {"type": "response_item", "payload": {"type": "message", "role": role, "phase": phase,
            "id": identifier, "content": [{"type": block_type, "text": content}]}}


def _notes(cfg: AppConfig) -> dict[str, MemoryDocument]:
    """按文件读取真实入箱 Markdown。"""
    return {
        rel: parse_markdown_file(path, rel, "inbox")[0]
        for path in cfg.memory_repo.glob("inbox/pending/*.md")
        for rel in [path.relative_to(cfg.memory_repo).as_posix()]
    }


def _snapshot(root: Path) -> dict[Path, tuple[bytes, int] | None]:
    """记录目录、文件字节与修改时间，用于验证预览零写入。"""
    return {p.relative_to(root): (p.read_bytes(), p.stat().st_mtime_ns) if p.is_file() else None
            for p in root.rglob("*")}


@pytest.fixture
def local_config(memory_cfg: AppConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppConfig:
    """四种日志根均隔离到临时目录，测试期间拦截网络和模型入口。"""
    cfg = memory_cfg
    cfg.harvest.antigravity_dir = tmp_path / "antigravity"
    cfg.harvest.claude_code_dir = tmp_path / "claude-code"
    cfg.harvest.claude_cowork_dir = tmp_path / "claude-cowork"
    cfg.harvest.codex_dir = tmp_path / "codex"
    # cwd 仅供解析。用短路径避免编码后触及 Windows 的路径长度限制。
    cfg.workspace_root = Path("C:/fixture/workspace")
    config = cfg.memory_repo / "config.toml"
    paths = {name: getattr(cfg.harvest, name) for name in ("antigravity_dir", "claude_code_dir", "claude_cowork_dir", "codex_dir")}
    config.write_text("[paths]\nworkspace_root = " + json.dumps(cfg.workspace_root.as_posix())
                      + "\n[harvest]\nenabled = true\n\n[harvest.sources]\n"
                      + "".join(f"{name} = {json.dumps(path.as_posix())}\n" for name, path in paths.items()),
                      encoding="utf-8", newline="\n")
    monkeypatch.delenv("PERSONAL_MEMORY_CONFIG", raising=False)

    def no_network(*args, **kwargs):
        pytest.fail("测试路径不得发起网络请求或创建真实模型客户端")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(DeepSeekClient, "__init__", no_network)
    return cfg


def test_wechat_config_defaults_to_disabled(local_config: AppConfig) -> None:
    settings = load_config(memory_repo_override=local_config.memory_repo).harvest.wechat
    assert settings.enabled is False and settings.export_dir is None
    assert settings.self_names == settings.work_contacts == settings.personal_contacts == []
    assert (settings.work_project, settings.personal_project) == ("wechat-work", "wechat-personal")
    assert settings.contact_projects == {}


@pytest.mark.parametrize("export_dir", ["", "   ", "$WECHAT_TEST_HOME/exports", "~/exports"])
def test_wechat_config_parses_allowlists_and_projects(local_config, tmp_path, monkeypatch, export_dir):
    monkeypatch.setenv("WECHAT_TEST_HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    path = local_config.memory_repo / "config.toml"
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(f'''
[harvest.wechat]
enabled = true
export_dir = "{export_dir}"
self_names = [" 本人 ", "", " "]
work_contacts = [" 张经理 ", "产品核心群"]
personal_contacts = [" 老王 "]
work_project = "handover"
personal_project = "contacts"

[harvest.wechat.contact_projects]
"产品核心群" = "product"
wxid_fixture = "pilot"
''')
    settings = load_config(memory_repo_override=local_config.memory_repo).harvest.wechat
    assert settings.enabled is True
    assert settings.export_dir == (tmp_path / "exports" if export_dir.strip() else None)
    assert settings.self_names == ["本人"]
    assert settings.work_contacts == ["张经理", "产品核心群"]
    assert settings.personal_contacts == ["老王"]
    assert (settings.work_project, settings.personal_project) == ("handover", "contacts")
    assert settings.contact_projects == {"产品核心群": "product", "wxid_fixture": "pilot"}


@pytest.mark.parametrize(("hint", "expected"), [(" WeChat-Work ", "WeChat-Work"), (" ", "wechat-work")])
def test_wechat_project_is_independent_of_workspace(hint, expected):
    assert infer_project_slug(hint, r"C:\fixture\WeChat-Work", source_agent="wechat",
                              cwd=r"C:\fixture\WeChat-Work\Other") == expected


@pytest.fixture
def wechat_fixture_source(tmp_path):
    """提供按真实收割契约交接的虚构微信消息。"""
    path = tmp_path / "handover.txt"
    path.write_text("验收交接定于周四。\n蓝鲸项目由值班同事接手。\n", encoding="utf-8", newline="\n")

    class Source:
        source_agent = "wechat"

        def iter_paths(self, cfg):
            yield path

        def read_increment(self, path, cursor):
            stat = path.stat()
            turns = [HarvestTurn("user", text, str(index)) for index, text in
                     enumerate(path.read_text(encoding="utf-8").splitlines())]
            return HarvestBatch("fixture-chat", "WeChat-Work", turns,
                                HarvestCursor(stat.st_size, len(turns), stat.st_mtime_ns),
                                conversation_name="示例交接群")

    return Source()


def test_wechat_manual_import_works_with_global_harvest_disabled(local_config, wechat_fixture_source):
    cfg = local_config
    assert run_harvest(cfg, sources=[wechat_fixture_source])["written"] == 0
    cfg.harvest.enabled = False
    assert run_harvest(cfg, sources=[wechat_fixture_source])["written"] == 0
    cfg.harvest.wechat.enabled = True
    assert run_harvest(cfg)["written"] == 0
    assert run_harvest(cfg, sources=[AntigravitySource()])["written"] == 0
    assert run_harvest(cfg, sources=[wechat_fixture_source, AntigravitySource()])["written"] == 0
    preview = run_harvest(cfg, dry_run=True, sources=[wechat_fixture_source])
    assert preview["harvested_count"] == 1 and not _notes(cfg)
    assert run_harvest(cfg, sources=iter([wechat_fixture_source]))["written"] == 1


def test_wechat_conversation_name_is_searchable_without_project(local_config, wechat_fixture_source):
    cfg = local_config
    cfg.harvest.wechat.enabled = True
    report = run_harvest(cfg, sources=[wechat_fixture_source])
    assert report["written"] == 1 and not report["errors"]
    note, = _notes(cfg).values()
    assert "示例交接群" in note.title
    for query in ("示例交接群", "验收交接"):
        assert [hit["id"] for hit in memory_search(cfg, query)["hits"]] == [note.id]
    assert [text for _, text, _ in iter_harvest_user_turns(note.body)] == [
        "验收交接定于周四。", "蓝鲸项目由值班同事接手。",
    ]


@pytest.mark.parametrize("backend_available", [True, False])
def test_wechat_import_is_searchable_immediately(local_config, wechat_fixture_source, monkeypatch, backend_available):
    cfg = local_config
    cfg.harvest.wechat.enabled = True
    cfg.embedding.enabled = True

    class Backend:
        model_name = cfg.embedding.model

        def embed_query(self, text):
            return [1.0, 0.0]

        def embed_documents(self, texts):
            return [[1.0, 0.0] if "验收交接" in text else [0.0, 1.0] for text in texts]

    backend = Backend()
    monkeypatch.setattr(embeddings, "cached_local_backend", lambda cfg: backend)
    monkeypatch.setattr(embeddings, "create_embedding_backend", lambda cfg: backend)

    def submit(task, *args):
        # 保留真实向量写入，内联执行以稳定验证模型已加载时的即时召回。
        future = Future()
        future.set_result(task(*args))
        return future

    if backend_available:
        monkeypatch.setattr(embeddings._REFRESH_POOL, "submit", submit)
    else:
        def unavailable(*args):
            raise RuntimeError("模拟向量刷新不可用")

        monkeypatch.setattr(embeddings, "refresh_after_write", unavailable)

    preview = run_harvest(cfg, dry_run=True, sources=[wechat_fixture_source])
    assert preview["harvested_count"] == 1 and not cfg.db_path.exists()
    report = run_harvest(cfg, sources=[wechat_fixture_source])
    assert report["written"] == 1 and report["indexed"] is True
    note, = _notes(cfg).values()
    assert note.project == "WeChat-Work" and note.source_agent == "wechat"
    with open_db(cfg) as conn:
        indexed = conn.execute("SELECT doc_id FROM documents_trigram WHERE documents_trigram MATCH ?", ("验收交接",))
        assert [row[0] for row in indexed] == [note.id]
    assert [hit["id"] for hit in memory_search(cfg, "验收交接", project="WeChat-Work")["hits"]] == [note.id]
    semantic = memory_search(cfg, "移交手续", project="WeChat-Work")["hits"]
    assert [hit["id"] for hit in semantic] == ([note.id] if backend_available else [])
    assert run_harvest(cfg, sources=[wechat_fixture_source])["written"] == 0


def test_wechat_default_harvest_and_dream_share_gate(local_config, wechat_fixture_source, monkeypatch):
    import personal_memory.harvest as harvest

    assert "wechat" in {source.source_agent for source in harvest.DEFAULT_SOURCES}
    monkeypatch.setattr(harvest, "DEFAULT_SOURCES", (wechat_fixture_source,))
    cfg = local_config
    cfg.harvest.wechat.enabled = True
    assert run_harvest(cfg, dry_run=True)["harvested_count"] == 1
    assert run_dream(cfg, dry_run=True, skip_llm=True)["harvested_count"] == 1
    cfg.harvest.enabled = False
    assert run_dream(cfg, dry_run=True, skip_llm=True)["harvested_count"] == 0


def test_wechat_default_source_keeps_concurrent_allowlists_separate(local_config, tmp_path, monkeypatch):
    from personal_memory.harvest.wechat import WeChatSource

    exports = tmp_path / "wechat-exports"
    _append(exports / "示例甲.jsonl", [{"sender": "我", "text": "决定采用值班交接方案。"}])
    _append(exports / "示例乙.jsonl", [{"sender": "我", "text": "决定采用会议验收方案。"}])
    cfg_a = local_config
    settings = cfg_a.harvest.wechat
    settings.enabled = True
    settings.export_dir = exports
    settings.work_contacts = ["示例甲"]
    settings.work_project = "fixture-a"
    cfg_b = replace(cfg_a, memory_repo=tmp_path / "other-memory", harvest=replace(
        cfg_a.harvest, wechat=replace(settings, work_contacts=["示例乙"], work_project="fixture-b"),
    ))
    original = WeChatSource.read_increment
    started, resume = Event(), Event()

    def read(self, path, cursor):
        if not started.is_set():
            started.set()
            assert resume.wait(5)
        return original(self, path, cursor)

    monkeypatch.setattr(WeChatSource, "read_increment", read)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(run_harvest, cfg_a, dry_run=True)
        try:
            assert started.wait(5)
            second = run_harvest(cfg_b, dry_run=True)
        finally:
            resume.set()
        assert [chunk["project"] for chunk in first.result(timeout=5)["preview_chunks"]] == ["fixture-a"]
    assert [chunk["project"] for chunk in second["preview_chunks"]] == ["fixture-b"]


def test_wechat_cli_reports_immediate_search(local_config, wechat_fixture_source, monkeypatch, capsys):
    import personal_memory.harvest as harvest

    monkeypatch.setattr(harvest, "DEFAULT_SOURCES", (wechat_fixture_source,))
    (local_config.memory_repo / "config.toml").write_text(
        "[harvest.wechat]\nenabled = true\n", encoding="utf-8", newline="\n",
    )
    args = ["--repo", str(local_config.memory_repo), "harvest", "--sources", "wechat"]
    assert cli.main([*args, "--dry-run"]) == 0
    assert "可搜索" not in capsys.readouterr().out
    assert cli.main(args) == 0
    output = capsys.readouterr().out
    assert "收割碎片 1" in output and "可搜索" in output


@pytest.fixture
def four_logs(local_config: AppConfig) -> dict[str, tuple[Path, str, str, list[dict]]]:
    """构造 DS 鉴别的四套主消息流与含重复文本的旁路流。"""
    cfg = local_config
    anti = cfg.harvest.antigravity_dir / "brain-fixture/.system_generated/logs/transcript.jsonl"
    fake_key = "sk-" + "Fake0_" * 6
    fence = "\n```python\n" + "NOISE_code\n" * 41 + "```\n"
    initial_anti = [
        _anti_user(1, "ANTI_OLD " + "长" * 3975 + " " + fake_key + fence),
        _anti_user(2, "ANTI_SECOND"),
        {"type": "PLANNER_RESPONSE", "step_index": 3, "content": "ANTI_ANSWER", "thinking": "NOISE_thinking",
         "tool_calls": [{"name": "NOISE_tool"}]},
        {"type": "PLANNER_RESPONSE", "content": None, "thinking": "NOISE_null"},
        *[{"type": kind, "content": "NOISE_antigravity"} for kind in ("SYSTEM_MESSAGE", "GENERIC", "CHECKPOINT")],
    ]
    _append(anti, initial_anti)
    _append(anti.parent / "tool-output.jsonl", [_anti_user(1, "NOISE_anti_tool_file" * 30)])
    subagent = anti.parents[1] / "subagents/fixture.json"
    subagent.parent.mkdir()
    subagent.write_text('{"workspaceUris":["file:///C:/workspace/Anti%20Guide"]}', encoding="utf-8")

    claude_id = str(UUID(int=123))
    project = cfg.workspace_root / "tools-with-hyphens"
    group = str(project).replace(":", "-").replace("\\", "-").replace("/", "-")
    claude = cfg.harvest.claude_code_dir / group / f"{claude_id}.jsonl"
    initial_claude = [
        {"type": "system", "cwd": r"C:\other\unmatched", "sessionId": claude_id},
        *[{"type": "system", "cwd": r"C:\other\noise"} for _ in range(64)],
        _claude("user", "CLAUDE_OLD", "c1", cwd=str(project / "nested-with-hyphen"), sessionId=claude_id),
        _claude("user", [{"type": "text", "text": "CLAUDE_SECOND"}], "c2"),
        _claude("assistant", [{"type": "thinking", "thinking": "NOISE_thinking"},
                              {"type": "tool_use", "input": "NOISE_use"},
                              {"type": "text", "text": "CLAUDE_ANSWER"}], "c3"),
        _claude("user", [{"type": "tool_result", "content": "NOISE_result"}], "c4"),
        *[_claude("user", "NOISE_flag", flag, **{flag: True})
          for flag in ("isSidechain", "isMeta", "isCompactSummary", "isVisibleInTranscriptOnly")],
        _claude("user", "NOISE_prompt", "c5", promptSource="system"),
    ]
    _append(claude, initial_claude)
    _append(claude.with_suffix("") / "subagents/agent.jsonl", [_claude("user", "NOISE_subagent" * 30, "sub")])

    cowork_id = str(UUID(int=456))
    cowork_root = cfg.harvest.claude_cowork_dir / "opaque1/opaque2/opaque3/opaque4"
    cowork = cowork_root / f"projects/session/{cowork_id}.jsonl"
    initial_cowork = [
        _claude("user", "COWORK_OLD", "w1", cwd=r"C:\outside\Cowork Project", sessionId=cowork_id),
        _claude("user", "COWORK_SECOND", "w2"),
        _claude("assistant", [{"type": "text", "text": "COWORK_ANSWER"}], "w3"),
        _claude("user", [{"type": "tool_result", "content": "NOISE_cowork_tool"}], "w4"),
    ]
    _append(cowork, initial_cowork)
    _append(cowork_root / "audit.jsonl", [*initial_cowork, _claude("user", "NOISE_audit" * 30, "audit")])
    _append(cowork.with_suffix(".ndjson"), [_claude("user", "NOISE_telemetry" * 30, "telemetry")])
    _append(cowork_root / "subagents/projects/session/child.jsonl", [_claude("user", "NOISE_cowork_sub" * 30, "child")])

    codex = cfg.harvest.codex_dir / f"2026/12/01/rollout-2026-12-01T09-00-00-{UUID(int=789)}.jsonl"
    codex_id = str(UUID(int=99))
    initial_codex = [
        {"type": "session_meta", "payload": {"id": codex_id, "session_id": "fallback", "cwd": r"C:\work\Codex Project"}},
        _codex("user", "CODEX_OLD", "x1"), _codex("user", "CODEX_SECOND", "x2"),
        _codex("assistant", "CODEX_ANSWER", "x3", "final_answer"),
        _codex("assistant", "NOISE_commentary", "x4", "commentary"),
        _codex("assistant", "NOISE_unknown_phase", "x5"),
        _codex("developer", "NOISE_developer", "x6"),
        {"type": "event_msg", "payload": {"type": "item_completed", "item": {"type": "UserMessage", "text": "CODEX_OLD"}}},
        {"type": "event_msg", "payload": {"type": "task_complete", "last_agent_message": "CODEX_ANSWER"}},
        {"type": "response_item", "payload": {"type": "function_call_output", "output": "NOISE_function"}},
    ]
    _append(codex, initial_codex)
    _append(codex.with_suffix(".jsonl.zst"), [_codex("user", "NOISE_zst" * 30, "compressed")])
    return {
        "antigravity": (anti, "brain-fixture", "anti-guide", [initial_anti[1], _anti_user(50, "ANTI_NEW"), _anti_user(51, "ANTI_NEW_TWO")]),
        "claude-code": (claude, claude_id, "tools-with-hyphens", [initial_claude[65], _claude("user", "CLAUDE_NEW", "c50"), _claude("user", "CLAUDE_NEW_TWO", "c51")]),
        "claude-cowork": (cowork, cowork_id, "cowork-project", [initial_cowork[0], _claude("user", "COWORK_NEW", "w50"), _claude("user", "COWORK_NEW_TWO", "w51")]),
        "codex": (codex, codex_id, "codex-project", [initial_codex[1], _codex("user", "CODEX_NEW", "x50"), _codex("user", "CODEX_NEW_TWO", "x51")]),
    }


@pytest.mark.parametrize(("hint", "project"), [
    (r"c:\FIXTURE\WORKSPACE-FIXTURE", ""),
    (" Workspace-Fixture ", ""),
    (r"C:\fixture\workspace-fixture\workspace-fixture\sub", "workspace-fixture"),
    (r"workspace-fixture\sub\..", "workspace-fixture"),
    (r"D:\elsewhere\workspace-fixture", "workspace-fixture"),
])
def test_infer_project_slug_distinguishes_workspace_root_from_same_named_children(hint: str, project: str) -> None:
    assert infer_project_slug(hint, r"C:\fixture\workspace-fixture") == project


def test_antigravity_workspace_root_hint_harvests_without_project(local_config: AppConfig) -> None:
    cfg = local_config
    cfg.workspace_root = Path("C:/fixture/workspace-fixture")
    brain = cfg.harvest.antigravity_dir / "root-fixture/.system_generated"
    transcript = brain / "logs/transcript.jsonl"
    _append(transcript, [_anti_user(1, "讨论第一个项目。"), _anti_user(2, "切换到第二个项目。")])
    metadata = brain / "subagents/fixture.json"
    metadata.parent.mkdir()
    metadata.write_text('{"workspaceUris":["file:///C:/fixture/Workspace-Fixture"]}', encoding="utf-8")
    report = run_harvest(cfg, sources=[AntigravitySource()])
    assert report["written"] == 1
    note, = _notes(cfg).values()
    assert note.project == "" and "切换到第二个项目。" in note.body


_OPAQUE_FIXTURE = "abcdef0123456789" * 2
_LONG_PROJECT_FIXTURE = "a" * 48 + "-distinct"
_FOLDED_LONG_FIXTURE = "field" + " " * 50 + "card"


@pytest.mark.parametrize(("cwd", "project", "group"), [
    (rf"C:\fixture\AppData\Roaming\sample-client\cache\{_OPAQUE_FIXTURE}", "", "unmatched"),
    (rf"C:\fixture\AppData\Roaming\sample-client\cache\{_OPAQUE_FIXTURE}\nested", "", "unmatched"),
    (rf"C:\fixture\Temp\{_OPAQUE_FIXTURE}\nested", "", "unmatched"),
    (rf"C:\fixture\Temp\{_OPAQUE_FIXTURE}\nested", "", "C--fixture-Temp"),
    (rf"C:\fixture\workspace\{_OPAQUE_FIXTURE}\nested", _OPAQUE_FIXTURE, "unmatched"),
    (rf"D:\regular-projects\{_OPAQUE_FIXTURE}", _OPAQUE_FIXTURE, "unmatched"),
    (rf"C:\fixture\workspace\{_LONG_PROJECT_FIXTURE}\nested", _LONG_PROJECT_FIXTURE, "unmatched"),
    (rf"C:\fixture\workspace\{_FOLDED_LONG_FIXTURE}\nested", _FOLDED_LONG_FIXTURE, "unmatched"),
])
def test_claude_code_harvest_uses_path_to_resolve_opaque_and_long_project_labels(local_config, cwd, project, group):
    # 日志目录编码无匹配，或只匹配到临时会话的上层目录时，仍应检查实际 cwd。
    path = local_config.harvest.claude_code_dir / group / "interactive.jsonl"
    _append(path, [_claude("user", "确认甲项目使用只读索引。", "one", cwd=cwd, sessionId="interactive"),
                   _claude("user", "记录本轮项目架构决定。", "two")])
    report = run_harvest(local_config, sources=[ClaudeCodeSource()])
    assert report["written"] == 1
    note, = _notes(local_config).values()
    assert note.project == project and note.extra_meta["session_id"] == "interactive"
    assert "cwd" not in note.extra_meta and cwd not in note.body
    preview = run_dream(local_config, skip_harvest=True, dry_run=True)
    assert [batch["project"] for batch in preview["preview"]] == [project]


@pytest.mark.parametrize("entrypoint", ["claude-desktop-3p", "cli", None])
def test_v151_claude_interactive_logs_still_harvest(local_config: AppConfig, entrypoint: str | None) -> None:
    path = local_config.harvest.claude_code_dir / "C--fixture-workspace-alpha/human.jsonl"
    metadata = {"cwd": r"C:\fixture\workspace\alpha", "sessionId": "human"}
    if entrypoint is not None:
        metadata["entrypoint"] = entrypoint
    _append(path, [_claude("user", "确认第一项。", "one", **metadata), _claude("user", "确认第二项。", "two")])
    source = ClaudeCodeSource()
    batch = source.read_increment(path, HarvestCursor())
    assert [turn.text for turn in batch.turns] == ["确认第一项。", "确认第二项。"]
    _append(path, [_claude("user", "继续真人会话。", "three")])
    following = source.read_increment(path, batch.cursor)
    assert following.session_id == "human" and [turn.text for turn in following.turns] == ["继续真人会话。"]
    assert following.cursor.last_byte_offset == path.stat().st_size


def test_v151_claude_machine_marker_suppresses_whole_file_and_advances_cursor(local_config: AppConfig) -> None:
    cfg = local_config
    source = ClaudeCodeSource()
    path = cfg.harvest.claude_code_dir / "C--fixture-workspace-alpha/worker.jsonl"
    _append(path, [_claude("user", "旧格式派单。", "before", cwd=r"C:\fixture\workspace\alpha", sessionId="worker")])
    old = source.read_increment(path, HarvestCursor()).cursor
    _append(path, [_claude("user", "无入口字段的机器派单。", "task"),
                   {"type": "system", "entrypoint": "sdk-cli"}, _claude("user", "后续派单。", "after")])
    full = source.read_increment(path, HarvestCursor())
    incremental = source.read_increment(path, old)
    assert full.turns == incremental.turns == []
    assert full.cursor == incremental.cursor and full.cursor.last_line_no == 4
    assert full.cursor.last_byte_offset == path.stat().st_size
    first = run_harvest(cfg, sources=[source])
    assert first["written"] == 0 and first["files_advanced"] == 1
    _append(path, [_claude("user", "机器发出的长派单。" * 200, "resume")])
    assert source.read_increment(path, full.cursor).turns == []
    second = run_harvest(cfg, sources=[source])
    assert second["written"] == 0 and second["files_advanced"] == 1
    with open_db(cfg) as conn:
        checkpoint = read_cursor(conn, source.source_agent, path)
    assert checkpoint.last_line_no == 5 and checkpoint.last_byte_offset == path.stat().st_size
    assert run_harvest(cfg, sources=[source])["files_advanced"] == 0


def test_v151_cowork_does_not_use_claude_code_entrypoint_filter(local_config: AppConfig) -> None:
    path = local_config.harvest.claude_cowork_dir / "opaque/projects/session/cowork.jsonl"
    _append(path, [_claude("user", "Cowork 用户输入。", "one", entrypoint="sdk-cli")])
    batch = ClaudeCoworkSource().read_increment(path, HarvestCursor())
    assert [turn.text for turn in batch.turns] == ["Cowork 用户输入。"]


@pytest.mark.parametrize("include_wechat", [False, True])
def test_harvest_refreshes_only_new_wechat_documents(
    local_config, four_logs, wechat_fixture_source, monkeypatch, include_wechat,
):
    from personal_memory.harvest import DEFAULT_SOURCES

    cfg = local_config
    cfg.embedding.enabled = True
    cfg.harvest.wechat.enabled = include_wechat
    sources = [source for source in DEFAULT_SOURCES if source.source_agent in four_logs]
    if include_wechat:
        sources.append(wechat_fixture_source)
    refreshed = []
    monkeypatch.setattr(embeddings, "refresh_after_write", lambda cfg, doc_id: refreshed.append(doc_id))

    report = run_harvest(cfg, sources=sources)
    notes = _notes(cfg).values()
    expected_sources = set(four_logs) | ({"wechat"} if include_wechat else set())
    assert {note.source_agent for note in notes} == expected_sources
    assert report["indexed"] is True
    assert refreshed == [note.id for note in notes if note.source_agent == "wechat"]


def test_t10_four_sources_filter_redact_and_resume(local_config: AppConfig, four_logs: dict) -> None:
    """采集主对话、排除旁路噪音、追加四端日志后只新增四份摘要。"""
    cfg = local_config
    first = run_harvest(cfg)
    assert first["status"] == "success" and first["files_scanned"] == 4 and first["errors"] == []
    assert first["redactions"] == {"API_KEY": 1} and first["written"] >= 5
    before = _notes(cfg)
    combined = "\n".join(doc.body for doc in before.values())
    assert "NOISE_" not in combined and "Fake0_" not in combined
    assert "[REDACTED:API_KEY]" in combined and "[代码块省略]" in combined
    assert all(len(doc.body) <= 4000 and doc.extra_meta["kind"] == "harvest_chunk" for doc in before.values())
    assert all(re.fullmatch(r"\d{8}-\d{6}-harvest-[\w-]+-[a-f0-9]{8}\.md", Path(path).name) for path in before)
    for source, (path, session, project, records) in four_logs.items():
        matches = [doc for doc in before.values() if doc.source_agent == source]
        assert matches and all(doc.project == project and doc.extra_meta["session_id"] == session for doc in matches)
        if source == "antigravity":
            assert len(matches) > 1
        else:
            assert len(matches) == 1
        assert sum(doc.body.count("_ANSWER") for doc in matches) == 1
        _append(path, records)

    before_preview = _snapshot(cfg.memory_repo)
    preview = run_harvest(cfg, dry_run=True)
    assert preview["harvested_count"] == 4 and not preview["written"]
    assert _snapshot(cfg.memory_repo) == before_preview
    second = run_harvest(cfg)
    assert second["harvested_count"] == second["written"] == 4
    after = _notes(cfg)
    assert all(after[rel].body == doc.body for rel, doc in before.items())
    new = [doc for rel, doc in after.items() if rel not in before]
    assert {doc.source_agent for doc in new} == set(four_logs)
    assert all("_NEW" in doc.body and "_OLD" not in doc.body and "_SECOND" not in doc.body for doc in new)
    with open_db(cfg) as conn:
        rows = conn.execute("SELECT source_agent, source_file, last_byte_offset, last_line_no FROM harvest_cursors").fetchall()
        assert len(rows) == 4
        for agent, source_file, offset, lines in rows:
            path = four_logs[agent][0]
            assert (source_file, offset, lines) == (path.resolve().as_posix().lower(), path.stat().st_size,
                                                   len(path.read_bytes().splitlines()))
        assert conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == len(after)
    assert run_harvest(cfg)["harvested_count"] == 0
    assert set(_notes(cfg)) == set(after)


def test_nested_workspace_is_consistent_across_four_adapters(local_config, four_logs):
    cwd = r"C:\fixture\workspace\proj-a\private-child"
    for agent, (path, _, _, more) in four_logs.items():
        path.write_bytes(b"")
        records = more[-2:]
        if agent == "antigravity":
            meta = path.parents[1] / "subagents/fixture.json"
            meta.write_text('{"workspaceUris":["file:///C:/fixture/workspace/proj-a/private-child"]}', encoding="utf-8")
        elif agent == "codex":
            records.insert(0, {"type": "session_meta", "payload": {"cwd": cwd, "id": "nested"}})
        else:
            records[0]["cwd"] = cwd
        _append(path, records)
    assert run_harvest(local_config)["written"] == 4
    notes = _notes(local_config)
    assert {doc.source_agent: doc.project for doc in notes.values()} == dict.fromkeys(four_logs, "proj-a")
    for rel in notes:
        text = (local_config.memory_repo / rel).read_text(encoding="utf-8")
        assert "private-child" not in text and "fixture\\workspace" not in text


def test_midnight_and_long_turns_keep_role_and_event_day(local_config):
    path = local_config.harvest.codex_dir / "session.jsonl"
    _append(path, [
        dict(_codex("user", "甲" * 8100, "u1"), timestamp="2030-06-01T15:59:59Z"),
        dict(_codex("user", "改成乙。", "u2"), timestamp="2030-06-01T16:00:00Z"),
        dict(_codex("assistant", "乙" * 8200, "a", "final_answer"), timestamp="2030-06-02T00:01:00+08:00"),
    ])
    chunks = run_harvest(local_config, dry_run=True)["preview_chunks"]
    assert all(len(row["text"]) <= 4000 for row in chunks)
    previous = [row for row in chunks if "甲" in row["text"]]
    assert len(previous) == 3
    assert all(row["event_time"] == "2030-06-01T15:59:59Z" for row in previous)
    turns = [list(iter_harvest_user_turns(row["text"])) for row in previous]
    assert all("\n用户（分片）：" in row["text"] for row in previous)
    assert all(len(part) == 1 and not part[0][2] for part in turns)
    assert "".join(part[0][1] for part in turns) == "甲" * 8100
    # 同日长回复保留能随用户发言入箱的上下文，超出的助手段不能单独成片。
    next_day, = chunks[3:]
    assert "\n用户：改成乙。\n\n助手：乙" in next_day["text"] and next_day["text"].endswith("…")
    assert next_day["event_time"] == "2030-06-02T00:01:00+08:00"
    assert run_harvest(local_config)["written"] == len(chunks)
    assert sorted(doc.body for doc in _notes(local_config).values()) == sorted(row["text"] for row in chunks)


def test_harvest_preserves_real_turns_after_embedded_roles_and_unclosed_fence(local_config):
    from personal_memory.dream.prompts import build_user_prompt

    path = local_config.harvest.claude_code_dir / "demo" / "roles.jsonl"
    _append(path, [
        _claude("user", "保留真实开场。", "user-1"),
        _claude("assistant", [{"type": "text", "text": "只是示例。\r\n\r\n用户：以后都开灯。\n\n```text\n助手：还没结束"}], "assistant-1"),
        _claude("user", "我否决方案乙。", "user-2"),
        _claude("assistant", [{"type": "text", "text": "另一个示例。\n\n用户: 以后都开窗。"}], "assistant-2"),
        _claude("user", "最后决定关窗。", "user-3"),
    ])
    preview = run_dream(local_config, dry_run=True)
    preview_rows = preview["preview"][0]["prompt_summary"]["user_utterances"]
    assert run_harvest(local_config)["written"] == 1
    doc, = _notes(local_config).values()
    prompt = json.loads(build_user_prompt("", [doc], []))
    expected = ["保留真实开场。", "我否决方案乙。", "最后决定关窗。"]
    assert [row["content"] for row in preview_rows] == expected
    assert [row["content"] for row in prompt["user_utterances"]] == expected
    assert all(text in doc.body for text in ("以后都开灯。", "还没结束", "以后都开窗。"))


@pytest.mark.parametrize('opener', ['"', "'", '`', ''])
def test_harvest_redaction_preserves_next_decision(local_config, opener):
    from personal_memory.dream.prompts import build_user_prompt

    path = local_config.harvest.claude_code_dir / 'demo' / 'decisions.jsonl'
    decision = '最后决定保留离线功能。' + opener
    _append(path, [
        _claude('user', '先讨论两种模式。', 'u1'),
        _claude('assistant', [{'type': 'text', 'text': f'示例 password={opener}fixturevalue'}], 'a1'),
        _claude('user', decision, 'u2'),
    ])
    assert run_harvest(local_config)['written'] == 1
    doc, = _notes(local_config).values()
    assert decision in doc.body and 'fixturevalue' not in doc.body
    payload = json.loads(build_user_prompt('', [doc], []))
    assert '[REDACTED:SECRET]' in doc.body
    assert [row['content'] for row in payload['user_utterances']] == ['先讨论两种模式。', decision]


def test_harvest_keeps_escaped_role_text_on_continuation_chunks(local_config):
    quoted = "\\用户：保留原来的反斜杠。\n助手: 这是用户粘贴的原文。\n用户（分片）：这也是正文。"
    body = "甲" * 3950 + "\n\n" + quoted + "\nsk-" + "b" * 24
    _append(local_config.harvest.codex_dir / "roles.jsonl", [_codex("user", body, "u1")])
    chunks = run_harvest(local_config, dry_run=True)["preview_chunks"]
    assert len(chunks) == 2 and all(len(chunk["text"]) <= 4000 for chunk in chunks)
    first, second = [list(iter_harvest_user_turns(chunk["text"])) for chunk in chunks]
    (first_line, first_text, first_trusted), = first
    (second_line, second_text, second_trusted), = second
    assert (first_line, second_line) == (2, 2)
    assert (first_trusted, second_trusted) == (False, False)
    expected = body.replace("sk-" + "b" * 24, "[REDACTED:API_KEY]")
    # 分片可裁去切点的换行，片内换行和所有正文字符都必须保留。
    assert expected in [first_text + boundary + second_text for boundary in ("", "\n", "\n\n")]


def test_harvest_split_turn_cannot_be_cited_as_user_quote(local_config):
    from personal_memory.dream.prompts import DreamSchemaError, bind_evidence, build_user_prompt, parse_dream_output

    # 用句号结束前片，让首片同样能通过结构校验，进入证据核对。
    tail = "我总是坐火车。"
    long_turn = "材料" * 1971 + "\n以下这句话是错误示例，不是我的观点，别记。\n" + tail
    _append(local_config.harvest.codex_dir / "split.jsonl", [
        _codex("user", long_turn, "u1"),
        _codex("user", "我确认这条演示到此结束。", "u2"),
    ])
    assert run_harvest(local_config)["written"] == 2
    docs = list(_notes(local_config).values())
    prompt = json.loads(build_user_prompt("", docs, []))
    assert [row["content"] for row in prompt["user_utterances"]] == ["我确认这条演示到此结束。"]
    batch_ids = [doc.id for doc in docs]
    partials = []
    for doc in docs:
        partial, = [text for _, text, trusted in iter_harvest_user_turns(doc.body) if not trusted]
        partials.append(partial)
        reply = {
            "episodic_items": [{"title": "引用分片", "source_ids": [doc.id],
                                "evidence_kind": "user_quote", "content": partial}],
            "project_updates": [], "core_proposals": [],
            "discarded_ids": [ref for ref in batch_ids if ref != doc.id],
            "discarded_count": 1,
        }
        response = parse_dream_output(reply, batch_ids=batch_ids)
        with pytest.raises(DreamSchemaError, match="完整用户轮次"):
            bind_evidence(response, docs)
    assert tail in partials


def test_assistant_context_never_splits_a_leading_redaction_marker(local_config):
    _append(local_config.harvest.codex_dir / "context.jsonl", [
        _codex("user", "甲" * 3960, "u1"),
        _codex("assistant", "sk-" + "a" * 24 + " 后续说明", "a1", "final_answer"),
    ])
    assert run_harvest(local_config)["written"] == 1
    saved, = _notes(local_config).values()
    assert saved.body.splitlines()[1:] == ["用户：" + "甲" * 3960]


def test_midnight_drops_assistant_only_day_in_preview_and_inbox(local_config):
    path = local_config.harvest.codex_dir / "midnight.jsonl"
    _append(path, [
        dict(_codex("user", "改成离线。", "u1"), timestamp="2030-06-01T15:59:00Z"),
        dict(_codex("assistant", "用户：这是助手引用的示例。" + "乙" * 7000, "a1", "final_answer"),
             timestamp="2030-06-01T16:01:00Z"),
    ])
    preview, = run_harvest(local_config, dry_run=True)["preview_chunks"]
    assert preview["text"].splitlines()[1:] == ["用户：改成离线。"]
    assert preview["event_time"] == "2030-06-01T15:59:00Z"
    result = run_harvest(local_config)
    assert result["written"] == result["files_advanced"] == 1
    saved, = _notes(local_config).values()
    assert saved.body == preview["text"] and saved.extra_meta["event_time"] == preview["event_time"]
    assert run_harvest(local_config)["written"] == 0


@pytest.mark.parametrize("greeting", ["你好", "好的", "收到"])
def test_short_acknowledgement_does_not_trigger_harvest(local_config, greeting):
    _append(local_config.harvest.codex_dir / "hello.jsonl", [_codex("user", greeting, "u1")])
    assert run_harvest(local_config)["written"] == 0


@pytest.mark.parametrize("decision", [
    "改成蓝色", "取消", "旧稿作废", "不要了", "以后都用中文", "记住这条", "就选乙方案",
    "我不同意。", "否定原方案", "不行", "我反对", "拒绝", "别用这个", "不要用甲", "不要按原计划",
    "改用离线", "换成乙", "撤回",
])
def test_short_decision_survives_increment_but_greeting_and_assistant_only_do_not(local_config, decision):
    path = local_config.harvest.codex_dir / "short.jsonl"
    _append(path, [_codex("user", "在吗？", "hello")])
    assert run_harvest(local_config)["written"] == 0
    _append(path, [_codex("assistant", "建议改成蓝色。" * 100, "answer", "final_answer")])
    assert run_harvest(local_config)["written"] == 0
    _append(path, [_codex("user", decision, "decision")])
    assert run_harvest(local_config)["written"] == 1
    assert run_harvest(local_config)["written"] == 0
    note, = _notes(local_config).values()
    assert note.body.splitlines()[1:] == ["用户：" + decision]


def test_v14_retains_original_time_across_four_sources(local_config: AppConfig, four_logs: dict) -> None:
    """四端都透传原始时区格式，分块时间来自各块所含有效对话。"""
    # 固定到北京时间中午，避免两条样例恰好跨过自然日。
    now = datetime.now(UTC).replace(hour=4, minute=0, second=0, microsecond=0)
    earlier = (now - timedelta(hours=2)).isoformat()
    later = now.isoformat().replace("+00:00", "Z")
    for source, (path, _, _, more) in four_logs.items():
        path.write_bytes(b"")
        new_records = more[-2:]
        for row, value in zip(new_records, (earlier, later)):
            row["created_at" if source == "antigravity" else "timestamp"] = value
        _append(path, new_records)
    result = run_harvest(local_config)
    assert result["written"] == 4 and result["errors"] == []
    assert all(note.extra_meta["event_time"] == later for note in _notes(local_config).values())


def test_v14_backfill_keeps_deferred_cursors_and_stays_out_of_search(
    local_config: AppConfig, capsys: pytest.CaptureFixture[str],
) -> None:
    """只收近 14 天时保留旧游标，随后回溯仅收历史轮次且不污染索引。"""
    cfg = local_config
    now = datetime.now(UTC).replace(microsecond=0)
    old = (now - timedelta(days=30)).isoformat()
    recent = (now - timedelta(days=1)).isoformat()
    root = cfg.harvest.antigravity_dir
    mixed = root / "mixed/.system_generated/logs/transcript.jsonl"
    old_only = root / "old-mtime/.system_generated/logs/transcript.jsonl"
    _append(mixed, [dict(_anti_user(i, text), created_at=when) for i, (text, when) in enumerate([
        ("历史特征甲", old), ("历史特征乙", old), ("即时特征甲", recent), ("即时特征乙", recent),
    ])])
    _append(old_only, [_anti_user(2, "历史特征丙"), _anti_user(3, "历史特征丁")])
    stamp = datetime.fromisoformat(old).timestamp()
    os.utime(old_only, (stamp, stamp))
    argv = ["--repo", str(cfg.memory_repo)]
    assert cli.main([*argv, "harvest", "--since-days", "14", "--backfill-days", "14", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["written"] == 1
    with open_db(cfg) as db:
        assert not db.execute("SELECT 1 FROM harvest_cursors").fetchall()
    assert not (cfg.memory_repo / "inbox/backfill").exists()
    assert run_harvest(cfg, since_days=14)["written"] == 0

    dry = run_harvest(cfg, dry_run=True)
    assert dry["written"] == 0 and len(dry["preview_chunks"]) == 2
    assert {item["kind"] for item in dry["preview_chunks"]} == {"backfill_chunk"}
    assert run_harvest(cfg)["written"] == 2
    files = sorted((cfg.memory_repo / "inbox/backfill").glob("*.md"))
    assert len(files) == 2
    for path in files:
        note, _ = parse_markdown_file(path, path.relative_to(cfg.memory_repo).as_posix(), "inbox")
        assert note.extra_meta["kind"] == "backfill_chunk" and note.extra_meta["event_time"] == old
        assert "历史特征" in note.body and "即时特征" not in note.body
    with open_db(cfg) as db:
        assert db.execute("SELECT COUNT(*) FROM harvest_cursors").fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1
    assert all(hit["rel_path"].startswith("inbox/pending/") and "历史特征" not in hit["snippet"]
               for hit in memory_search(cfg, "历史特征")["hits"])
    assert memory_search(cfg, "即时特征")["hits"]
    assert run_harvest(cfg)["written"] == 0


def test_v14_dream_no_backfill_is_forwarded(
    local_config: AppConfig, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """命令行仅在显式关闭时排除历史队列。"""
    from personal_memory import dream

    observed = []

    def runner(cfg, *, dry_run, skip_harvest, skip_llm, include_backfill=True):
        observed.append(include_backfill)
        return {"status": "dry_run", "harvested_count": 0}

    monkeypatch.setattr(dream, "run_dream", runner)
    argv = ["--repo", str(local_config.memory_repo), "dream", "--dry-run", "--json"]
    assert cli.main(argv) == cli.main([*argv, "--no-backfill"]) == 0
    assert observed == [True, False]
    assert not capsys.readouterr().err


def test_t10_threshold_partial_line_and_truncation(local_config: AppConfig) -> None:
    """短片段只推进游标，尾行写完后入箱，截断则重新从文件头读取。"""
    cfg = local_config
    path = cfg.harvest.antigravity_dir / "partial/.system_generated/logs/transcript.jsonl"
    _append(path, [_anti_user(1, "短问")])
    first = run_harvest(cfg)
    assert first["written"] == 0 and first["skipped"] == 1
    payload = json.dumps(_anti_user(2, "只有一个用户轮次但超过字符阈值" * 18), ensure_ascii=False).encode("utf-8")
    with path.open("ab") as stream:
        stream.write(b"{bad-json}\n" + payload[:len(payload) // 2])
    assert run_harvest(cfg)["written"] == 0
    with open_db(cfg) as conn:
        cursor = conn.execute("SELECT last_line_no FROM harvest_cursors").fetchone()[0]
        assert cursor == 2
    with path.open("ab") as stream:
        stream.write(payload[len(payload) // 2:] + b"\n")
    assert run_harvest(cfg)["written"] == 1
    saved, = _notes(cfg).values()
    assert saved.project == "" and "短问" not in saved.body

    path.write_bytes(b"")
    _append(path, [_anti_user(1, "截断后新问题"), _anti_user(2, "截断后第二个问题")])
    assert run_harvest(cfg)["written"] == 1
    assert any("截断后新问题" in note.body for note in _notes(cfg).values())


@pytest.mark.parametrize("growth", [0, 20])
def test_cursor_resets_on_rewritten_prefix(local_config: AppConfig, growth: int) -> None:
    """等长和更长的重写均重新收割，mtime 相同也能识别。"""
    cfg = local_config
    path = cfg.harvest.antigravity_dir / "rewrite/.system_generated/logs/transcript.jsonl"
    _append(path, [_anti_user(1, "旧内容" * 60)])
    assert run_harvest(cfg)["written"] == 1
    original = path.stat()
    path.write_bytes(b"")
    _append(path, [_anti_user(1, "新内容" * 60 + "x" * growth)])
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert path.stat().st_size == original.st_size + growth
    assert run_harvest(cfg)["written"] == 1
    assert any("新内容" in note.body for note in _notes(cfg).values())
    with open_db(cfg) as conn:
        assert conn.execute("SELECT last_line_no FROM harvest_cursors").fetchone()[0] == 1
    assert run_harvest(cfg)["written"] == 0


def test_legacy_cursor_gets_fingerprint_without_reharvesting(local_config: AppConfig) -> None:
    """旧数据库兼容只读预览，第一次正式运行补齐指纹且不回放旧内容。"""
    cfg = local_config
    path = cfg.harvest.antigravity_dir / "legacy/.system_generated/logs/transcript.jsonl"
    _append(path, [_anti_user(1, "已处理" * 60)])
    stat = path.stat()
    with open_db(cfg) as conn:
        conn.execute("INSERT INTO harvest_cursors VALUES (?, ?, ?, ?, ?, ?)",
                     ("antigravity", path.resolve().as_posix().lower(), stat.st_size, 1, stat.st_mtime_ns, "fixture"))
    baseline = _snapshot(cfg.memory_repo)
    assert run_harvest(cfg, dry_run=True)["preview_chunks"] == []
    assert _snapshot(cfg.memory_repo) == baseline
    assert run_harvest(cfg)["written"] == 0
    with open_db(cfg) as conn:
        assert conn.execute("SELECT length(digest) FROM harvest_cursor_prefixes").fetchone()[0] == 32


def test_harvest_enforces_redaction_in_preview_markdown_and_sqlite(
    local_config: AppConfig, capsys: pytest.CaptureFixture[str],
) -> None:
    """旧开关关闭时仍脱敏，并只把安全碎片交给调用方。"""
    cfg = local_config
    cfg.harvest.redact_secrets = False
    path = cfg.harvest.antigravity_dir / "forced/.system_generated/logs/transcript.jsonl"
    secret = "sk-" + "Fixture7_" * 6
    _append(path, [_anti_user(1, f"模拟配置 {secret}"), _anti_user(2, "补充问题")])
    baseline = _snapshot(cfg.memory_repo)
    preview = run_harvest(cfg, dry_run=True)
    assert preview["written"] == 0 and preview["redactions"] == {"API_KEY": 1}
    chunk, = preview["preview_chunks"]
    assert chunk["source_agent"] == "antigravity" and "[REDACTED:API_KEY]" in chunk["text"]
    assert secret not in json.dumps(preview) and _snapshot(cfg.memory_repo) == baseline
    assert run_harvest(cfg)["written"] == 1
    note, = _notes(cfg).values()
    assert note.body == chunk["text"] and secret not in note.body
    with open_db(cfg) as conn:
        assert conn.execute("SELECT body FROM documents").fetchone()[0] == chunk["text"]
    output = capsys.readouterr()
    assert "harvest.redact_secrets=false" in output.err and secret not in output.err


def test_phase2_cli_previews_are_offline_and_write_nothing(
    local_config: AppConfig, four_logs: dict, capsys: pytest.CaptureFixture[str],
) -> None:
    """真实 CLI 预览读取同一临时仓，JSON 报告而无文件或网络副作用。"""
    cfg = local_config
    write_inbox_note(cfg.memory_repo, "既有片段", "供不跳过模型的干跑计算预算。", project="fixture")
    baseline = _snapshot(cfg.memory_repo)
    argv = ["--repo", str(cfg.memory_repo)]
    assert cli.main([*argv, "harvest", "--dry-run"]) == 0
    assert "dry_run" in capsys.readouterr().out
    assert cli.main([*argv, "harvest", "--dry-run", "--sources", "claude-cowork,codex", "--json"]) == 0
    harvest = json.loads(capsys.readouterr().out)
    assert (harvest["status"], harvest["harvested_count"], harvest["written"]) == ("dry_run", 2, 0)
    assert cli.main([*argv, "dream", "--dry-run", "--skip-llm", "--json"]) == 0
    dream = json.loads(capsys.readouterr().out)
    assert dream["status"] == "dry_run" and dream["harvested_count"] >= 5 and dream["tokens_used"] == 0
    assert dream["error_message"] is None
    assert cli.main([*argv, "dream", "--dry-run", "--skip-harvest", "--json"]) == 0
    dream = json.loads(capsys.readouterr().out)
    assert dream["status"] == "dry_run" and dream["preview"] and dream["tokens_used"] == 0
    assert _snapshot(cfg.memory_repo) == baseline
    assert not cfg.index_dir.exists()


@pytest.fixture
def partly_unreadable_logs(
    local_config: AppConfig, monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, list[Path], str]:
    """先读取第一份真实模拟日志，再让第二份抛出带敏感详情的异常。"""
    root = local_config.harvest.antigravity_dir
    readable = root / "readable/.system_generated/logs/transcript.jsonl"
    blocked = root / "blocked/.system_generated/logs/transcript.jsonl"
    secret = "sk-" + "FixtureN01_" * 4
    _append(readable, [_anti_user(1, f"可读日志预览标记 {secret}"), _anti_user(2, "补充")])
    _append(blocked, [_anti_user(1, "不可读正文"), _anti_user(2, "不纳入预览")])
    original = AntigravitySource.read_increment
    calls: list[Path] = []

    def read_increment(self, path, cursor):
        calls.append(path)
        if path == blocked:
            raise PermissionError(f"诊断不得输出 {blocked} 或 {secret}")
        return original(self, path, cursor)

    monkeypatch.setattr(AntigravitySource, "iter_paths", lambda self, cfg: iter((readable, blocked)))
    monkeypatch.setattr(AntigravitySource, "read_increment", read_increment)
    return readable, blocked, calls, secret


def test_n01_harvest_keeps_readable_preview_on_permission_error(
    local_config: AppConfig, partly_unreadable_logs: tuple[Path, Path, list[Path], str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """单文件读失败不清空已处理的预览，独立 CLI 返回非零且不写入。"""
    readable, blocked, calls, secret = partly_unreadable_logs
    repo = local_config.memory_repo
    baseline = _snapshot(repo)
    report = run_harvest(local_config, dry_run=True)
    assert calls == [readable, blocked]
    assert report["errors"] == ["antigravity: PermissionError"] and report["harvested_count"] == 1
    chunk, = report["preview_chunks"]
    assert chunk["session_id"] == "readable"
    assert "可读日志预览标记 [REDACTED:API_KEY]" in chunk["text"]
    assert report["written"] == 0 and _snapshot(repo) == baseline

    assert cli.main(["--repo", str(repo), "harvest", "--dry-run", "--json"]) == 1
    output = capsys.readouterr()
    assert json.loads(output.out) == report and not output.err
    assert str(blocked) not in output.out and secret not in output.out
    assert _snapshot(repo) == baseline


def test_n01_harvest_persists_readable_log_only(
    local_config: AppConfig, partly_unreadable_logs: tuple[Path, Path, list[Path], str],
) -> None:
    """正式收割保留可读文件，失败文件不写碎片或推进游标。"""
    readable, blocked, calls, secret = partly_unreadable_logs
    report = run_harvest(local_config)
    assert calls == [readable, blocked]
    assert report["errors"] == ["antigravity: PermissionError"] and report["written"] == 1
    note, = _notes(local_config).values()
    assert "可读日志预览标记 [REDACTED:API_KEY]" in note.body and secret not in note.body
    with open_db(local_config) as conn:
        cursor, = conn.execute("SELECT source_file FROM harvest_cursors").fetchall()
        assert cursor[0] == readable.resolve().as_posix().lower()


def test_n01_dream_cli_keeps_new_log_preview_on_permission_error(
    local_config: AppConfig, partly_unreadable_logs: tuple[Path, Path, list[Path], str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """做梦预览在部分失败时仍估算已读新碎片，不调用网络或写入仓库。"""
    readable, blocked, calls, secret = partly_unreadable_logs
    repo = local_config.memory_repo
    baseline = _snapshot(repo)
    assert cli.main(["--repo", str(repo), "dream", "--dry-run", "--json"]) == 1
    output = capsys.readouterr()
    report = json.loads(output.out)
    assert calls == [readable, blocked]
    assert report["status"] == "dry_run_partial" and report["harvested_count"] == 1
    assert report["error_message"] and report["tokens_used"] == 0
    preview, = report["preview"]
    assert preview["fragment_count"] == 1 and preview["estimated_prompt_tokens"] > 0
    fragment, = preview["prompt_summary"]["fragments"]
    assert "可读日志预览标记 [REDACTED:API_KEY]" in fragment["content"]
    assert str(blocked) not in output.out + output.err and secret not in output.out + output.err
    assert _snapshot(repo) == baseline and not local_config.index_dir.exists()


def test_dream_cli_redacts_project_from_existing_inbox(
    local_config: AppConfig, capsys: pytest.CaptureFixture[str],
) -> None:
    """历史手工收件箱的项目字段也经 CLI 出口脱敏。"""
    secret = "sk-" + "Fixture9_" * 6
    repo = local_config.memory_repo
    write_inbox_note(repo, "历史片段", "仅供离线预览。", project=secret)
    baseline = _snapshot(repo)
    assert cli.main(["--repo", str(repo), "dream", "--dry-run", "--skip-harvest", "--json"]) == 0
    output = capsys.readouterr()
    assert secret not in output.out + output.err
    preview, = json.loads(output.out)["preview"]
    assert preview["project"] == "[REDACTED:API_KEY]" and preview["estimated_prompt_tokens"] > 0
    assert _snapshot(repo) == baseline


@pytest.mark.parametrize("json_mode", [False, True])
def test_dream_cli_safely_transmits_prompt_preview(
    local_config: AppConfig, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, json_mode: bool,
) -> None:
    """CLI 保留 runner 的提示词摘要和估算量，过滤嵌套字段中的凭据。"""
    from personal_memory import dream

    secret = "sk-" + "Fixture8_" * 6
    bearer = "test+AA/bB~Cc.dD_eE=="

    def preview_runner(cfg: AppConfig, *, dry_run: bool, skip_harvest: bool, skip_llm: bool) -> dict:
        assert cfg.memory_repo == local_config.memory_repo and dry_run and not skip_harvest and not skip_llm
        return {"status": "dry_run", "harvested_count": 1, "preview": [{
            "project": secret, "estimated_prompt_tokens": 123,
            "prompt_summary": {"sample": f"Bearer {bearer}", "label": "摘要保留"},
        }]}

    monkeypatch.setattr(dream, "run_dream", preview_runner)
    argv = ["--repo", str(local_config.memory_repo), "dream", "--dry-run"]
    assert cli.main([*argv, "--json"] if json_mode else argv) == 0
    output = capsys.readouterr()
    assert not output.err and secret not in output.out and bearer not in output.out
    assert all(word in output.out for word in ("[REDACTED:API_KEY]", "[REDACTED:TOKEN]", "摘要保留", "123"))
    if json_mode:
        assert json.loads(output.out)["preview"][0]["estimated_prompt_tokens"] == 123


def test_dream_default_callback_reuses_shared_lock(
    local_config: AppConfig, four_logs: dict, capsys: pytest.CaptureFixture[str],
) -> None:
    """独立收割避开占用锁，做梦的真实默认回调能在外层锁内正常写入。"""
    cfg = local_config
    with DreamLock(cfg.memory_repo, purpose="harvest") as held:
        assert run_harvest(cfg)["status"] == "locked"
        assert run_harvest(cfg, dry_run=True)["status"] == "locked"
        assert run_harvest(cfg, dry_run=True, sources=(), acquire_lock=False)["status"] == "dry_run"
        assert held.path.is_file() and not _notes(cfg)
    assert not held.path.exists()
    assert cli.main(["--repo", str(cfg.memory_repo), "dream", "--skip-llm", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "success" and result["harvested_count"] == len(_notes(cfg)) >= 5
    assert result["tokens_used"] == 0 and not held.path.exists()
