"""使用虚构会话及 MCP 工具响应验证自动同步。"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from mcp import types

from personal_memory.config import WeChatHarvestConfig
from personal_memory.mcp_server.tools import memory_search


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
START = "2026-12-20T12:00:00+08:00"
LATEST = "2026-12-20T12:03:00+08:00"
GROUP = "虚构铜雀演示群"
SESSION = "fictional-demo-room"


@pytest.fixture
def sync():
    script = SCRIPTS / "sync_moect_mcp.py"
    assert script.is_file(), "缺少微信同步脚本"
    spec = importlib.util.spec_from_file_location("sync_moect_mcp", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def conversation(session=SESSION, name=GROUP, latest=LATEST):
    return dict(session_id=session, name=name, category="group", last_message_at=latest)


def message(message_id, time=LATEST, sender=" Example-Self ", kind="text", text="确认虚构演示安排"):
    return dict(message_id=message_id, time=time, sender=sender, kind=kind, text=text, text_truncated=False)


def messages(rows, next_cursor=None, session=SESSION):
    return dict(session_id=session, messages=rows, next_cursor=next_cursor)


@pytest.fixture
def environment(sync, monkeypatch, memory_cfg, tmp_path, capsys):
    export = tmp_path / "fictional-exports"
    export.mkdir()
    executable = tmp_path / "Mock MoectMCP.exe"
    executable.touch()
    memory_cfg.harvest.wechat = WeChatHarvestConfig(
        enabled=True,
        export_dir=export,
        work_contacts=[f" {GROUP} "],
        personal_contacts=["FICTIONAL-PERSONAL"],
        self_names=[" example-self "],
    )
    calls = []
    responses = {}

    @asynccontextmanager
    async def stdio_client(server, *, errlog):
        assert Path(server.command) == executable
        yield None, None

    class Session:
        def __init__(self, read, write, **kwargs):
            self.initialized = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def initialize(self):
            self.initialized = True

        async def call_tool(self, tool, arguments):
            assert self.initialized
            calls.append((tool, arguments))
            key = (tool, arguments.get("offset")) if tool == "list_conversations" else (
                tool, arguments["session_id"], arguments.get("cursor", ""),
            )
            reply = responses[key]
            if isinstance(reply, types.CallToolResult):
                return reply
            if tool == "list_conversations":
                return types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(reply))])
            return types.CallToolResult(content=[], structured_content=reply)

    monkeypatch.setattr(sync, "stdio_client", stdio_client)
    monkeypatch.setattr(sync, "ClientSession", Session)
    monkeypatch.setattr(sync, "load_config", lambda config, repo: memory_cfg)
    monkeypatch.setenv("MOECT_MCP_EXE", str(executable))

    def run(*args, exit_code=0):
        calls.clear()
        code = sync.main(["--json", *args])
        output = capsys.readouterr()
        assert code == exit_code, output
        return json.loads(output.out), output.err

    def reply(rows, *, latest=LATEST):
        responses["list_conversations", 0] = dict(conversations=[conversation(latest=latest)], next_offset=None)
        responses["read_messages", SESSION, ""] = messages(rows)

    return memory_cfg, export, calls, responses, run, reply


def read_exports(export):
    return {
        data["chat_info"]["talker_id"]: data
        for path in (export / "moect-mcp-sync").glob("session-*.json")
        for data in [json.loads(path.read_text(encoding="utf-8"))]
    }


def test_pages_whitelist_and_filters_message_type_and_sender(environment):
    cfg, export, calls, responses, run, _ = environment
    responses.update({
        ("list_conversations", 0): dict(
            conversations=[conversation(), conversation("blocked", GROUP + "分组")], next_offset=50,
        ),
        ("list_conversations", 50): dict(
            conversations=[conversation("fictional-personal", "虚构独立会话")], next_offset=None,
        ),
        ("read_messages", SESSION, ""): messages([
            message("self"), message("image", kind="image", text="虚构图片占位"),
        ], next_cursor="next-page"),
        ("read_messages", SESSION, "next-page"): messages([
            message("other", sender="example-self-extra", text="虚构对方回复"), message("self"),
        ]),
        ("read_messages", "fictional-personal", ""): messages([message("personal")], session="fictional-personal"),
    })

    summary, _ = run("--since", START, "--no-harvest")

    assert summary == {"status": "success", "scanned": 2, "updated": 2, "new_messages": 3, "harvested": 0}
    assert [(tool, args.get("session_id")) for tool, args in calls] == [
        ("list_conversations", None), ("read_messages", SESSION), ("read_messages", SESSION),
        ("list_conversations", None), ("read_messages", "fictional-personal"),
    ]
    assert all(args["limit"] == 50 for _, args in calls)
    exports = read_exports(export)
    assert set(exports) == {SESSION, "fictional-personal"}
    assert exports[SESSION] == {
        "chat_info": dict(talker_id=SESSION, nick_name=GROUP, type="group"),
        "messages": [
            dict(msg_id="self", is_sender=True, sender=" Example-Self ", type=1, type_name="文本",
                 content="确认虚构演示安排", datetime=LATEST),
            dict(msg_id="other", is_sender=False, sender="example-self-extra", type=1, type_name="文本",
                 content="虚构对方回复", datetime=LATEST),
        ],
    }
    assert not (cfg.memory_repo / "inbox").exists()


def test_since_applies_only_on_first_run_and_state_skips_unchanged_session(environment):
    _, export, calls, _, run, reply = environment
    reply([message("old", "2026-12-20T03:59:59Z"), message("boundary", "2026-12-20T04:00:00Z"), message("first")])
    assert run("--since", START, "--no-harvest")[0]["new_messages"] == 2
    assert datetime.fromisoformat(calls[1][1]["start"]) == datetime.fromisoformat(START)
    assert [row["msg_id"] for row in read_exports(export)[SESSION]["messages"]] == ["boundary", "first"]

    assert run("--since", START, "--no-harvest")[0]["new_messages"] == 0
    assert [tool for tool, _ in calls] == ["list_conversations"]

    new_time = "2026-12-20T12:05:00+08:00"
    reply([message("first"), message("same-time"), message("second", new_time), message("image", new_time, kind="image")], latest=new_time)
    assert run("--since", "2027-01-01T00:00:00Z", "--no-harvest")[0]["new_messages"] == 2
    assert datetime.fromisoformat(calls[1][1]["start"]) == datetime.fromisoformat(LATEST)
    assert [row["msg_id"] for row in read_exports(export)[SESSION]["messages"]] == ["boundary", "first", "same-time", "second"]
    state = json.loads((export / "moect-mcp-sync" / ".sync_state.json").read_text(encoding="utf-8"))
    assert datetime.fromisoformat(state["sessions"][SESSION]["last_synced_at"]) == datetime.fromisoformat(new_time)
    assert set(state["sessions"][SESSION]["last_message_ids"]) == {"boundary", "first", "same-time", "second"}


def test_dry_run_reports_changes_without_writing_exports_or_memory(environment):
    cfg, export, calls, _, run, reply = environment
    now = datetime.now(UTC)
    reply([message("preview", now.isoformat())], latest=now.isoformat())

    summary, _ = run("--dry-run")

    assert summary == {"status": "dry_run", "scanned": 1, "updated": 1, "new_messages": 1, "harvested": 0}
    assert now - timedelta(days=1) <= datetime.fromisoformat(calls[1][1]["start"]) < now - timedelta(hours=23)
    assert list(export.iterdir()) == []
    assert list(cfg.memory_repo.iterdir()) == []


@pytest.mark.parametrize("disabled", [True, False])
def test_disabled_or_empty_whitelist_never_connects(environment, disabled):
    cfg, export, calls, _, run, _ = environment
    cfg.harvest.wechat.enabled = not disabled
    if not disabled:
        cfg.harvest.wechat.work_contacts = [" "]
        cfg.harvest.wechat.personal_contacts = []

    summary, _ = run()

    assert summary["status"] == "skipped"
    assert calls == []
    assert list(export.iterdir()) == []


@pytest.mark.skipif(os.name != "nt", reason="目录联接仅适用于 Windows")
@pytest.mark.parametrize("link_at", ["root", "parent", "subdir"])
def test_rejects_directory_junction_before_connecting(environment, tmp_path, link_at):
    cfg, export, calls, _, run, _ = environment
    target = tmp_path / "fictional-target"
    target.mkdir()
    if link_at == "parent":
        (target / "inner").mkdir()
    junction = export / "moect-mcp-sync" if link_at == "subdir" else tmp_path / "fictional-junction"
    result = subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(junction), str(target)], capture_output=True)
    assert result.returncode == 0, result.stderr
    try:
        if link_at != "subdir":
            cfg.harvest.wechat.export_dir = junction / "inner" if link_at == "parent" else junction
        summary, _ = run(exit_code=1)
        assert summary["status"] == "error"
        assert calls == []
        assert [p.name for p in target.iterdir()] == (["inner"] if link_at == "parent" else [])
    finally:
        junction.rmdir()


def test_mcp_error_body_is_not_printed_or_committed(environment):
    _, export, _, responses, run, reply = environment
    reply([])
    marker = "虚构错误里的正文不能输出"
    responses["read_messages", SESSION, ""] = types.CallToolResult(
        is_error=True, content=[types.TextContent(type="text", text=marker)],
    )

    summary, stderr = run("--since", START, exit_code=1)

    assert summary["status"] == "error"
    assert marker not in json.dumps(summary, ensure_ascii=False) + stderr
    assert not (export / "moect-mcp-sync" / ".sync_state.json").exists()
    assert read_exports(export) == {}


def test_harvest_retries_after_failure_and_real_search_finds_synced_text(environment, sync, monkeypatch):
    cfg, export, calls, _, run, reply = environment
    now = datetime.now(UTC).isoformat()
    body = "不同意改期，鹤鸣验收仍用离线样例"
    reply([message("searchable", now, text=body)], latest=now)
    real_harvest = sync.run_harvest
    invoked = []

    def harvest(config, *, sources, backfill_days):
        invoked.append((sources[0].source_agent, backfill_days))
        if len(invoked) == 1:
            return {"status": "locked"}
        return real_harvest(config, sources=sources, backfill_days=backfill_days)

    monkeypatch.setattr(sync, "run_harvest", harvest)

    first, _ = run(exit_code=1)
    assert first["new_messages"] == 1
    assert read_exports(export)[SESSION]["messages"][0]["content"] == body
    second, _ = run()
    assert [tool for tool, _ in calls] == ["list_conversations"]
    assert second["new_messages"] == 0 and second["harvested"] == 1
    assert invoked == [("wechat", 14), ("wechat", 14)]
    hits = memory_search(cfg, "鹤鸣验收", project="wechat-work")["hits"]
    assert any(hit["title"] == f"微信会话：{GROUP}" and hit["rel_path"].startswith("inbox/pending/") for hit in hits)
    assert run()[0]["harvested"] == 0
    assert len(invoked) == 2


@pytest.mark.skipif(os.name != "nt", reason="计划任务脚本仅适用于 Windows")
def test_task_script_builds_daily_triggers_and_supports_unregistration_preview(tmp_path):
    executable = tmp_path / "Mock MoectMCP.exe"
    executable.touch()
    script = SCRIPTS / "register_wechat_sync_task.ps1"
    powershell = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass"]
    result = subprocess.run(
        [*powershell, "-File", str(script), "-MoectMcpPath", str(executable), "-WhatIf"],
        capture_output=True, timeout=30,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    registration = json.loads(result.stdout.decode("oem").splitlines()[-1])
    assert registration["TaskName"] == "PersonalMemory-WeChatSync"
    assert registration["TriggerTimes"] == ["12:30", "20:30"]
    assert registration["Arguments"] == f'//B //NoLogo "{SCRIPTS / "run_wechat_sync_hidden.vbs"}" "{executable}"'
    assert Path(registration["Execute"]).name == "wscript.exe"
    assert registration["LogonType"] == "Interactive"
    assert registration["MultipleInstances"] == "IgnoreNew"
    preview = subprocess.run(
        [*powershell, "-File", str(script), "-Unregister", "-WhatIf"], capture_output=True, timeout=30,
    )
    assert preview.returncode == 0, (preview.stdout, preview.stderr)
    assert b"PersonalMemory-WeChatSync" in preview.stdout


@pytest.mark.skipif(os.name != "nt", reason="隐藏启动器仅适用于 Windows")
def test_hidden_wrapper_forwards_path_and_child_exit_code(tmp_path):
    project = tmp_path / "mock project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    venv = project / ".venv"
    python = venv / "Scripts" / "python.exe"
    python.parent.mkdir(parents=True)
    shutil.copyfile(sys.executable, python)
    shutil.copyfile(Path(sys.prefix) / "pyvenv.cfg", venv / "pyvenv.cfg")
    wrapper = scripts / "run_wechat_sync_hidden.vbs"
    shutil.copyfile(SCRIPTS / wrapper.name, wrapper)
    received = project / "received.json"
    (scripts / "sync_moect_mcp.py").write_text(
        'import json, sys\nfrom pathlib import Path\n'
        'Path("received.json").write_text(json.dumps(sys.argv[1:]), encoding="utf-8")\n'
        'raise SystemExit(23)\n', encoding="utf-8",
    )
    command = ["cscript.exe", "//B", "//NoLogo", str(wrapper)]

    assert subprocess.run(command, capture_output=True, timeout=15).returncode == 2
    executable = project / "Mock %FICTITIOUS_VAR% MoectMCP.exe"
    env = os.environ | {"FICTITIOUS_VAR": "expanded"}
    result = subprocess.run([*command, str(executable)], env=env, capture_output=True, timeout=15)

    assert result.returncode == 23
    assert json.loads(received.read_text(encoding="utf-8")) == ["--moect-mcp", str(executable)]
