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
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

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


def test_since_applies_only_on_first_run_and_state_overlaps_unchanged_session(environment):
    _, export, calls, _, run, reply = environment
    reply([message("old", "2026-12-20T03:59:59Z"), message("boundary", "2026-12-20T04:00:00Z"), message("first")])
    assert run("--since", START, "--no-harvest")[0]["new_messages"] == 2
    assert datetime.fromisoformat(calls[1][1]["start"]) == datetime.fromisoformat(START)
    assert [row["msg_id"] for row in read_exports(export)[SESSION]["messages"]] == ["boundary", "first"]

    assert run("--since", START, "--no-harvest")[0]["new_messages"] == 0
    assert [tool for tool, _ in calls] == ["list_conversations", "read_messages"]

    new_time = "2026-12-20T12:05:00+08:00"
    reply([message("first"), message("same-time"), message("second", new_time), message("image", new_time, kind="image")], latest=new_time)
    assert run("--since", "2027-01-01T00:00:00Z", "--no-harvest")[0]["new_messages"] == 2
    assert datetime.fromisoformat(calls[1][1]["start"]) == datetime.fromisoformat(LATEST) - timedelta(seconds=5)
    assert [row["msg_id"] for row in read_exports(export)[SESSION]["messages"]] == ["boundary", "first", "same-time", "second"]
    state = json.loads((export / "moect-mcp-sync" / ".sync_state.json").read_text(encoding="utf-8"))
    assert datetime.fromisoformat(state["sessions"][SESSION]["last_synced_at"]) == datetime.fromisoformat(new_time)
    assert set(state["sessions"][SESSION]["last_message_ids"]) == {"boundary", "first", "same-time", "second"}


def _health(export):
    raw = (export / "moect-mcp-sync" / ".sync_health.json").read_bytes()
    assert raw.endswith(b"\n") and b"\r" not in raw
    text = raw.decode("utf-8")
    assert all(value not in text for value in (GROUP, SESSION, "虚构", export.name, "Example-Self"))
    return json.loads(text)


def test_same_second_late_and_overlapping_pages_do_not_repeat_or_rewind(environment):
    _, export, calls, responses, run, reply = environment
    reply([message("known")])
    run("--since", START, "--no-harvest")
    responses["read_messages", SESSION, ""] = messages([
        message("known"), message("late"), message("too-old", "2026-12-20T12:02:54+08:00"),
    ], next_cursor="more")
    responses["read_messages", SESSION, "more"] = messages([
        message("late"), message("overlap", "2026-12-20T12:02:56+08:00"),
    ])
    assert run("--no-harvest")[0]["new_messages"] == 2
    assert run("--no-harvest")[0]["new_messages"] == 0
    assert {args["start"] for _, args in calls[1:]} == {"2026-12-20T04:02:55+00:00"}
    assert [m["msg_id"] for m in read_exports(export)[SESSION]["messages"]] == ["known", "overlap", "late"]
    assert _health(export)["pending_harvest"] is True


def test_same_second_new_messages_reset_unchanged_scans(environment):
    from personal_memory.harvest.wechat_sync_status import read_wechat_sync_health

    cfg, export, _, _, run, reply = environment
    reply([])
    run("--since", START)
    run()
    assert _health(export)["consecutive_unchanged_scans"] == 1

    reply([message("late")])
    assert run()[0]["new_messages"] == 1
    assert _health(export)["consecutive_unchanged_scans"] == 0
    run()
    assert _health(export)["consecutive_unchanged_scans"] == 1
    now = datetime.fromisoformat(LATEST) + timedelta(hours=25)
    assert read_wechat_sync_health(cfg, now=now)["state"] == "ok"


def test_checkpoint_recovery_does_not_report_saved_rows_as_new(environment):
    _, export, _, _, run, reply = environment
    reply([message("saved")])
    run("--since", START, "--no-harvest")
    stamp = _health(export)["last_new_message_at"]
    folder = export / "moect-mcp-sync"
    state = folder / ".sync_state.json"
    state.write_text('{"sessions":{},"harvest_pending":true}', encoding="utf-8")
    summary, _ = run("--since", START, "--no-harvest")
    assert summary["new_messages"] == summary["updated"] == 0
    assert _health(export)["last_new_message_at"] == stamp
    assert read_exports(export)[SESSION]["messages"][0]["msg_id"] == "saved"
    assert json.loads(state.read_text(encoding="utf-8"))["sessions"][SESSION]["last_message_ids"] == ["saved"]


def test_overlap_does_not_cross_initial_since_or_rewind_when_empty(environment):
    _, export, calls, _, run, reply = environment
    reply([], latest=START)
    run("--since", START, "--no-harvest")
    reply([message("excluded", "2026-12-20T03:59:59Z"), message("boundary", START)], latest=START)
    assert run("--no-harvest")[0]["new_messages"] == 1
    assert datetime.fromisoformat(calls[1][1]["start"]) == datetime.fromisoformat(START)
    assert [m["msg_id"] for m in read_exports(export)[SESSION]["messages"]] == ["boundary"]


def test_no_new_records_source_not_scan_time_and_quiet_until_two_unchanged_scans(environment):
    cfg, export, _, responses, run, reply = environment
    reply([], latest=START)
    responses["list_conversations", 0]["snapshot_refreshed_at"] = LATEST
    run("--since", LATEST)
    first = _health(export)
    assert first["status"] == "no_new" and first["last_attempt_at"] and first["last_connected_at"]
    assert datetime.fromisoformat(first["source_latest_message_at"]) == datetime.fromisoformat(START)
    assert datetime.fromisoformat(first["source_snapshot_refreshed_at"]) == datetime.fromisoformat(LATEST)
    assert first["last_harvest_at"] == first["last_new_message_at"] == first["last_error_code"] == ""
    assert first["consecutive_unchanged_scans"] == 0 and not first["pending_harvest"]
    from personal_memory.harvest.wechat_sync_status import read_wechat_sync_health

    reply([], latest=START)
    run("--since", LATEST)
    assert _health(export)["source_snapshot_refreshed_at"] == ""
    limit = datetime.fromisoformat(START) + timedelta(hours=24)
    for now in (limit, limit + timedelta(hours=1)):
        health = read_wechat_sync_health(cfg, now=now)
        assert health["state"] == "ok" and health["hint"] == ""
    run("--since", LATEST)
    assert read_wechat_sync_health(cfg, now=limit)["hint"] == ""
    health = read_wechat_sync_health(cfg, now=limit + timedelta(seconds=1))
    assert health["state"] == "stale_hint" and "手动" in health["hint"] and "24" in health["hint"]
    reply([])
    run("--since", LATEST)
    assert _health(export)["consecutive_unchanged_scans"] == 0


@pytest.mark.parametrize("result", ["auth_required", "no_whitelist_match", "connect_error"])
def test_scan_outcome_is_sanitized_and_prior_connection_survives_failure(environment, monkeypatch, sync, result):
    cfg, export, _, responses, run, reply = environment
    reply([])
    run("--since", START)
    previous = _health(export)
    if result == "auth_required":
        responses["list_conversations", 0] = types.CallToolResult(
            is_error=True, content=[types.TextContent(type="text", text="未授权 虚构敏感错误")],
        )
    elif result == "no_whitelist_match":
        responses["list_conversations", 0] = dict(conversations=[conversation("other", "虚构未匹配")], next_offset=None)
    else:
        def fail(*args, **kwargs):
            raise OSError("虚构连接错误")
        monkeypatch.setattr(sync, "stdio_client", fail)
    run(exit_code=int(result != "no_whitelist_match"))
    current = _health(export)
    assert current["status"] == result
    if result == "connect_error":
        assert current["last_connected_at"] == previous["last_connected_at"]
    from personal_memory.harvest.wechat_sync_status import read_wechat_sync_health

    health = read_wechat_sync_health(cfg)
    assert health["state"] == ("error" if result == "connect_error" else result) and health["hint"]


@pytest.mark.parametrize("failure", ["preflight", "lock"])
def test_startup_failure_records_sanitized_config_error(environment, failure):
    cfg, export, calls, _, run, _ = environment
    from personal_memory.harvest.wechat_sync_status import read_wechat_sync_health

    folder = export / "moect-mcp-sync"
    if failure == "preflight":
        cfg.harvest.wechat.personal_contacts = [GROUP]
        assert run("--dry-run", exit_code=1)[0]["status"] == "error"
    else:
        folder.mkdir()
        (folder / ".sync.lock").mkdir()
    assert not (folder / ".sync_health.json").exists()
    summary, _ = run(exit_code=1)

    assert summary["status"] == "error" and calls == []
    health = _health(export)
    assert health["status"] == health["last_error_code"] == "config_error"
    assert health["last_attempt_at"] and health["last_connected_at"] == ""
    assert read_wechat_sync_health(cfg)["state"] == "error"
    assert sorted(path.name for path in folder.iterdir()) == (
        [".sync_health.json"] if failure == "preflight" else [".sync.lock", ".sync_health.json"]
    )


def test_newer_launcher_failure_overrides_health_with_fixed_error_code(environment, tmp_path):
    cfg, export, *_ = environment
    from personal_memory.harvest.wechat_sync_status import read_wechat_sync_health

    folder = export / "moect-mcp-sync"
    folder.mkdir()
    status_file = folder / ".sync_health.json"
    status_file.write_text(json.dumps({"status": "ok", "last_attempt_at": LATEST}), encoding="utf-8")
    launch_dir = tmp_path / "PersonalMemory"
    launch_dir.mkdir()
    launch_file = launch_dir / "wechat-sync-launch.json"
    local_attempt = datetime.fromisoformat(LATEST).astimezone().replace(tzinfo=None)
    marker = "fictional-secret-path"

    def write_launch(code, timestamp):
        payload = {"exit_code": code, "last_attempt_at": timestamp.isoformat(), "details": marker}
        launch_file.write_text(json.dumps(payload), encoding="utf-8")

    for time in (local_attempt - timedelta(seconds=1), local_attempt):
        write_launch(4, time)
        assert read_wechat_sync_health(cfg)["state"] == "ok"
    for code, expected in ((2, "launcher_invalid_args"), (3, "launcher_missing_files"), (4, "launcher_start_failed")):
        write_launch(code, local_attempt + timedelta(seconds=1))
        launch_bytes, status_bytes = launch_file.read_bytes(), status_file.read_bytes()
        health = read_wechat_sync_health(cfg)
        assert health["state"] == "error" and health["last_error_code"] == expected
        assert marker not in json.dumps(health)
        assert launch_file.read_bytes() == launch_bytes and status_file.read_bytes() == status_bytes
    status_file.unlink()
    assert read_wechat_sync_health(cfg)["last_error_code"] == "launcher_start_failed"
    write_launch(marker, local_attempt + timedelta(seconds=1))
    assert read_wechat_sync_health(cfg)["state"] == "never_run"


def test_sync_health_missing_unsafe_and_malformed_are_read_only(environment):
    cfg, export, *_ = environment
    from personal_memory.harvest.wechat_sync_status import read_wechat_sync_health

    assert read_wechat_sync_health(cfg)["state"] == "never_run"
    assert not list(export.iterdir())
    folder = export / "moect-mcp-sync"
    folder.mkdir()
    path = folder / ".sync_health.json"
    path.write_text("{", encoding="utf-8")
    assert read_wechat_sync_health(cfg)["state"] == "error" and path.read_bytes() == b"{"
    cfg.harvest.wechat.enabled = False
    assert read_wechat_sync_health(cfg)["state"] == "disabled"
    cfg.harvest.wechat.enabled = True
    path.write_text('{"status":"ok"}', encoding="utf-8")
    (folder / "linked").hardlink_to(path)
    assert read_wechat_sync_health(cfg)["state"] == "error"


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
    from personal_memory.harvest.wechat_sync_status import read_wechat_sync_health

    pending = read_wechat_sync_health(cfg)
    assert pending["state"] == "pending_harvest" and pending["last_new_message_at"]
    assert not pending["last_harvest_at"] and pending["last_error_code"]
    second, _ = run()
    health = _health(export)
    assert health["last_harvest_at"] and not health["pending_harvest"] and not health["last_error_code"]
    assert health["last_new_message_at"] == pending["last_new_message_at"]
    assert [tool for tool, _ in calls] == ["list_conversations", "read_messages"]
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
def test_hidden_wrapper_reports_startup_errors_without_paths(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    wrapper = scripts / "run_wechat_sync_hidden.vbs"
    shutil.copyfile(SCRIPTS / wrapper.name, wrapper)
    for code, args in ((2, []), (3, [str(tmp_path / "fictional.exe")])):
        result = subprocess.run(["cscript.exe", "//B", "//NoLogo", str(wrapper), *args],
                                env=os.environ | {"LOCALAPPDATA": str(tmp_path)}, capture_output=True, timeout=15)
        assert result.returncode == code
        record = json.loads((tmp_path / "PersonalMemory" / "wechat-sync-launch.json").read_text(encoding="utf-8"))
        assert record == {"exit_code": code, "last_attempt_at": record["last_attempt_at"]}
        datetime.fromisoformat(record["last_attempt_at"])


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

    assert subprocess.run(command, env=os.environ | {"LOCALAPPDATA": str(tmp_path)},
                          capture_output=True, timeout=15).returncode == 2
    executable = project / "Mock %FICTITIOUS_VAR% MoectMCP.exe"
    env = os.environ | {"FICTITIOUS_VAR": "expanded"}
    result = subprocess.run([*command, str(executable)], env=env, capture_output=True, timeout=15)

    assert result.returncode == 23
    assert json.loads(received.read_text(encoding="utf-8")) == ["--moect-mcp", str(executable)]
