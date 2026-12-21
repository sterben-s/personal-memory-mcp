"""用隔离数据仓验证 MCP 观测、统计口径和命令行。"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta

import pytest
from mcp import Client

from personal_memory import cli
from personal_memory.config import AppConfig
from personal_memory.index import open_db
from personal_memory.mcp_server.server import create_server
from personal_memory.mcp_server.tools import memory_write
from personal_memory.models import CHINA_TZ
from personal_memory.storage.repo import init_memory_repo


def _recorded_calls(cfg: AppConfig, count: int) -> list[dict]:
    deadline = time.monotonic() + 5
    while True:
        with open_db(cfg) as conn:
            table = conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'mcp_telemetry'").fetchone()
            rows = conn.execute("SELECT * FROM mcp_telemetry ORDER BY id").fetchall() if table else []
        if len(rows) >= count or time.monotonic() >= deadline:
            assert len(rows) == count, "观测数据未按预期写入 SQLite"
            return [dict(row) for row in rows]
        time.sleep(0.025)


def test_mcp_calls_record_modes_hits_and_rejections(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    init_memory_repo(cfg, init_git=True)
    memory_write(cfg, "episodic", "虚构展厅", "虚构展厅用绿色标签。", project="wechat-personal")
    memory_write(cfg, "core", "虚构提案", "虚构展厅用紫色标签。")
    repo = cfg.memory_repo
    markdown_before = {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*.md")}
    git_args = ["git", "--no-optional-locks", "-C", str(repo)]
    git_before = subprocess.check_output([*git_args, "status", "--porcelain", "--untracked-files=all"])
    head_before = subprocess.check_output([*git_args, "rev-parse", "HEAD"])
    key = "sk-" + "fictional" * 4

    async def call_tools() -> list[int]:
        async with Client(create_server(cfg), mode="legacy") as client:
            search = await client.call_tool("memory_search", {
                "query": f"虚构展厅 {key} " + "样例" * 1500, "project": "wechat-work",
            })
            activate = await client.call_tool("memory_search", {
                "query": "虚构展厅", "next_step": "绿色标签", "project": "wechat-personal",
            })
            full = await client.call_tool("memory_bootstrap", {})
            project = await client.call_tool("memory_bootstrap", {"project_only": True, "project": "wechat-work"})
            proposals = await client.call_tool("memory_proposals", {"action": "list"})
            rejected = await client.call_tool("memory_proposals", {"action": "approve", "query": key})
            invalid = await client.call_tool("memory_search", {})
            assert all(not r.is_error for r in (search, activate, full, project, proposals))
            assert rejected.is_error and "本地工作台" in rejected.content[0].text
            assert invalid.is_error
            assert search.structured_content["budget_truncated"]
            assert activate.structured_content["total_returned"] == 1
            return [search.structured_content["total_returned"], activate.structured_content["total_returned"]]

    hits = asyncio.run(call_tools())
    rows = _recorded_calls(cfg, 6)
    assert [row["mode"] for row in rows] == [
        "search", "activate", "bootstrap_full", "bootstrap_project_only", "proposals_list", "search",
    ]
    assert [row["is_error"] for row in rows] == [0, 0, 0, 0, 0, 1]
    assert [row["project"] for row in rows[:4]] == ["wechat-work", "wechat-personal", "", "wechat-work"]
    assert [row["hit_count"] for row in rows[:2]] == hits
    assert rows[0]["budget_truncated"] == 1
    assert rows[2]["hit_count"] >= 1 and rows[4]["hit_count"] == 1
    assert len(rows[0]["query_preview"]) == 60 and "[REDACTED:API_KEY]" in rows[0]["query_preview"]
    assert rows[5]["query_preview"] == ""
    assert key not in str(rows)
    assert all(datetime.fromisoformat(row["called_at"]).utcoffset() == timedelta(hours=8) for row in rows)
    assert all(row["latency_ms"] >= 0 for row in rows)
    with open_db(cfg) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert db.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    assert {p.relative_to(repo): p.read_bytes() for p in repo.rglob("*.md")} == markdown_before
    assert subprocess.check_output([*git_args, "status", "--porcelain", "--untracked-files=all"]) == git_before
    assert subprocess.check_output([*git_args, "rev-parse", "HEAD"]) == head_before


def test_preview_redacts_contact_details_and_absolute_paths(memory_cfg: AppConfig) -> None:
    from personal_memory.mcp_server.telemetry import record_tool_call

    cases = [
        ("memory_search", {"query": "测试 demo@example.invalid 13900000000 " + "长" * 1000},
         "测试 [REDACTED:EMAIL] [REDACTED:PHONE]"),
        ("memory_read", {"id_or_path": r"Q:\fictional folder\private.md"}, "[REDACTED:PATH]"),
        ("memory_read", {"id_or_path": "/fictional folder/private.md"}, "[REDACTED:PATH]"),
        ("memory_read", {"id_or_path": "projects/fictional.md"}, "projects/fictional.md"),
        ("memory_search", {"query": "-----BEGIN PRIVATE KEY-----\n" + "A" * 500 + "\n-----END PRIVATE KEY-----"},
         "[REDACTED:PRIVATE_KEY]"),
    ]
    for tool, arguments, _ in cases:
        record_tool_call(memory_cfg, tool_name=tool, arguments=arguments, result={}, latency_ms=1)
    for row, (_, _, expected) in zip(_recorded_calls(memory_cfg, len(cases)), cases, strict=True):
        assert row["query_preview"].startswith(expected)
        assert len(row["query_preview"]) <= 60


def test_mcp_write_and_correct_omit_bodies(memory_cfg: AppConfig) -> None:
    init_memory_repo(memory_cfg, init_git=False)
    body = "虚构长正文禁止进观测表" * 100

    async def call_tools() -> None:
        async with Client(create_server(memory_cfg), mode="legacy") as client:
            added = await client.call_tool("memory_write", {
                "target": "episodic", "title": "虚构展厅", "content": body,
            })
            assert not added.is_error
            result = await client.call_tool("memory_correct", {
                "id_or_path": added.structured_content["id"], "action": "supersede", "replacement_content": body + "新",
            })
            assert not result.is_error

    asyncio.run(call_tools())
    write, correct = _recorded_calls(memory_cfg, 2)
    assert write["mode"] == "write" and write["query_preview"] == ""
    assert correct["mode"] == "correct" and correct["query_preview"] == ""
    assert "虚构长正文禁止进观测表" not in str((write, correct))


def test_mcp_returns_while_another_process_holds_sqlite_write_lock(memory_cfg: AppConfig) -> None:
    with open_db(memory_cfg):
        pass
    with subprocess.Popen(
        [sys.executable, "-B", "-c", "import sqlite3, sys\n"
         "with sqlite3.connect(sys.argv[1]) as db:\n"
         "    db.execute('BEGIN IMMEDIATE')\n"
         "    print('locked', flush=True)\n"
         "    sys.stdin.read()", str(memory_cfg.db_path)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as locker:
        try:
            assert locker.stdout.readline().strip() == "locked"
            start = time.monotonic()
            result = asyncio.run(create_server(memory_cfg).call_tool("memory_proposals", {"action": "list"}))
            assert not result.is_error and result.structured_content["proposals"] == []
            assert time.monotonic() - start < 2
        finally:
            locker.stdin.close()
        assert locker.wait(timeout=5) == 0
    assert _recorded_calls(memory_cfg, 1)[0]["tool_name"] == "memory_proposals"


def test_mcp_returns_with_corrupt_telemetry_database(memory_cfg: AppConfig, capsys) -> None:
    memory_cfg.db_path.parent.mkdir()
    memory_cfg.db_path.write_bytes(b"invalid sqlite database")
    result = asyncio.run(create_server(memory_cfg).call_tool("memory_proposals", {"action": "list"}))
    assert not result.is_error and result.structured_content["proposals"] == []
    assert memory_cfg.db_path.read_bytes() == b"invalid sqlite database"
    assert capsys.readouterr() == ("", "")


def test_summary_and_cli_show_recent_activity(memory_cfg: AppConfig, capsys) -> None:
    seed = asyncio.run(create_server(memory_cfg).call_tool("memory_proposals", {"action": "list"}))
    assert not seed.is_error
    _recorded_calls(memory_cfg, 1)
    from personal_memory.mcp_server.telemetry import summarize_telemetry

    start = datetime.now(CHINA_TZ) - timedelta(minutes=10)
    with open_db(memory_cfg) as conn:
        conn.execute("DELETE FROM mcp_telemetry")
        conn.executemany(
            "INSERT INTO mcp_telemetry (called_at, tool_name, mode, project, latency_ms, hit_count, "
            "budget_truncated, is_error) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [((start + timedelta(seconds=seconds)).isoformat(), f"memory_{tool}", mode, project, ms, hits, trunc, err)
             for seconds, tool, mode, project, ms, hits, trunc, err in [
                (0, "search", "search", "wechat-work", 10, 0, 0, 0),
                (10, "search", "activate", "wechat-personal", 20, 1, 1, 0),
                (20, "search", "search", "wechat-work", 30, 0, 0, 1),
                (30, "bootstrap", "bootstrap_full", "", 40, 0, 0, 0),
                (60, "deep_recall", "deep_recall", "", 50, 0, 0, 0),
                (61, "read", "read", "", 60, 0, 0, 0),
                (200, "read", "read", "", 70, 0, 0, 0),
                (201, "read", "read", "", 80, 0, 0, 0),
                (202, "read", "read", "", 90, 0, 0, 0),
                (203, "read", "read", "", 100, 0, 0, 0),
                (204, "read", "read", "", 110, 0, 0, 0),
                (-8 * 86400, "search", "search", "expired", 1000, 0, 0, 0),
             ]],
        )
    report = summarize_telemetry(memory_cfg, days=2, recent=2)
    assert report["days"] == 2 and report["total_calls"] == 11 and report["error_calls"] == 1
    assert report["by_tool"]["memory_search"] == {"count": 3, "avg_latency_ms": 20.0}
    assert report["by_mode"]["activate"] == 1
    assert report["by_project"] == {"": 8, "wechat-work": 2, "wechat-personal": 1}
    assert report["search_zero_hit_count"] == 2 and report["search_zero_hit_rate"] == pytest.approx(2 / 3)
    assert report["budget_truncated_count"] == 1
    assert report["latency_ms"] == {"p50": 60.0, "p95": 105.0, "max": 110.0, "avg": 60.0}
    assert report["burst_windows"] == {"count": 2, "max_calls": 5}
    assert [row["latency_ms"] for row in report["recent_calls"]] == [110.0, 100.0]

    args = ["--repo", str(memory_cfg.memory_repo), "telemetry"]
    assert cli.main([*args, "--days", "2", "--recent", "2", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == report
    assert cli.main(args) == 0
    output = capsys.readouterr().out
    for text in ("MCP 调用体检", "最近 7 天", "wechat-work", "突刺", "P95", "66.7%"):
        assert text in output


def test_empty_cli_leaves_memory_repo_and_index_untouched(tmp_path, capsys) -> None:
    repo = tmp_path / "absent"
    assert cli.main(["--repo", str(repo), "telemetry", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["total_calls"] == 0 and report["recent_calls"] == []
    assert report["latency_ms"] == {"p50": 0.0, "p95": 0.0, "max": 0.0, "avg": 0.0}
    assert not repo.exists()
