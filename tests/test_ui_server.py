"""本机 Web 控制台测试：隔离临时仓 + 真实 ThreadingHTTPServer(port=0)。"""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
import sqlite3
import threading
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import CalledProcessError
from unittest.mock import ANY

import pytest

from personal_memory.config import AppConfig, PublishConfig
from personal_memory.dream import MockLLMClient, run_dream
from personal_memory.index import open_db, record_access, sync_index
from personal_memory.models import MemoryDocument
from personal_memory.storage.git_ops import GitSnapshotConflictError, ensure_git_repo, git_worktree_status, run_git
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file, serialize_document, sha256_text
from personal_memory.storage.repo import (
    append_core_proposal,
    append_core_proposal_with_bytes,
    init_memory_repo,
    upsert_daily_digest_with_bytes,
    upsert_project_note,
    write_episodic_note,
    write_inbox_note,
)
from personal_memory.ui.server import (
    CSP,
    CORE_FILES,
    STATIC_DIR,
    RequestError,
    UiServer,
    create_ui_server,
    load_proposals,
    probe_gateway_health,
    safe_repo_path,
    validate_bind_host,
)

UI_HEADER = {"X-Personal-Memory-UI": "1"}
JSON_HEADERS = {"Content-Type": "application/json", **UI_HEADER}
GATEWAY_DOWN = {"state": "unreachable", "message": "网关没有响应，可能尚未启动。"}


class LiveServer:
    """在随机端口上运行真实服务，并提供带显式请求头的原始 HTTP 客户端。"""

    def __init__(self, cfg: AppConfig, **server_kwargs) -> None:
        self.server: UiServer = create_ui_server(cfg, "127.0.0.1", 0, **server_kwargs)
        self.port: int = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    def __enter__(self) -> LiveServer:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def flush_snapshots(self) -> bool:
        # 这些用例断言最终的 Git 提交，不把多个真实 Git 子进程的耗时作为通过条件。
        return self.server.flush_background(timeout=45)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def request(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        headers: dict | None = None,
        host: str | None = None,
    ) -> tuple[int, dict[str, str], object]:
        """发送请求并返回 (状态码, 响应头, JSON 或文本)。host 可覆盖以测试 Host 校验。"""
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            merged: dict[str, str] = dict(headers or {})
            if method in ("POST", "PUT", "DELETE", "PATCH"):
                # 模拟浏览器。负面测试可显式请求不发送 Origin。
                if merged.setdefault("Origin", self.base) is None:
                    del merged["Origin"]
            if payload is not None:
                merged.setdefault("Content-Type", "application/json")
            if host is not None:
                conn.putrequest(method, path, skip_host=True)
                conn.putheader("Host", host)
                for name, value in merged.items():
                    conn.putheader(name, value)
                conn.putheader("Content-Length", str(len(payload or b"")))
                conn.endheaders(payload or b"")
            else:
                conn.request(method, path, body=payload, headers=merged)
            response = conn.getresponse()
            raw = response.read()
            response_headers = {k.lower(): v for k, v in response.getheaders()}
            content_type = response_headers.get("content-type", "")
            if "json" in content_type:
                parsed = json.loads(raw.decode("utf-8"))
            elif content_type.startswith("text/"):
                parsed = raw.decode("utf-8")
            else:
                parsed = raw
            return response.status, response_headers, parsed
        finally:
            _close_quietly(conn)

    def get(self, path: str, **kwargs) -> dict:
        status, _, data = self.request("GET", path, **kwargs)
        assert status == 200, data
        return data

    def post(self, path: str, body: dict, **kwargs) -> dict:
        status, _, data = self.request("POST", path, body=body, headers=UI_HEADER, **kwargs)
        assert status == 200, data
        return data


def _close_quietly(conn: http.client.HTTPConnection) -> None:
    """关闭连接；服务端因请求超限已主动断开时，本地收尾可能报连接中止，不应影响测试结论。"""
    try:
        conn.close()
    except OSError:
        pass


@pytest.fixture
def repo_cfg(tmp_path: Path) -> AppConfig:
    """独立临时数据仓：初始化结构并写入跨区域的演示记忆，不触碰真实数据仓。"""
    cfg = AppConfig(memory_repo=tmp_path / "memory", workspace_root=tmp_path)
    cfg.dream.enabled = True
    init_memory_repo(cfg, init_git=False)
    repo = cfg.memory_repo
    write_episodic_note(repo, "端口排坑", "Windows 端口被占用时，先确认进程归属再停止。", project="demo", tags=["部署"])
    write_episodic_note(repo, "并发写入要点", "Use WAL mode and busy_timeout for sqlite concurrency.", project="demo")
    upsert_project_note(repo, "demo", "演示项目", "这是一个用于测试的演示项目背景卡。")
    write_inbox_note(repo, "待整理的碎片", "讨论了控制台的信息架构。")
    sync_index(cfg)
    return cfg


@pytest.fixture
def git_repo_cfg(repo_cfg: AppConfig) -> AppConfig:
    """为临时数据仓中已有的测试样本建立真实 Git 基线。"""
    repo = repo_cfg.memory_repo
    ensure_git_repo(repo)
    run_git(repo, "add", "--", ".gitattributes", ".gitignore", "config.toml", "protocols", "core",
            "episodic", "projects", "inbox/pending")
    run_git(repo, "commit", "-m", "测试基线")
    assert git_worktree_status(repo) == {}
    return repo_cfg


def _head_paths(repo: Path) -> set[str]:
    paths = run_git(repo, "show", "--format=", "--name-only", "--no-renames", "-z", "HEAD").stdout
    return set(filter(None, paths.split("\0")))


def _first_hit(server: LiveServer, query: str, title: str) -> str:
    items = server.get(f"/api/search?q={query}")["items"]
    return next(item["id"] for item in items if item["title"] == title)


# ============================================================ 1. 静态页面与安全头

@pytest.mark.parametrize(
    ("path", "content_type", "marker"),
    [
        ("/", "text/html", "<!DOCTYPE html>"),
        ("/styles.css", "text/css", "--bg-base"),
        ("/app.js", "text/javascript", "use strict"),
    ],
)
def test_static_assets_return_200_with_security_headers(repo_cfg: AppConfig, path: str, content_type: str, marker: str) -> None:
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        status, headers, body = server.request("GET", path)
    assert status == 200
    assert headers["content-type"].startswith(content_type)
    assert marker in body
    assert headers["content-security-policy"] == CSP
    assert "default-src 'self'" in headers["content-security-policy"]
    assert "unsafe-inline" not in headers["content-security-policy"]
    assert "unsafe-eval" not in headers["content-security-policy"]
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"
    assert headers["referrer-policy"] == "no-referrer"
    assert headers["cache-control"] == "no-store"
    assert headers["connection"] == "close"


def test_unknown_paths_return_404_without_reading_files(repo_cfg: AppConfig) -> None:
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        for path in ("/../pyproject.toml", "/.git/config", "/config.toml", "/nope.js"):
            status, _, data = server.request("GET", path)
            assert status == 404, (path, data)


def test_static_directory_only_contains_known_assets() -> None:
    assert {path.name for path in STATIC_DIR.iterdir()} == {"index.html", "styles.css", "app.js"}


def test_index_html_has_no_inline_script_or_style() -> None:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert "<script src=\"/app.js\"" in html
    assert "<style" not in html
    assert re.findall(r"<script\b[^>]*>(.*?)</script>", html, re.DOTALL) == [""]
    assert not re.search(r"\s(?:style|on\w+)\s*=", html, re.IGNORECASE)
    assert "javascript:" not in html


def test_app_js_never_uses_dangerous_dom_apis() -> None:
    source = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function",
                      ".style.", 'setAttribute("style"', 'setAttribute("onclick"'):
        assert forbidden not in source, forbidden


# ============================================================ 2. Host 白名单与同源校验

@pytest.mark.parametrize("host", ["evil.example.com", "127.0.0.1:1", "localhost", "0.0.0.0", "", "[::1]:1"])
def test_rejects_disallowed_host_header(repo_cfg: AppConfig, host: str) -> None:
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        for method, path in (("GET", "/"), ("GET", "/api/overview"), ("POST", "/api/core/save")):
            status, _, data = server.request(method, path, body={"file": "rules.md", "body": "x"} if method == "POST" else None,
                                             headers=UI_HEADER, host=host)
            assert status == 403, (host, method, path, data)


@pytest.mark.parametrize("host_name", ["127.0.0.1", "localhost"])
def test_allows_loopback_host_header(repo_cfg: AppConfig, host_name: str) -> None:
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        status, _, _ = server.request("GET", "/api/overview", host=f"{host_name}:{server.port}")
    assert status == 200


def test_rejects_forwarded_host_header_pointing_elsewhere(repo_cfg: AppConfig) -> None:
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        status, _, _ = server.request("GET", "/api/overview", headers={"X-Forwarded-Host": "attacker.example"})
    assert status == 403


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"X-Personal-Memory-UI": "0"},
        {"X-Personal-Memory-UI": "1", "Origin": "https://evil.example"},
        {"X-Personal-Memory-UI": "1", "Origin": "null"},
        {"X-Personal-Memory-UI": "1", "Origin": None},
        {"X-Personal-Memory-UI": "1", "Referer": "https://evil.example/page.html"},
    ],
)
def test_rejects_cross_site_write_requests(repo_cfg: AppConfig, headers: dict) -> None:
    """跨站写请求返回 403，且不得改动任何文件。"""
    before = (repo_cfg.memory_repo / "core" / "rules.md").read_bytes()
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        for path, body in (
            ("/api/core/save", {"file": "rules.md", "body": "被篡改"}),
            ("/api/doc/supersede", {"id": "x"}),
            ("/api/proposal/decide", {"proposal_id": "x", "action": "approve"}),
        ):
            status, _, data = server.request("POST", path, body=body, headers=headers)
            assert status == 403, (headers, path, data)
    assert (repo_cfg.memory_repo / "core" / "rules.md").read_bytes() == before


@pytest.mark.parametrize("method", ["PUT", "DELETE", "PATCH"])
def test_rejects_other_write_methods_even_with_same_origin_headers(repo_cfg: AppConfig, method: str) -> None:
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        status, _, _ = server.request(method, "/api/doc/pin", body={"id": "x"}, headers=UI_HEADER)
    assert status == 405


def test_same_origin_write_with_ui_header_succeeds(repo_cfg: AppConfig) -> None:
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        status, _, data = server.request(
            "POST", "/api/core/save", body={"file": "rules.md", "body": "新正文"},
            headers={**UI_HEADER, "Origin": server.base, "Referer": server.base + "/"},
        )
    assert status == 200 and data["ok"] is True


def test_cross_origin_between_loopback_aliases_is_rejected(repo_cfg: AppConfig) -> None:
    with LiveServer(repo_cfg) as server:
        status, _, _ = server.request("POST", "/api/core/save", body={"file": "rules.md", "body": "不允许"},
                                      headers={**UI_HEADER, "Origin": f"http://localhost:{server.port}"})
        assert status == 403
        assert server.request("POST", "/api/core/save", body={"file": "rules.md", "body": "不允许"},
                              headers={**UI_HEADER, "Content-Type": "text/plain"})[0] == 415


def test_validate_bind_host_accepts_only_loopback() -> None:
    assert validate_bind_host("127.0.0.1") == "127.0.0.1"
    assert validate_bind_host("localhost") == "127.0.0.1"
    assert validate_bind_host("::1") == "::1"
    assert validate_bind_host("[::1]") == "::1"
    assert validate_bind_host("LOCALHOST") == "127.0.0.1"


@pytest.mark.parametrize("host", ["0.0.0.0", "192.0.2.10", "", "  ", "example.com", "::", "[::]", "127.0.0.2"])
def test_validate_bind_host_rejects_non_loopback(host: str) -> None:
    with pytest.raises(RequestError) as excinfo:
        validate_bind_host(host)
    assert excinfo.value.status == 403


def test_create_ui_server_refuses_external_bind(repo_cfg: AppConfig) -> None:
    with pytest.raises(RequestError):
        create_ui_server(repo_cfg, "0.0.0.0", 0)


def test_cli_ui_parameters_and_external_host_rejection(
    repo_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from personal_memory import cli, ui

    calls = []

    def runner(cfg, *, host, port, open_browser):
        calls.append((cfg.memory_repo, host, port, open_browser))
        return 0

    monkeypatch.delenv("PERSONAL_MEMORY_CONFIG", raising=False)
    monkeypatch.setattr(ui, "run_ui_server", runner)
    argv = ["--repo", str(repo_cfg.memory_repo), "ui"]
    assert cli.main(argv) == 0
    assert cli.main([*argv, "--host", "::1", "--port", "4123", "--no-open"]) == 0
    assert cli.main([*argv, "--host", "0.0.0.0"]) == 2
    assert calls == [(repo_cfg.memory_repo, "127.0.0.1", 3789, True), (repo_cfg.memory_repo, "::1", 4123, False)]
    assert "只允许监听本机回环地址" in capsys.readouterr().err


def test_ipv6_server_binds_only_ipv6_loopback(repo_cfg: AppConfig) -> None:
    if not socket.has_ipv6:
        pytest.skip("系统不支持 IPv6")
    with create_ui_server(repo_cfg, "::1", 0) as server:
        assert server.socket.family == socket.AF_INET6
        assert server.server_address[0] == "::1"


# ============================================================ 3. 总览与体检

def _seed_health(repo_cfg: AppConfig) -> None:
    """写入做梦历史、收割游标、历史回溯碎片与晨报，供体检面板读取。"""
    repo = repo_cfg.memory_repo
    with open_db(repo_cfg) as conn:
        conn.execute(
            "INSERT INTO dream_runs (run_id, started_at, finished_at, status, inbox_consumed, docs_created, "
            "docs_updated, docs_archived, proposals_count, tokens_used, error_message) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("run_ok", "2026-11-30T02:30:00+08:00", "2026-11-30T02:34:12+08:00", "success", 4, 3, 2, 1, 2, 18420, None),
        )
        conn.execute(
            "INSERT INTO dream_runs (run_id, started_at, finished_at, status, error_message) VALUES (?, ?, ?, ?, ?)",
            ("run_fail", "2026-11-29T02:30:00+08:00", "2026-11-29T02:31:00+08:00", "failed", "模型调用失败。"),
        )
        for agent, when in (("antigravity", "2026-11-28T09:00:00+08:00"), ("codex", "2026-11-30T21:00:00+08:00")):
            conn.execute(
                "INSERT INTO harvest_cursors (source_agent, source_file, updated_at) VALUES (?, ?, ?)",
                (agent, f"c:/logs/{agent}.jsonl", when),
            )
    for index in range(2):
        atomic_write_text(
            repo / "inbox" / "backfill" / f"20261120-harvest-codex-b{index}.md",
            f"---\nid: inb_backfill_{index}\nkind: backfill_chunk\n---\n\n历史内容\n",
        )
    (repo / "inbox" / "processed" / "2026-11").mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        repo / "inbox" / "processed" / "2026-11" / "done.md",
        "---\nid: inb_processed_one\nkind: backfill_chunk\n---\n\n已消化的历史碎片\n",
    )
    atomic_write_text(
        repo / "inbox" / "processed" / "2026-11" / "normal.md",
        "---\nid: inb_processed_two\nkind: harvest_chunk\n---\n\n普通碎片，不计入回溯进度\n",
    )
    atomic_write_text(repo / "logs" / "2026-11-30-dream-report.md", "# 2026-11-30 做梦晨报\n\n- 状态：success\n")


def test_overview_counts_harvest_dream_and_backfill_progress(repo_cfg: AppConfig) -> None:
    _seed_health(repo_cfg)
    append_core_proposal(repo_cfg.memory_repo, "提案甲", "内容甲", target_file="preferences.md")
    append_core_proposal(repo_cfg.memory_repo, "提案乙", "内容乙", target_file="rules.md")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        overview = server.get("/api/overview")["overview"]
    counts = overview["counts"]
    assert counts["active"] == 3  # 2 条经验与决策 + 1 张项目卡
    assert counts["archive"] == 0
    assert counts["inbox_pending"] == 1
    assert counts["backfill"] == 2
    assert counts["pending_proposals"] == 2
    # 历史回溯：2 份待回溯、1 份已消化，普通碎片不计入。
    assert overview["backfill"] == {"remaining": 2, "processed": 1, "done_ratio": 0.333}
    harvest = {row["source_agent"]: row for row in overview["harvest"]}
    assert set(harvest) == {"antigravity", "codex"}
    assert harvest["codex"]["last_time"] == "2026-11-30T21:00:00+08:00"
    assert harvest["codex"]["files"] == 1
    runs = overview["dream_runs"]
    assert [run["status"] for run in runs] == ["success", "failed"]
    assert runs[0]["duration_seconds"] == 252
    assert runs[0]["tokens_used"] == 18420
    assert runs[0]["docs_created"] == 3 and runs[0]["proposals_count"] == 2
    assert runs[1]["error_message"] == "模型调用失败。"
    assert {key: runs[0][key] for key in ('task_type', 'stage', 'status_code', 'window_start', 'window_end')} == {
        'task_type': 'dream', 'stage': '', 'status_code': '', 'window_start': '', 'window_end': '',
    }
    assert {item["file"] for item in overview["core"]} == set(CORE_FILES)
    assert [item["title"] for item in overview["projects"]] == ["演示项目"]


def test_overview_exposes_only_sanitized_health_without_updating_index(repo_cfg, tmp_path, monkeypatch):
    from personal_memory.mcp_server import telemetry

    export = tmp_path / "fixture-exports"
    repo_cfg.harvest.wechat.enabled = True
    repo_cfg.harvest.wechat.export_dir = export
    file = export / "moect-mcp-sync" / ".sync_health.json"
    atomic_write_text(file, json.dumps({
        "status": "no_new", "pending_harvest": True, "path": str(tmp_path), "last_error_code": str(tmp_path),
        "source_latest_message_at": "2026-01-02T04:05:06+00:00", "contact": "虚构私密标记",
    }))
    upsert_project_note(repo_cfg.memory_repo, "fixture", "新增演示卡", "仅在内存中更新概览")
    monkeypatch.setattr(telemetry, "read_telemetry_health", lambda cfg: {
        "state": "active", "loaded_version": "1.2.3", "call_count": 4, "path": str(tmp_path),
        "repo_fingerprint": "0123456789ab", "query": "虚构私密标记",
    }, raising=False)

    def files():
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.rglob("*") if p.is_file()}

    before = files()
    with LiveServer(repo_cfg) as server:
        overview = server.get("/api/overview")["overview"]
        assert overview["project_total"] == 2
        box = overview["telemetry_health"]
        assert box["state"] == "active" and box["call_count"] == 4 and box["loaded_version"] == "1.2.3"
        wechat = overview["wechat_sync_health"]
        assert wechat["state"] == "pending_harvest" and wechat["source_snapshot_refreshed_at"] == ""
        assert wechat["source_latest_message_at"] == "2026-01-02T04:05:06+00:00"
        for marker in (tmp_path.name, "虚构私密标记"):
            assert marker not in str((box, wechat))
        monkeypatch.delattr(telemetry, "read_telemetry_health")
        fallback = server.get("/api/overview")["overview"]["telemetry_health"]
        assert fallback == dict(state="unknown", loaded_version="", last_seen_at="", started_at="",
                                repo_fingerprint="", last_flush_at="", call_count=0, queued_count=0,
                                dropped_count=0, error_count=0, last_error_code="")
    assert files() == before


def test_cli_health_reports_missing_telemetry_and_quiet_wechat(repo_cfg, monkeypatch, capsys):
    from personal_memory import cli
    from personal_memory.mcp_server import telemetry

    monkeypatch.setattr(cli, "load_config", lambda *args, **kwargs: repo_cfg)
    monkeypatch.delattr(telemetry, "read_telemetry_health", raising=False)
    args = ["--repo", str(repo_cfg.memory_repo)]
    assert cli.main([*args, "doctor"]) == 0
    text = capsys.readouterr().out
    assert "黑匣子" in text and "未知" in text and "微信同步" in text
    monkeypatch.setattr(telemetry, "read_telemetry_health", lambda cfg: {
        "state": "started_no_calls", "loaded_version": "1.2.3", "repo_fingerprint": "0123456789ab",
    }, raising=False)
    assert cli.main([*args, "telemetry"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("黑匣子") and "已启动无调用" in text and "1.2.3" in text and "0123456789ab" in text
    assert str(repo_cfg.memory_repo) not in text


def test_overview_project_total_and_unavailable_proposals(repo_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    for i in range(13):
        upsert_project_note(repo_cfg.memory_repo, f"demo-{i}", f"项目{i}", "近期进展")

    def unavailable(repo):
        raise OSError("private-details")

    with LiveServer(repo_cfg) as server:
        overview = server.get("/api/overview")["overview"]
        assert overview["project_total"] == 14 and len(overview["projects"]) == 12
        assert overview["proposals_error"] is None
        monkeypatch.setattr("personal_memory.ui.server.list_pending_proposals", unavailable)
        overview = server.get("/api/overview")["overview"]
        assert "提案" in overview["proposals_error"] and "private-details" not in str(overview)
        assert overview["counts"]["pending_proposals"] is None


def test_overview_reuses_backfill_classification_and_tracks_file_changes(
    repo_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_health(repo_cfg)
    directory = repo_cfg.memory_repo / "inbox/processed/2026-11"
    done, normal, added = (directory / filename for filename in ("done.md", "normal.md", "added.md"))
    opened: list[Path] = []
    real_open = Path.open

    def track_open(path: Path, mode: str = "r", *args, **kwargs):
        if path.parent == directory and mode == "rb":
            opened.append(path)
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track_open)
    with LiveServer(repo_cfg) as server:
        assert server.get("/api/overview")["overview"]["backfill"]["processed"] == 1
        assert sorted(opened) == [done, normal]
        opened.clear()
        assert server.get("/api/overview")["overview"]["backfill"]["processed"] == 1
        assert opened == []

        atomic_write_text(added, "---\nkind: backfill_chunk\n---\n")
        assert server.get("/api/overview")["overview"]["backfill"]["processed"] == 2
        assert opened == [added]
        atomic_write_text(normal, "---\nkind: backfill_chunk\n---\n新分类\n")
        assert server.get("/api/overview")["overview"]["backfill"]["processed"] == 3
        assert opened == [added, normal]
        done.unlink()
        assert server.get("/api/overview")["overview"]["backfill"]["processed"] == 2
        assert opened == [added, normal]


def test_overview_on_empty_repo_reports_zeros_without_error(tmp_path: Path) -> None:
    cfg = AppConfig(memory_repo=tmp_path / "empty", workspace_root=tmp_path)
    with LiveServer(cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        overview = server.get("/api/overview")["overview"]
    assert overview["counts"] == {
        "active": 0, "archive": 0, "inbox_pending": 0, "backfill": 0, "pending_proposals": 0,
    }
    assert overview["backfill"]["done_ratio"] is None
    assert overview["dream_runs"] == [] and overview["harvest"] == [] and overview["core"] == []
    assert overview["wechat_sync_health"]["state"] == "disabled"
    assert overview["telemetry_health"]["state"] in ("uninitialized", "unknown")
    assert not cfg.memory_repo.exists()


def test_overview_survives_unreadable_proposal_directory(tmp_path: Path) -> None:
    """提案目录变成普通文件时，glob 会静默返回空列表，概览仍须提示读取失败。"""
    cfg = AppConfig(memory_repo=tmp_path / "memory", workspace_root=tmp_path)
    init_memory_repo(cfg, init_git=False)
    (cfg.memory_repo / "proposals").rmdir()
    (cfg.memory_repo / "proposals").write_text("not a directory", encoding="utf-8")
    with LiveServer(cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        status, _, overview = server.request("GET", "/api/overview")
    assert status == 200
    assert overview["overview"]["counts"]["pending_proposals"] is None
    assert "提案" in overview["overview"]["proposals_error"]
    assert overview["overview"]["core"]


def test_overview_never_leaks_dream_api_key(repo_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """做梦密钥（环境变量与外置密钥文件）不得出现在任何响应里。"""
    _seed_health(repo_cfg)
    key_secret = "sk-" + "k" * 36
    env_secret = "sk-" + "e" * 36
    key_file = repo_cfg.workspace_root / "secrets" / ".deepseek-key.txt"
    key_file.parent.mkdir(parents=True, exist_ok=True)
    key_file.write_text(key_secret, encoding="utf-8")
    monkeypatch.setenv("DEEPSEEK_API_KEY", env_secret)
    monkeypatch.setattr(repo_cfg.dream, "api_key_file", key_file, raising=False)
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        blobs = [
            json.dumps(server.get("/api/overview"), ensure_ascii=False),
            json.dumps(server.get("/api/search?q=" + urllib.parse.quote("端口")), ensure_ascii=False),
            json.dumps(server.get("/api/proposals"), ensure_ascii=False),
            json.dumps(server.get("/api/reports"), ensure_ascii=False),
            json.dumps(server.get("/api/report?date=2026-11-30"), ensure_ascii=False),
            json.dumps(server.get("/api/core/profile.md"), ensure_ascii=False),
            server.request("GET", "/")[2],
            server.request("GET", "/app.js")[2],
        ]
    for blob in blobs:
        assert key_secret not in blob
        assert env_secret not in blob
        assert key_file.name not in blob
    overview_text = blobs[0]
    for forbidden in ("api_key", "Authorization", "resolve_dream_api_key", str(key_file)):
        assert forbidden not in overview_text


def test_display_redacts_before_truncation_and_leaves_source_unchanged(repo_cfg: AppConfig) -> None:
    """历史凭据即使跨过摘要截断线，也不得在列表、详情、概览或晨报回显。"""
    raw_key = "sk-" + "UiFixture_" * 32
    body = "配置说明。" + raw_key
    note, path = write_episodic_note(repo_cfg.memory_repo, "配置说明", body, project="demo")
    upsert_project_note(repo_cfg.memory_repo, "display", "测试摘要", "项目正文。" + raw_key)
    atomic_write_text(repo_cfg.memory_repo / "logs/2026-11-30-dream-report.md", "# 晨报 " + raw_key)
    original = path.read_bytes()
    with LiveServer(repo_cfg) as server:
        responses = [server.get(f"/api/doc?id={note.id}"), server.get("/api/search?category=episodic"),
                     server.get("/api/search?q=" + urllib.parse.quote("配置说明")), server.get("/api/overview"),
                     server.get("/api/reports"), server.get("/api/report?date=2026-11-30")]
    for data in responses:
        text = json.dumps(data, ensure_ascii=False)
        assert "UiFixture_" not in text and "[REDACTED:API_KEY]" in text
    assert path.read_bytes() == original


def test_overview_does_not_read_key_file_at_all(repo_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """任何接口都不应触发读取做梦密钥：把读取改成会失败的操作，确认不被调用。"""
    from personal_memory.config import AppConfig as _AppConfig

    def fail(self: object) -> None:
        raise AssertionError("控制台不应读取做梦密钥")

    monkeypatch.setattr(_AppConfig, "resolve_dream_api_key", fail)
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        server.get("/api/overview")
        server.get("/api/search?q=" + urllib.parse.quote("端口"))
        server.get("/api/core/profile.md")


def test_overview_with_default_gateway_probe_readiness(tmp_path: Path) -> None:
    """未注入探测时概览应明确报告「已关闭」，而不是悄悄去连网关。"""
    cfg = AppConfig(memory_repo=tmp_path / "memory", workspace_root=tmp_path)
    init_memory_repo(cfg, init_git=False)

    def fail_open(*args: object, **kwargs: object) -> None:
        raise AssertionError("未注入探测时不应发起网络请求")

    original = urllib.request.build_opener
    urllib.request.build_opener = fail_open  # type: ignore[assignment]
    try:
        with LiveServer(cfg) as server:
            gateway = server.get("/api/overview")["overview"]["gateway"]
    finally:
        urllib.request.build_opener = original  # type: ignore[assignment]
    assert gateway == {"state": "disabled", "message": "已关闭网关探测。"}


def test_gateway_probe_is_injectable_and_default_is_disabled(repo_cfg: AppConfig) -> None:
    injected = {"state": "ok", "message": "网关有响应。", "latency_ms": 3, "model_count": 5}
    with LiveServer(repo_cfg, gateway_probe=lambda: injected) as server:
        assert server.get("/api/overview")["overview"]["gateway"] == injected
    with LiveServer(repo_cfg) as server:
        gateway = server.get("/api/overview")["overview"]["gateway"]
    assert gateway["state"] == "disabled"


def test_gateway_probe_sends_only_get_models_and_never_sends_inference() -> None:
    """对真实本地监听端口探测：只发 GET /models，不带密钥，不带请求体。"""
    seen: list[tuple[str, dict[str, str], int]] = []
    import threading as _threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Fake(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}, 0))
            body = b'{"data": [1, 2, 3]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            self.rfile.read(length)
            seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}, length))
            self.send_response(500)
            self.end_headers()

    fake = HTTPServer(("127.0.0.1", 0), Fake)
    thread = _threading.Thread(target=fake.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        result = probe_gateway_health(f"http://127.0.0.1:{fake.server_address[1]}/v1")
    finally:
        fake.shutdown()
        fake.server_close()
        thread.join(timeout=5)
    assert result["state"] == "ok"
    assert result["model_count"] == 3
    assert result["latency_ms"] is not None and result["latency_ms"] >= 0
    # 整个探测过程只有一次 GET /v1/models，没有任何请求体，也没有推理请求。
    assert seen == [("/v1/models", ANY, 0)]
    headers = seen[0][1]
    assert "authorization" not in headers
    assert "x-api-key" not in headers


@pytest.mark.parametrize(
    "base_url, expected_state",
    [
        ("", "invalid"),
        ("not a url", "invalid"),
        ("ftp://127.0.0.1:1/v1", "invalid"),
        ("http://api.example.com/v1", "skipped"),
        ("https://8.8.8.8/v1", "skipped"),
    ],
)
def test_gateway_probe_never_contacts_non_loopback_hosts(base_url: str, expected_state: str) -> None:
    """非回环地址一律跳过，绝不对外发包。"""
    import urllib.request

    def fail_open(*args: object, **kwargs: object) -> None:
        raise AssertionError("不应发起任何网络请求")

    original = urllib.request.build_opener
    urllib.request.build_opener = fail_open  # type: ignore[assignment]
    try:
        result = probe_gateway_health(base_url)
    finally:
        urllib.request.build_opener = original  # type: ignore[assignment]
    assert result["state"] == expected_state


def test_gateway_probe_reports_unreachable_and_redacts_userinfo() -> None:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    result = probe_gateway_health(f"http://user:supersecret@127.0.0.1:{port}/v1", timeout=0.5)
    assert result["state"] == "unreachable"
    assert "supersecret" not in json.dumps(result)


# ============================================================ 4. 核心档案读写

def test_read_core_returns_body_and_content_hash(repo_cfg: AppConfig) -> None:
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        data = server.get("/api/core/preferences.md")
    assert data["file"] == "preferences.md"
    assert data["rel_path"] == "core/preferences.md"
    assert data["title"] == "沟通风格与协作偏好"
    assert "回复语言、语气和详略" in data["body"]
    assert len(data["content_hash"]) == 64
    assert data["frontmatter_error"] is False
    assert "tier" not in data and "hit_count" not in data


@pytest.mark.parametrize("filename", ["../config.toml", "profile.md/../rules.md", "evil.md", "rules.md/", "RULES.MD"])
def test_read_core_rejects_files_outside_four_whitelist(repo_cfg: AppConfig, filename: str) -> None:
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        status, _, _ = server.request("GET", "/api/core/" + urllib.parse.quote(filename, safe=""))
    assert status in (400, 404)


def test_save_core_writes_utf8_no_bom_lf_and_keeps_frontmatter(repo_cfg: AppConfig) -> None:
    target = repo_cfg.memory_repo / "core" / "decision_style.md"
    before, _ = parse_markdown_file(target, "core/decision_style.md", "core")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        result = server.post("/api/core/save", {
            "file": "decision_style.md", "body": "先最小验证，再重投入。\r\n保留工具替代方案。\r\n",
        })
        after_view = server.get("/api/core/decision_style.md")
        search = server.get("/api/search?q=" + urllib.parse.quote("最小验证"))
    raw = target.read_bytes()
    assert result["ok"] is True and result["changed"] is True
    assert not raw.startswith(b"\xef\xbb\xbf"), "不得写入 UTF-8 BOM"
    assert b"\r" not in raw, "换行必须是 LF"
    raw.decode("utf-8")
    assert raw.endswith(b"\n")
    text = raw.decode("utf-8")
    assert text.startswith("---\n")
    assert "id: core_decision_style" in text
    after, _ = parse_markdown_file(target, "core/decision_style.md", "core")
    assert after.id == before.id
    assert after.tier == before.tier == "hot"
    assert after.pinned is True and after.status == "active"
    assert after.created_at == before.created_at
    assert after.updated_at >= before.updated_at
    assert after.body == "先最小验证，再重投入。\n保留工具替代方案。"
    # 原子写盘后不残留临时文件。
    assert [p.name for p in target.parent.iterdir() if p.suffix == ".tmp"] == []
    assert after_view["body"] == after.body and after_view["content_hash"] == result["content_hash"]
    # 索引已同步。
    assert any(item["id"] == after.id for item in search["items"])


@pytest.mark.parametrize("unrelated_changes", [False, True])
@pytest.mark.slow
def test_save_core_commits_only_the_edited_file(git_repo_cfg: AppConfig, unrelated_changes: bool) -> None:
    repo = git_repo_cfg.memory_repo
    if unrelated_changes:
        atomic_write_text(repo / "inbox/backfill/pending.md", "仍待回溯\n")
        atomic_write_text(repo / "core/rules.md", "外部未暂存改动\n")
        atomic_write_text(repo / "protocols/AGENT_PROTOCOL.md", "外部已暂存改动\n")
        run_git(repo, "add", "--", "protocols/AGENT_PROTOCOL.md")
    before = git_worktree_status(repo)
    if unrelated_changes:
        assert before == {"inbox/backfill/pending.md": "??", "core/rules.md": " M", "protocols/AGENT_PROTOCOL.md": "M "}

    with LiveServer(git_repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        assert server.post("/api/core/save", {"file": "profile.md", "body": "保存新的个人档案。"})["changed"]
        assert server.flush_snapshots()

    assert _head_paths(repo) == {"core/profile.md"}
    assert run_git(repo, "show", "HEAD:core/profile.md").stdout == (repo / "core/profile.md").read_text(encoding="utf-8")
    assert git_worktree_status(repo) == before


@pytest.mark.parametrize("error", [GitSnapshotConflictError(["core/profile.md"]), CalledProcessError(1, "git")])
def test_save_core_keeps_write_index_and_publish_when_git_fails(
    git_repo_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch, error: Exception,
) -> None:
    import personal_memory.ui.server as ui

    repo = git_repo_cfg.memory_repo
    published = repo.parent / "rules.md"
    git_repo_cfg.publish = PublishConfig(
        enabled=True, antigravity_rule_file=None, claude_rule_file=published, codex_rule_file=None,
    )
    body = "本次保存后应继续发布核心快照。"

    def fail_snapshot(repo_path: Path, paths, message: str, *, expected_blobs) -> None:
        assert set(paths) == {"core/profile.md"}
        assert expected_blobs == {"core/profile.md": (repo / "core/profile.md").read_bytes()}
        raise error

    monkeypatch.setattr(ui, "git_commit_paths", fail_snapshot)
    with LiveServer(git_repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        result = server.post("/api/core/save", {"file": "profile.md", "body": body})
        assert server.flush_snapshots()

    assert result["changed"] and result["message"] == "已保存核心档案。"
    assert body in (repo / "core/profile.md").read_text(encoding="utf-8")
    with open_db(git_repo_cfg) as conn:
        assert conn.execute("SELECT body FROM documents WHERE id = 'core_profile'").fetchone()[0] == body
    assert body in published.read_text(encoding="utf-8")
    assert git_worktree_status(repo) == {"core/profile.md": " M"}


def test_save_core_without_change_does_not_rewrite_file(repo_cfg: AppConfig) -> None:
    target = repo_cfg.memory_repo / "core" / "profile.md"
    before_stat = target.stat().st_mtime_ns
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        current = server.get("/api/core/profile.md")
        result = server.post("/api/core/save", {"file": "profile.md", "body": current["body"]})
    assert result["changed"] is False
    assert target.stat().st_mtime_ns == before_stat


def test_save_core_detects_stale_content_hash(repo_cfg: AppConfig) -> None:
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        stale = server.get("/api/core/rules.md")
        server.post("/api/core/save", {"file": "rules.md", "body": "别处写入的新版本"})
        status, _, data = server.request("POST", "/api/core/save", headers=UI_HEADER,
                                         body={"file": "rules.md", "body": "基于旧版本的覆盖", "content_hash": stale["content_hash"]})
    assert status == 409 and data["ok"] is False
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        assert server.get("/api/core/rules.md")["body"] == "别处写入的新版本"


@pytest.mark.parametrize(
    "body",
    [
        "",
        "   \n  ",
        "我的密钥是 sk-" + "abcdefghijklmnopqrstuvwxyz0123456789",
        "password = 'hunter2hunter2hunter2'",
        "github_token: ghp" + "_abcdefghijklmnopqrstuvwxyz012345",
    ],
)
def test_save_core_rejects_empty_or_secret_bearing_body(repo_cfg: AppConfig, body: str) -> None:
    target = repo_cfg.memory_repo / "core" / "rules.md"
    before = target.read_bytes()
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        status, _, data = server.request("POST", "/api/core/save", headers=UI_HEADER, body={"file": "rules.md", "body": body})
    assert status == 400 and data["ok"] is False
    assert "sk-abcdefghij" not in json.dumps(data, ensure_ascii=False)
    assert "hunter2" not in json.dumps(data, ensure_ascii=False)
    assert target.read_bytes() == before


def test_put_core_requires_same_origin_and_a_fresh_content_hash(repo_cfg: AppConfig) -> None:
    path = "/api/core/rules.md"
    with LiveServer(repo_cfg) as server:
        original = server.get(path)
        body = {"body": "通过新版入口写入。", "content_hash": original["content_hash"]}
        assert server.request("PUT", path, body, headers={})[0] == 403
        assert server.request("PUT", path, body, headers={**UI_HEADER, "Origin": "http://localhost:9999"})[0] == 403
        assert server.request("PUT", path, {"body": body["body"]}, headers=UI_HEADER)[0] == 400
        assert server.request("PUT", path, body, headers=UI_HEADER)[0] == 200
        status, _, conflict = server.request("PUT", path, {**body, "body": "旧草稿"}, headers=UI_HEADER)
        assert status == 409 and "重新载入" in conflict["error"]
        assert server.get(path)["body"] == body["body"]


def test_save_core_rejects_oversized_and_non_text_body(repo_cfg: AppConfig) -> None:
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        status, _, _ = server.request("POST", "/api/core/save", headers=UI_HEADER,
                                      body={"file": "rules.md", "body": "字" * 400_001})
        assert status == 413
        status, _, _ = server.request("POST", "/api/core/save", headers=UI_HEADER,
                                      body={"file": "rules.md", "body": {"not": "text"}})
        assert status == 400


def test_save_core_refuses_when_frontmatter_is_broken(repo_cfg: AppConfig) -> None:
    target = repo_cfg.memory_repo / "core" / "rules.md"
    target.write_text("---\nid: [unterminated\n---\n\n正文\n", encoding="utf-8", newline="\n")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        status, _, data = server.request("POST", "/api/core/save", headers=UI_HEADER, body={"file": "rules.md", "body": "新正文"})
    assert status == 409


def test_save_core_rejects_malformed_json_and_oversized_request(repo_cfg: AppConfig) -> None:
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
        headers = {**JSON_HEADERS, "Origin": server.base}
        conn.request("POST", "/api/core/save", body=b"{not json", headers=headers)
        response = conn.getresponse()
        assert response.status == 400
        response.read()
        _close_quietly(conn)
        # 只发送超限长度头，验证服务端无需等待正文即可返回 413。
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
        try:
            conn.request("POST", "/api/core/save", headers={**headers, "Content-Length": str(3 * 1024 * 1024)})
            response = conn.getresponse()
            assert response.status == 413
            response.read()
        finally:
            _close_quietly(conn)
    assert "xxx" not in (repo_cfg.memory_repo / "core" / "rules.md").read_text(encoding="utf-8")


# ============================================================ 5. 记忆库与冷库

def test_search_matches_chinese_and_english_queries(repo_cfg: AppConfig) -> None:
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        zh = server.get("/api/search?q=" + urllib.parse.quote("端口被占用"))["items"]
        en = server.get("/api/search?q=busy_timeout")["items"]
        phrase = server.get("/api/search?q=" + urllib.parse.quote("如何处理端口占用问题"))["items"]
    assert [item["title"] for item in zh] == ["端口排坑"]
    assert [item["title"] for item in en] == ["并发写入要点"]
    assert [item["title"] for item in phrase] == ["端口排坑"]
    assert zh[0]["snippet"] and len(zh[0]["snippet"]) <= 200


def test_search_without_query_lists_by_category(repo_cfg: AppConfig) -> None:
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        def titles(category: str) -> list[str]:
            return [item["title"] for item in server.get(f"/api/search?category={category}")["items"]]

        result = {
            "all": titles("all"),
            "projects": titles("projects"),
            "episodic": titles("episodic"),
            "inbox": titles("inbox"),
            "archive": titles("archive"),
        }
        buckets = {item["title"]: item["bucket"] for item in server.get("/api/search?category=all")["items"]}
        unknown = server.get("/api/search?category=" + urllib.parse.quote("'); DROP TABLE documents;--"))
    assert set(result["all"]) == {"端口排坑", "并发写入要点", "演示项目", "待整理的碎片", "沟通风格与协作偏好",
                                  "个人画像与工作背景", "个人决策模型与协作期待", "跨端通用红线与安全边界"}
    assert result["projects"] == ["演示项目"] and result["inbox"] == ["待整理的碎片"] and result["archive"] == []
    assert set(result["episodic"]) == {"端口排坑", "并发写入要点"}
    assert buckets["演示项目"] == "projects" and buckets["待整理的碎片"] == "inbox"
    # 非法分类回落到「全部」，不把任意字符串拼进 SQL。
    assert unknown["category"] == "all"


def test_v15_web_browses_searches_and_restores_daily_logs(repo_cfg: AppConfig) -> None:
    day = "2026-11-29"
    daily, _, _ = upsert_daily_digest_with_bytes(repo_cfg.memory_repo, day, "demo", "已确认焊缝抽检安排。")
    query = urllib.parse.urlencode({"category": "daily", "q": "焊缝抽检"})
    with LiveServer(repo_cfg) as server:
        for params in ("category=daily", query):
            result = server.get(f"/api/search?{params}")
            item, = result["items"]
            assert result["category"] == "daily" and item["bucket"] == "daily" and item["id"] == daily.id
        assert daily.id in {item["id"] for item in server.get("/api/search")["items"]}
        assert daily.id not in {item["id"] for item in server.get("/api/search?category=episodic")["items"]}
        detail = server.get(f"/api/doc?id={daily.id}")["doc"]
        assert detail["bucket"] == "daily" and "焊缝抽检安排" in detail["body"]
        assert server.post("/api/doc/archive", {"id": daily.id})["doc"]["bucket"] == "archive"
        assert server.get("/api/search?category=daily")["items"] == []
        revived = server.post("/api/doc/reactivate", {"id": daily.id})["doc"]
        assert (revived["bucket"], revived["rel_path"]) == ("daily", daily.rel_path)
        status, headers, script = server.request("GET", "/app.js")
        assert status == 200 and headers["content-security-policy"] == CSP
        assert 'daily: "每日日志"' in script and 'Vault.cat = b.dataset.cat' in script
        assert 'data-cat="daily">每日日志</button>' in server.request("GET", "/")[2]
        assert server.get("/api/overview")["overview"]["daily_range"] == {"first": day, "last": day}
        assert "BUCKET[item.bucket]" in script and "BUCKET[doc.bucket]" in script


def test_search_filters_by_project_and_respects_limit(repo_cfg: AppConfig) -> None:
    import personal_memory.ui.server as ui

    monkey_limit = 2
    original = ui._MAX_LIST_ITEMS
    ui._MAX_LIST_ITEMS = monkey_limit
    try:
        with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
            data = server.get("/api/search?category=episodic&project=demo")
    finally:
        ui._MAX_LIST_ITEMS = original
    assert {item["project"] for item in data["items"]} == {"demo"}
    assert len(data["items"]) == 2 and data["limit"] == monkey_limit


def test_web_short_project_filter_falls_back_to_legacy_slug(repo_cfg: AppConfig) -> None:
    repo = repo_cfg.memory_repo
    card, _ = upsert_project_note(repo, "alpha-lab", "兼容范围背景", "旧项目卡。")
    decision, _ = write_episodic_note(repo, "兼容范围决策", "旧项目决策。", project="alpha-lab")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        for query in ("", "兼容范围"):
            params = urllib.parse.urlencode({"project": " Alpha Lab ", "q": query})
            assert {row["id"] for row in server.get(f"/api/search?{params}")["items"]} == {card.id, decision.id}
        params = urllib.parse.urlencode({"project": " Alpha Lab "})
        relations = server.get(f"/api/relations?{params}")
        assert {row["id"] for row in relations["nodes"]} == {card.id, decision.id}


def test_web_project_browsing_keeps_legacy_card_with_exact_episodic_note(repo_cfg: AppConfig) -> None:
    repo = repo_cfg.memory_repo
    card, _ = upsert_project_note(repo, "alpha-lab", "兼容范围背景", "旧项目卡。")
    write_episodic_note(repo, "旧项目决策", "旧归属。", project="alpha-lab")
    decision, _ = write_episodic_note(repo, "精确项目决策", "精确归属。", project="Alpha Lab")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        for category, query, expected in (
            ("projects", "", {card.id}), ("projects", "兼容范围", {card.id}),
            ("episodic", "", {decision.id}), ("all", "", {card.id, decision.id}),
        ):
            params = urllib.parse.urlencode({"project": " Alpha Lab ", "category": category, "q": query})
            assert {row["id"] for row in server.get(f"/api/search?{params}")["items"]} == expected
        params = urllib.parse.urlencode({"project": "Alpha" + " " * 50 + "Lab", "category": "projects"})
        assert not server.get(f"/api/search?{params}")["items"]


def test_web_projects_and_decisions_filter_by_full_long_identity_with_or_without_query(repo_cfg: AppConfig) -> None:
    prefix = "common-" + "p" * 93
    repo = repo_cfg.memory_repo
    records = {}
    for name in (prefix, prefix + "-alpha", prefix + "-beta"):
        card, _ = upsert_project_note(repo, name, "范围核验背景", "检查隔离范围。")
        decision, _ = write_episodic_note(repo, "范围核验决策", "检查隔离范围。", project=name)
        records[name] = {card.id, decision.id}
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        for name, expected in records.items():
            for query in ("", "范围核验"):
                params = urllib.parse.urlencode({"project": f" {name} ", "q": query})
                items = server.get(f"/api/search?{params}")["items"]
                assert {item["id"] for item in items} == expected
                assert {item["project"] for item in items} == {name}
        for query in ("", "范围核验"):
            params = urllib.parse.urlencode({"project": prefix + "-unknown", "q": query})
            assert server.get(f"/api/search?{params}")["items"] == []


def test_related_and_bidirectional_supersedes_are_redacted_and_read_only(repo_cfg: AppConfig) -> None:
    repo = repo_cfg.memory_repo
    secret = "sk-" + "R" * 36
    docs = [
        MemoryDocument("old", "archive/old.md", "archive", "旧卡", "归档前的记录。", status="archived"),
        MemoryDocument("middle", "episodic/middle.md", "episodic", "过渡卡", f"password={secret}\n阶段取舍。",
                       status="superseded", project="demo", supersedes=["old"], valid_until="2000-01-01"),
        MemoryDocument("final", "episodic/final.md", "episodic", "最终决定", "目前采用新方案。", project="demo",
                       supersedes=["middle", "middle", "missing", "final"],
                       related_ids=["design", "design", "middle", "final", "../config.toml"], valid_until="2099-01-01"),
        MemoryDocument("design", "episodic/design.md", "episodic", "设计依据", "参考材料。", project="design"),
    ]
    for doc in docs:
        atomic_write_text(repo / doc.rel_path, serialize_document(doc))
    for idx in range(7):
        write_episodic_note(repo, f"项目近况{idx}", "近期事项。", project="demo")
    sync_index(repo_cfg)
    record_access(repo_cfg, "old")
    original = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in repo.rglob("*.md")}
    with open_db(repo_cfg) as conn:
        stats = [tuple(row) for row in conn.execute("SELECT * FROM access_stats")]

    with LiveServer(repo_cfg) as server:
        middle = server.get("/api/doc?id=episodic/middle.md")["doc"]
        assert middle["is_expired"] and middle["valid_until"] == "2000-01-01"
        links = middle["relations"]
        assert [card["id"] for card in links["supersedes"]] == ["old"]
        assert [card["id"] for card in links["superseded_by"]] == ["final"]
        assert links["supersedes"][0]["bucket"] == "archive" and links["supersedes"][0]["date"]
        assert server.get("/api/doc?id=old")["doc"]["hit_count"] == 1
        related = server.get("/api/doc?id=final")["doc"]["relations"]["related"]
        assert related[0]["id"] == "design" and len({card["id"] for card in related}) == len(related) == 6
        assert not {"middle", "final"} & {card["id"] for card in related}
        reverse = server.get("/api/doc?id=design")["doc"]["relations"]["related"]
        assert reverse[0]["id"] == "final"
        status, headers, graph = server.request("GET", "/api/relations")
        assert status == 200 and headers["content-security-policy"] == CSP
        assert set(node["id"] for node in graph["nodes"]) == {doc.id for doc in docs}
        assert {(edge["source"], edge["target"], edge["type"]) for edge in graph["edges"]} == {
            ("final", "middle", "supersedes"), ("middle", "old", "supersedes"),
            ("final", "design", "related"), ("final", "middle", "related"),
        }
        assert secret not in json.dumps(graph) and "[REDACTED:" in json.dumps(graph)
        filtered = server.get("/api/relations?project=demo")
        assert all(row["project"] == "demo" for row in filtered["nodes"])
        assert all(edge["target"] != "old" for edge in filtered["edges"])
        probe = urllib.parse.urlencode({"project": "../config.toml' OR '1'='1"})
        rejected = server.get("/api/relations?" + probe)
        assert rejected["nodes"] == rejected["edges"] == []
        assert server.request("GET", "/api/relations", host="outside.invalid")[0] == 403
        assert server.request("POST", "/api/relations", body={}, headers=UI_HEADER)[0] == 404
        listed = server.get("/api/search?category=episodic")["items"]
        assert next(row for row in listed if row["id"] == "middle")["is_expired"]
        params = urllib.parse.urlencode({"q": "最终决定", "category": "episodic"})
        matches = server.get("/api/search?" + params)["items"]
        active = next(row for row in matches if row["id"] == "final")
        assert active["valid_until"] == "2099-01-01" and not active["is_expired"]
    assert {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in repo.rglob("*.md")} == original
    with open_db(repo_cfg) as conn:
        assert [tuple(row) for row in conn.execute("SELECT * FROM access_stats")] == stats


def test_detail_only_checks_neighbors_and_lineage_filters_before_path_checks(
    repo_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from personal_memory.ui import server as ui

    docs = [
        MemoryDocument("focus", "episodic/focus.md", "episodic", "决定", "[[basis]]", project="north",
                       supersedes=["past"], extra_meta={"superseded_by": "pointer"}),
        MemoryDocument("past", "episodic/past.md", "episodic", "旧版", "旧方案", project="north", status="superseded"),
        MemoryDocument("next", "episodic/next.md", "episodic", "新版", "新方案", project="south", supersedes=["focus"]),
        MemoryDocument("pointer", "archive/pointer.md", "archive", "旧指针", "旧记录", status="archived"),
        MemoryDocument("basis", "episodic/basis.md", "episodic", "依据", "证据", project="south"),
        MemoryDocument("back", "episodic/back.md", "episodic", "引用", "参考", project="south", related_ids=["focus"]),
    ]
    for doc in docs:
        atomic_write_text(repo_cfg.memory_repo / doc.rel_path, serialize_document(doc))
    nearby = {write_episodic_note(repo_cfg.memory_repo, f"近况{i}", "项目近况", project="north")[0].rel_path
              for i in range(20)}
    checked = []
    original = ui._can_display_path

    def track(cfg, rel):
        checked.append(rel)
        return original(cfg, rel)

    monkeypatch.setattr(ui, "_can_display_path", track)
    with LiveServer(repo_cfg) as server:
        focus = server.get("/api/doc?id=focus")["doc"]
        assert {row["id"] for row in focus["relations"]["superseded_by"]} == {"next", "pointer"}
        assert [row["id"] for row in focus["relations"]["supersedes"]] == ["past"]
        assert focus["links"]["outgoing"][0]["id"] == "basis"
        assert focus["links"]["backlinks"][0]["id"] == "back"
        assert len(focus["relations"]["related"]) == 6
        assert set(checked) <= nearby | {doc.rel_path for doc in docs}
        assert sum(path in nearby for path in checked) <= 12
        for route in ("lineage", "relations"):
            checked.clear()
            graph = server.get(f"/api/{route}?project=north")
            assert set(checked) == nearby | {"episodic/focus.md", "episodic/past.md"}
            assert {node["project"] for node in graph["nodes"]} == {"north"}
            assert graph["edges"] == [{"source": "focus", "target": "past", "type": "supersedes"}]
            assert {"north", "south"} <= set(graph["projects"])


def test_detail_hits_never_scan_repo_and_refresh_edited_card(repo_cfg: AppConfig, monkeypatch) -> None:
    repo = repo_cfg.memory_repo
    old = MemoryDocument("past", "archive/past.md", "archive", "旧版", "旧内容", status="archived")
    current = MemoryDocument("today", "episodic/today.md", "episodic", "新版", "原正文")
    for doc in (old, current):
        atomic_write_text(repo / doc.rel_path, serialize_document(doc))
    sync_index(repo_cfg)

    def unexpected_scan(*args, **kwargs):
        raise AssertionError("已索引的单卡不应触发全仓同步或目录枚举")

    monkeypatch.setattr("personal_memory.ui.server.sync_index", unexpected_scan)
    monkeypatch.setattr("personal_memory.index.indexer.iter_indexable_stats", unexpected_scan)
    with LiveServer(repo_cfg) as server:
        for doc in (old, current):
            for ref in (doc.id, doc.rel_path):
                assert server.get(f"/api/doc?id={ref}")["doc"]["body"] == doc.body
        current.body = "新正文 [[proj_demo]]"
        current.supersedes = [old.id]
        atomic_write_text(repo / current.rel_path, serialize_document(current))
        changed = server.get(f"/api/doc?id={current.rel_path}")["doc"]
        assert changed["body"] == current.body
        assert changed["links"]["outgoing"][0]["id"] == "proj_demo"
        assert changed["relations"]["supersedes"][0]["id"] == old.id
        assert server.get("/api/doc?id=past")["doc"]["relations"]["superseded_by"][0]["id"] == current.id
        assert server.get("/api/doc?id=proj_demo")["doc"]["links"]["backlinks"][0]["id"] == current.id
        current.body, current.supersedes = "再次更正", []
        atomic_write_text(repo / current.rel_path, serialize_document(current))
        assert server.get("/api/doc/today")["doc"]["body"] == current.body
        assert not server.get("/api/doc?id=past")["doc"]["links"]["superseded_by"]
        assert not server.get("/api/doc?id=proj_demo")["doc"]["links"]["backlinks"]


def test_read_doc_returns_full_body_and_capability_flags(repo_cfg: AppConfig) -> None:
    note, _ = write_episodic_note(repo_cfg.memory_repo, "一条完整记忆", "第一行\n\n第二行", project="demo")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        doc = server.get(f"/api/doc?id={note.id}")["doc"]
    assert doc["id"] == note.id and doc["bucket"] == "episodic"
    assert doc["body"] == "第一行\n\n第二行"
    assert doc["can_pin"] and doc["can_supersede"] and doc["can_archive"] and not doc["can_reactivate"]
    assert doc["hit_count"] == 0


def test_read_doc_by_rel_path_and_rejects_unknown(repo_cfg: AppConfig) -> None:
    note, path = write_episodic_note(repo_cfg.memory_repo, "按路径读取", "按路径的正文", project="demo")
    rel_path = path.relative_to(repo_cfg.memory_repo.resolve()).as_posix()
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        by_path = server.get(f"/api/doc?id={urllib.parse.quote(rel_path)}")
        assert server.get(f"/api/doc/{note.id}") == by_path
        assert server.request("GET", "/api/doc?id=")[0] == 404
        assert server.request("GET", "/api/doc?id=mem_00000000_nosuch")[0] == 404
    assert by_path["doc"]["id"] == note.id and by_path["doc"]["rel_path"] == rel_path


@pytest.mark.parametrize(
    "ref",
    [
        "../../etc/passwd",
        "core/../core/profile.md",
        ".git/config",
        ".index/memory.db",
        "logs/2026-11-30-dream-report.md",
        "proposals/2026-11-30-core-proposal.md",
        "inbox/processed/x.md",
        "C:/Windows/win.ini",
        "inbox/pending/../../core/profile.md",
        "episodic\\..\\..\\core\\profile.md",
    ],
)
def test_read_doc_rejects_paths_outside_readable_memory_area(repo_cfg: AppConfig, ref: str) -> None:
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        status, _, data = server.request("GET", "/api/doc?id=" + urllib.parse.quote(ref, safe=""))
    assert status in (400, 404), (ref, data)


@pytest.mark.parametrize("ref", ["../core/rules.md", "core/../core/rules.md", ".git/config", "logs/x-dream-report.md"])
def test_write_actions_reject_traversal_ids(repo_cfg: AppConfig, ref: str) -> None:
    before = (repo_cfg.memory_repo / "core" / "rules.md").read_bytes()
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        for path in ("/api/doc/pin", "/api/doc/supersede", "/api/doc/archive", "/api/doc/reactivate"):
            status, _, _ = server.request("POST", path, body={"id": ref}, headers=UI_HEADER)
            assert status in (400, 403, 404), (ref, path)
    assert (repo_cfg.memory_repo / "core" / "rules.md").read_bytes() == before


def test_safe_repo_path_blocks_traversal_and_reserved_areas(repo_cfg: AppConfig) -> None:
    repo = repo_cfg.memory_repo
    assert safe_repo_path(repo, "core/profile.md") == (repo / "core" / "profile.md").resolve()
    for bad in ("../x.md", "core/../../x.md", "/etc/passwd", "C:/x.md", "core\\..\\x.md", "", "core//x.md",
                "core/./x.md", "core/x.md ", "core/x.md.", "con.md", "core/NUL.txt", "core/a:b.md"):
        with pytest.raises(ValueError):
            safe_repo_path(repo, bad)


def _link_directory(link: Path, target: Path) -> bool:
    """创建指向 target 的目录链接：Windows 用无需特权的目录联接，其他平台用符号链接。"""
    import subprocess
    import sys

    try:
        if sys.platform == "win32":
            result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
            return result.returncode == 0
        link.symlink_to(target, target_is_directory=True)
        return True
    except (OSError, NotImplementedError, subprocess.SubprocessError):
        return False


@pytest.fixture
def outside_link(tmp_path: Path):
    """在测试仓的 episodic/ 下创建指向仓外目录的链接，并在结束时只移除链接本身。

    返回工厂函数 make(repo, outside) -> 链接路径或 None；无法创建时调用方跳过测试。
    不把 junction 留给 pytest 的临时目录清理，避免清理逻辑跟随链接进入目标目录。
    """
    created: list[Path] = []

    def make(repo: Path, outside: Path) -> Path | None:
        outside.mkdir(parents=True, exist_ok=True)
        link = repo / "episodic" / "linked"
        if _link_directory(link, outside):
            created.append(link)
            return link
        return None

    yield make
    for link in created:
        # 对 junction / 目录符号链接，os.rmdir 只删除链接条目，不触及目标内容。
        if link.exists() or link.is_symlink():
            os.rmdir(link)


def test_safe_repo_path_rejects_link_escape(repo_cfg: AppConfig, tmp_path: Path, outside_link) -> None:
    """数据仓内的目录若经链接指向仓外：越界读写必须被拒，仓外内容不得回显。"""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("---\nid: outside_secret\n---\n\noutside-secret-content", encoding="utf-8")
    if outside_link(repo_cfg.memory_repo, outside) is None:
        pytest.skip("当前系统无法创建目录链接")
    normal, _ = write_episodic_note(repo_cfg.memory_repo, "链接旁的正常记忆", "正常正文", project="demo")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        status, _, data = server.request("GET", "/api/doc?id=episodic/linked/secret.md")
        by_id = server.request("GET", "/api/doc?id=outside_secret")
        write_status, _, _ = server.request("POST", "/api/doc/pin", body={"id": "episodic/linked/secret.md"}, headers=UI_HEADER)
        supersede_status, _, _ = server.request("POST", "/api/doc/supersede", body={"id": "episodic/linked/secret.md"}, headers=UI_HEADER)
    assert status in (400, 404)
    assert by_id[0] in (400, 404), "仓外文件即使带合法 Frontmatter ID 也不可读取"
    assert write_status in (400, 403, 404) and supersede_status in (400, 403, 404)
    assert "outside-secret-content" not in json.dumps(data, ensure_ascii=False)
    assert (outside / "secret.md").read_text(encoding="utf-8").endswith("outside-secret-content")
    assert "superseded" not in (outside / "secret.md").read_text(encoding="utf-8")


def test_browsing_survives_link_pointing_outside_repo(repo_cfg: AppConfig, tmp_path: Path, outside_link) -> None:
    """回归：仓内有目录经链接指向仓外时，索引扫描会失败，但页面不能因此整体打不开。

    根因在存储层 iter_indexable_files（不在本模块修改范围）；控制台的做法是
    沿用现有索引继续返回，并明确告诉用户内容可能不是最新。
    """
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "stray.md").write_text("---\nid: stray\n---\n\n仓外内容\n", encoding="utf-8")
    sync_index(repo_cfg)  # 先在干净状态下建好索引
    before_titles = [item["title"] for item in _browse(repo_cfg, "all")]
    if outside_link(repo_cfg.memory_repo, outside) is None:
        pytest.skip("当前系统无法创建目录链接")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        overview_status, _, overview = server.request("GET", "/api/overview")
        browse_status, _, browsed = server.request("GET", "/api/search?category=all")
        detail_status, _, detail = server.request("GET", "/api/doc?id=" + next(
            item["id"] for item in browsed["items"] if item["bucket"] == "episodic"))
        empty_status, _, empty = server.request("GET", "/api/search?q=&category=episodic")
    assert browse_status == 200, browsed
    assert [item["title"] for item in browsed["items"]] == before_titles
    assert browsed["index_error"] and "不是最新" in browsed["index_error"]
    assert overview_status == 200 and overview["overview"]["counts"]["pending_proposals"] == 0
    assert overview["overview"]["index_error"]
    assert detail_status == 200
    assert empty_status == 200 and empty["index_error"]
    assert "仓外内容" not in json.dumps(browsed, ensure_ascii=False)


def _browse(cfg: AppConfig, category: str) -> list[dict]:
    import personal_memory.ui.server as ui

    return ui.search_docs(cfg, "", category)["items"]


def test_core_documents_are_read_only_in_detail_api(repo_cfg: AppConfig) -> None:
    target = repo_cfg.memory_repo / "core" / "profile.md"
    before = target.read_bytes()
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        doc = server.get("/api/doc?id=core/profile.md")["doc"]
        results = {
            path: server.request("POST", path, body={"id": doc["id"]}, headers=UI_HEADER)[0]
            for path in ("/api/doc/pin", "/api/doc/supersede", "/api/doc/archive", "/api/doc/reactivate")
        }
    assert doc["bucket"] == "core" and doc["pinned"] is True
    assert not any(doc[key] for key in ("can_pin", "can_supersede", "can_archive", "can_reactivate"))
    assert all(status == 403 for status in results.values()), results
    assert target.read_bytes() == before


def test_pin_toggle_is_atomic_and_keeps_access_stats(repo_cfg: AppConfig) -> None:
    from personal_memory.index import record_access

    note, path = write_episodic_note(repo_cfg.memory_repo, "待置顶记忆", "正文", project="demo")
    sync_index(repo_cfg)  # 访问统计以索引行为外键，先入索引才能记录
    record_access(repo_cfg, note.id)
    before_bytes = path.read_bytes()
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        pinned = server.post("/api/doc/pin", {"id": note.id})
        disk = path.read_bytes()
        indexed_pinned = next(item for item in server.get("/api/search?category=episodic")["items"] if item["id"] == note.id)
        unpinned = server.post("/api/doc/pin", {"id": note.id})
        # 置顶/取消置顶经原位 upsert，访问统计必须保留，且不回写进 .md。
        assert server.get(f"/api/doc?id={note.id}")["doc"]["hit_count"] == 1
    with open_db(repo_cfg) as conn:
        stats = conn.execute("SELECT hit_count FROM access_stats WHERE doc_id = ?", (note.id,)).fetchone()
    assert stats is not None and stats[0] == 1
    assert pinned["doc"]["pinned"] is True and "置顶" in pinned["message"]
    assert not disk.startswith(b"\xef\xbb\xbf") and b"\r" not in disk
    assert b"pinned: true" in disk
    assert indexed_pinned["pinned"] is True
    assert unpinned["doc"]["pinned"] is False
    assert b"pinned: false" in path.read_bytes()
    assert "正文".encode("utf-8") in disk and "正文".encode("utf-8") in path.read_bytes()
    assert [p.name for p in path.parent.iterdir() if p.suffix == ".tmp"] == []
    # 置顶/取消置顶不清空访问统计：统计只存 SQLite，.md 不回写 hit_count。
    assert b"hit_count" not in disk
    assert before_bytes != disk


def test_supersede_keeps_file_in_place_and_marks_status(repo_cfg: AppConfig) -> None:
    note, path = write_episodic_note(repo_cfg.memory_repo, "过时记忆", "旧结论", project="demo")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        result = server.post("/api/doc/supersede", {"id": note.id})
        detail = server.get(f"/api/doc?id={note.id}")["doc"]
        active_search = server.get("/api/search?q=" + urllib.parse.quote("旧结论"))["items"]
    assert path.is_file(), "文件必须留在原位"
    assert result["doc"]["status"] == "superseded" and detail["status"] == "superseded"
    assert b"status: superseded" in path.read_bytes()
    # 过时记忆不再出现在活跃区检索里，但仍可按 ID 直读。
    assert all(item["id"] != note.id for item in active_search)
    assert detail["can_supersede"] is False and detail["can_archive"] is True


def test_archive_moves_to_cold_tier_then_reactivate_restores(repo_cfg: AppConfig) -> None:
    note, source = write_episodic_note(repo_cfg.memory_repo, "要归档的记忆", "归档前的正文", project="demo")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        archived = server.post("/api/doc/archive", {"id": note.id})
        cold_search = server.get("/api/search?q=" + urllib.parse.quote("归档前") + "&category=archive")["items"]
        active_search = server.get("/api/search?q=" + urllib.parse.quote("归档前"))["items"]
        overview = server.get("/api/overview")["overview"]
        cold_detail = server.get(f"/api/doc?id={note.id}")["doc"]
        assert not source.exists(), "归档后原件必须被移走"
        assert cold_detail["body"] == "归档前的正文"
        archived_path = repo_cfg.memory_repo / archived["doc"]["rel_path"]
        archived_bytes = archived_path.read_bytes()
        revived = server.post("/api/doc/reactivate", {"id": note.id})
        back_detail = server.get(f"/api/doc?id={note.id}")["doc"]
        active_again = server.get("/api/search?q=" + urllib.parse.quote("归档前"))["items"]
    doc = archived["doc"]
    assert doc["bucket"] == "archive" and doc["tier"] == "cold" and doc["status"] == "archived"
    assert doc["rel_path"].startswith("archive/20") and "/20" in doc["rel_path"]
    raw = archived_bytes
    assert raw.startswith(b"---\n") and b"tier: cold" in raw and b"status: archived" in raw
    assert b"\r" not in raw and not raw.startswith(b"\xef\xbb\xbf")
    assert [item["id"] for item in cold_search] == [note.id]
    assert all(item["id"] != note.id for item in active_search)
    assert overview["counts"]["archive"] == 1
    assert cold_detail["can_reactivate"] is True and not cold_detail["can_pin"]
    assert revived["doc"]["bucket"] == "episodic" and revived["doc"]["status"] == "active" and revived["doc"]["tier"] == "warm"
    assert revived["doc"]["rel_path"].startswith("episodic/")
    assert not archived_path.exists(), "捞回后归档副本应被移除"
    assert back_detail["rel_path"] == revived["doc"]["rel_path"]
    assert [item["id"] for item in active_again] == [note.id]
    # 捞回是搬回 episodic/ 且沿用原文件名，全程同一 ID 只存在一份文件。
    assert source.is_file() and "归档前的正文" in source.read_text(encoding="utf-8")
    same_id = [p for p in repo_cfg.memory_repo.rglob("*.md") if note.id in p.read_text(encoding="utf-8")]
    assert same_id == [source]


@pytest.mark.slow
def test_correct_episode_updates_index_links_and_only_snapshots_changed_cards(git_repo_cfg: AppConfig) -> None:
    repo = git_repo_cfg.memory_repo
    old, path = write_episodic_note(repo, "旧决定", "旧方案 [[端口排坑]]", project="demo", tags=["试验", "铁路"],
                                    salience=0.83, valid_until="2099-08-01", related_ids=["proj_demo"])
    run_git(repo, "add", "--", old.rel_path)
    run_git(repo, "commit", "-m", "旧决定基线")
    draft = repo / "projects/demo.md"
    atomic_write_text(draft, draft.read_text(encoding="utf-8") + "\n人工暂存\n")
    run_git(repo, "add", "--", "projects/demo.md")
    atomic_write_text(draft, draft.read_text(encoding="utf-8") + "未暂存草稿\n")
    before = git_worktree_status(repo)
    with LiveServer(git_repo_cfg) as server:
        result = server.post(f"/api/doc/{old.id}/correct", {"content": "  改为铁路  ", "reason": "场地变化"})
        new_id, rel = result["doc_id"], result["rel_path"]
        assert new_id != old.id and rel != old.rel_path
        assert result == {"ok": True, "doc_id": new_id, "old_id": old.id, "bucket": "episodic",
                          "rel_path": rel, "message": "已更正并更新索引。"}
        with open_db(git_repo_cfg) as conn:
            assert dict(conn.execute("SELECT id, status FROM documents WHERE id IN (?, ?)", (old.id, new_id))) == {
                old.id: "superseded", new_id: "active",
            }
            assert conn.execute("SELECT body FROM documents WHERE id = ?", (new_id,)).fetchone()[0] == "改为铁路"
        replacement, _ = parse_markdown_file(repo / rel, rel, "episodic")
        assert (replacement.project, replacement.tags, replacement.salience, replacement.valid_until) == (
            "demo", ["铁路"], 0.83, "2099-08-01",
        )
        assert replacement.supersedes == [old.id] and "proj_demo" in replacement.related_ids
        previous, _ = parse_markdown_file(path, old.rel_path, "episodic")
        assert previous.extra_meta["correction_reason"] == "场地变化"
        assert previous.tags == ["试验", "铁路"] and "试验" not in replacement.tags
        assert server.get(f"/api/doc?id={old.id}")["doc"]["links"]["superseded_by"][0]["id"] == new_id
        assert "端口排坑" in {link["title"] for link in server.get(f"/api/doc?id={new_id}")["doc"]["links"]["outgoing"]}
        assert server.flush_snapshots()
    assert _head_paths(repo) == {old.rel_path, rel}
    assert git_worktree_status(repo) == before == {"projects/demo.md": "MM"}
    assert "未暂存草稿" in draft.read_text(encoding="utf-8")
    assert "未暂存草稿" not in run_git(repo, "show", ":projects/demo.md").stdout


@pytest.mark.slow
def test_correct_project_keeps_history_identity_and_snapshot_clean(git_repo_cfg: AppConfig) -> None:
    repo = git_repo_cfg.memory_repo
    with LiveServer(git_repo_cfg) as server:
        card, = server.get("/api/search?category=projects")["items"]
        ref = card["id"]
        result = server.post(f"/api/doc/{ref}/correct", {"content": "改走铁路。", "valid_until": "2099-01-01"})
        assert result == {"ok": True, "doc_id": ref, "old_id": ref, "bucket": "projects",
                          "rel_path": card["rel_path"], "message": "已更正并更新索引。"}
        updated = server.get(f"/api/doc?id={ref}")["doc"]
        assert updated["status"] == "active" and updated["valid_until"] == "2099-01-01"
        assert "改走铁路" in updated["body"] and "演示项目背景卡" in updated["body"]
        assert server.flush_snapshots()
    assert _head_paths(repo) == {card["rel_path"]} and git_worktree_status(repo) == {}


def test_correct_rolls_back_both_cards_on_index_failure(repo_cfg: AppConfig) -> None:
    repo = repo_cfg.memory_repo
    original = {p: p.read_bytes() for p in (repo / "episodic").glob("*.md")}
    with open_db(repo_cfg) as conn:
        ref = conn.execute("SELECT id FROM documents WHERE bucket = 'episodic' LIMIT 1").fetchone()[0]
        conn.execute("""CREATE TRIGGER fail_new_card BEFORE INSERT ON documents
                        WHEN NEW.body = '无法入索引' BEGIN SELECT RAISE(ABORT, 'stop'); END""")
    with LiveServer(repo_cfg) as server:
        status, _, data = server.request("POST", f"/api/doc/{ref}/correct", {"content": "无法入索引"}, UI_HEADER)
        assert status == 503 and data["error"]
    assert {p: p.read_bytes() for p in (repo / "episodic").glob("*.md")} == original
    with open_db(repo_cfg) as conn:
        assert conn.execute("SELECT status FROM documents WHERE id = ?", (ref,)).fetchone()[0] == "active"


def test_correct_rejects_draft_on_target(git_repo_cfg: AppConfig) -> None:
    repo = git_repo_cfg.memory_repo
    with LiveServer(git_repo_cfg) as server:
        card, = server.get("/api/search?category=projects")["items"]
        path = repo / card["rel_path"]
        before = atomic_write_text(path, path.read_text(encoding="utf-8") + "\n手工草稿\n")
        status, _, data = server.request("POST", f"/api/doc/{card['id']}/correct", {"content": "新说法"}, UI_HEADER)
        assert status == 409 and data["error"]
    assert path.read_bytes() == before and git_worktree_status(repo) == {card["rel_path"]: " M"}


def test_correct_rejects_invalid_targets_and_input_without_writes(repo_cfg: AppConfig) -> None:
    repo = repo_cfg.memory_repo
    for ref, bucket, state in (("frozen", "archive", "archived"), ("day", "daily", "active"),
                               ("outdated", "episodic", "superseded"), ("live", "episodic", "active")):
        doc = MemoryDocument(ref, f"{bucket}/{ref}.md", bucket, "原件", "保留", status=state)
        atomic_write_text(repo / doc.rel_path, serialize_document(doc))
    original = {p: p.read_bytes() for p in repo.rglob("*.md")}
    with LiveServer(repo_cfg) as server:
        core = server.get("/api/overview")["overview"]["core"][0]["id"]
        for ref in (core, "frozen", "day", "outdated", "unknown"):
            status, _, data = server.request("POST", f"/api/doc/{ref}/correct", {"content": "更正"}, UI_HEADER)
            assert status in ({404} if ref == "unknown" else {400, 409}) and data["error"]
            if ref == core:
                assert "核心" in data["error"]
        for body in ({}, {"content": " \n "}, {"content": 3}, {"content": "更正", "reason": []},
                     {"content": "更正", "valid_until": "2099-02-30"}, {"content": "更正", "valid_until": 3}):
            status, _, data = server.request("POST", "/api/doc/live/correct", body, UI_HEADER)
            assert status == 400 and data["error"]
    assert {p: p.read_bytes() for p in repo.rglob("*.md")} == original


@pytest.mark.slow
def test_doc_actions_commit_only_edited_or_moved_paths(git_repo_cfg: AppConfig) -> None:
    repo = git_repo_cfg.memory_repo
    with LiveServer(git_repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        ref = _first_hit(server, "Windows", "端口排坑")
        source = server.get(f"/api/doc?id={ref}")["doc"]["rel_path"]
        for action in ("pin", "supersede"):
            server.post(f"/api/doc/{action}", {"id": ref})
            assert server.flush_snapshots()
            assert _head_paths(repo) == {source}
            assert git_worktree_status(repo) == {}
        archived = server.post("/api/doc/archive", {"id": ref})["doc"]["rel_path"]
        assert server.flush_snapshots()
        assert _head_paths(repo) == {source, archived}
        assert git_worktree_status(repo) == {}
        restored = server.post("/api/doc/reactivate", {"id": ref})["doc"]["rel_path"]
        assert server.flush_snapshots()
        assert restored == source
        assert _head_paths(repo) == {archived, restored}
        assert git_worktree_status(repo) == {}


def test_archive_moves_source_out_of_episodic(repo_cfg: AppConfig) -> None:
    """归档后原位置必须被移走，避免同一 ID 在磁盘上出现两份。"""
    note, source = write_episodic_note(repo_cfg.memory_repo, "搬走的记忆", "正文", project="demo")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        archived = server.post("/api/doc/archive", {"id": note.id})["doc"]
        assert not source.exists(), "原件必须被移走"
        assert source.parent.is_dir()
    assert (repo_cfg.memory_repo / archived["rel_path"]).is_file()
    same_id = [p for p in repo_cfg.memory_repo.rglob("*.md") if note.id in p.read_text(encoding="utf-8")]
    assert same_id == [repo_cfg.memory_repo / archived["rel_path"]]


def test_archive_never_overwrites_existing_file_with_same_name(repo_cfg: AppConfig) -> None:
    note, source = write_episodic_note(repo_cfg.memory_repo, "重名记忆", "正文甲", project="demo")
    occupied = repo_cfg.memory_repo / "archive" / _current_month() / source.name
    occupied.parent.mkdir(parents=True, exist_ok=True)
    occupied.write_bytes(b"already here\n")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        archived = server.post("/api/doc/archive", {"id": note.id})
    assert archived["doc"]["rel_path"] != f"archive/{_current_month()}/{source.name}"
    assert occupied.read_bytes() == b"already here\n"
    assert "正文甲" in (repo_cfg.memory_repo / archived["doc"]["rel_path"]).read_text(encoding="utf-8")


def _current_month() -> str:
    from datetime import datetime

    from personal_memory.models import CHINA_TZ

    return datetime.now(CHINA_TZ).strftime("%Y-%m")


def test_reactivate_rejects_active_document(repo_cfg: AppConfig) -> None:
    note, _ = write_episodic_note(repo_cfg.memory_repo, "活跃记忆", "正文", project="demo")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        status, _, data = server.request("POST", "/api/doc/reactivate", body={"id": note.id}, headers=UI_HEADER)
    assert status == 409


def test_archive_rolls_back_when_source_cannot_be_removed(repo_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """删不掉原件时撤回刚建的归档副本，避免同一 ID 两份文件。"""
    import personal_memory.ui.server as ui

    note, source = write_episodic_note(repo_cfg.memory_repo, "不可移动的记忆", "正文", project="demo")
    archive_dir = repo_cfg.memory_repo / "archive"
    if not archive_dir.exists():
        archive_dir.mkdir()

    real_unlink = Path.unlink

    def fail_on_source(self: Path, *args: object, **kwargs: object) -> None:
        if self == source:
            raise OSError("simulated: source is locked")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_on_source)
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        status, _, data = server.request("POST", "/api/doc/archive", body={"id": note.id}, headers=UI_HEADER)
    monkeypatch.undo()
    assert status == 500 and data["ok"] is False
    assert source.is_file() and "正文" in source.read_text(encoding="utf-8")
    assert list(archive_dir.rglob("*.md")) == []


def test_write_actions_return_409_while_dream_lock_is_held(repo_cfg: AppConfig) -> None:
    from personal_memory.dream import DreamLock

    before = (repo_cfg.memory_repo / "core" / "rules.md").read_bytes()
    with DreamLock(repo_cfg.memory_repo, purpose="dream"):
        with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
            for path, body in (
                ("/api/core/save", {"file": "rules.md", "body": "不应写入"}),
                ("/api/doc/pin", {"id": "x"}),
                ("/api/doc/archive", {"id": "x"}),
                ("/api/doc/x/correct", {"content": "新说法"}),
                ("/api/proposal/decide", {"proposal_id": "x", "action": "approve"}),
            ):
                status, _, data = server.request("POST", path, body=body, headers=UI_HEADER)
                assert status == 409, (path, data)
            # 只读接口不受影响。
            assert server.request("GET", "/api/overview")[0] == 200
    assert (repo_cfg.memory_repo / "core" / "rules.md").read_bytes() == before


# ============================================================ 6. 提案审批与晨报

def _list_titles(server: LiveServer) -> list[str]:
    return [item["title"] for item in server.get("/api/proposals")["proposals"]]


def test_proposals_list_pending_only_with_details(repo_cfg: AppConfig) -> None:
    append_core_proposal(repo_cfg.memory_repo, "提案一", "建议一的内容", target_file="preferences.md", reason="偏好稳定")
    append_core_proposal(repo_cfg.memory_repo, "提案二", "建议二的内容", target_file="rules.md", reason="安全需要")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        proposals = server.get("/api/proposals")["proposals"]
        overview = server.get("/api/overview")["overview"]
    assert len(proposals) == 2
    first = proposals[0]
    assert set(first) >= {"proposal_id", "rel_path", "target_file", "title", "reason", "suggested_markdown", "created_at", "status"}
    assert first["status"] == "pending" and first["proposal_id"].startswith("prop_")
    assert first["rel_path"].startswith("proposals/") and first["rel_path"].endswith("-core-proposal.md")
    assert {item["target_file"] for item in proposals} == {"preferences.md", "rules.md"}
    assert {item["suggested_markdown"] for item in proposals} == {"建议一的内容", "建议二的内容"}
    assert {item["reason"] for item in proposals} == {"偏好稳定", "安全需要"}
    assert overview["counts"]["pending_proposals"] == 2


@pytest.mark.parametrize(("mode", "core_state", "reason"), [
    ("rewrite", "unchanged", ""),
    ("rewrite", "changed", "核心档案正文已变化，原精简基准已过期，请暂不采纳并重新生成。"),
    ("rewrite", "missing", "核心档案已不存在，无法整篇替换。"),
    ("rewrite", "directory", "核心档案不是普通文件，无法整篇替换。"),
    ("rewrite", "broken_frontmatter", ""),
    ("rewrite", "unreadable", ""),
    ("rewrite", "no_hash", ""),
    ("append", "missing", ""),
])
def test_proposals_report_stale_status(repo_cfg: AppConfig, mode: str, core_state: str, reason: str) -> None:
    repo = repo_cfg.memory_repo
    rel = "core/preferences.md"
    target = repo / rel
    original, changed = "原始正文。", "加入新内容后的正文。"
    source_hash = sha256_text(original) if mode == "rewrite" and core_state != "no_hash" else ""
    append_core_proposal_with_bytes(repo, "待审提案", "建议正文。", mode=mode, source_body_hash=source_hash)
    if core_state in ("missing", "directory"):
        target.unlink()
        if core_state == "directory":
            target.mkdir()
        current_chars = 0
    elif core_state == "unreadable":
        target.write_bytes(b"\xff")
        current_chars = 0
    elif core_state == "broken_frontmatter":
        atomic_write_text(target, f"---\ntitle: [\n---\n\n{changed}\n")
        current_chars = len(changed)
    else:
        body = original if core_state == "unchanged" else changed
        atomic_write_text(target, f"\n{body}\n\n")
        current_chars = len(body)

    direct, = load_proposals(repo)
    with LiveServer(repo_cfg) as server:
        listed, = server.get("/api/proposals")["proposals"]
    for entry in (direct, listed):
        assert entry["mode"] == mode
        assert entry["stale"] is bool(reason) and entry["stale_reason"] == reason
        assert entry["current_chars"] == current_chars
        assert entry["suggested_chars"] == len("建议正文。")


def test_linked_core_target_makes_rewrite_stale(repo_cfg: AppConfig, tmp_path: Path) -> None:
    repo = repo_cfg.memory_repo
    target = repo / "core/preferences.md"
    outside = tmp_path / "outside-core"
    outside.mkdir()
    append_core_proposal(repo, "待审精简", "保留虚构样本。", mode="rewrite")
    target.unlink()
    if not _link_directory(target, outside):
        pytest.skip("当前系统无法创建目录链接")
    try:
        direct, = load_proposals(repo)
        with LiveServer(repo_cfg) as server:
            listed, = server.get("/api/proposals")["proposals"]
        for entry in (direct, listed):
            assert entry["stale"] is True
            assert entry["stale_reason"] == "核心档案路径无效，无法整篇替换。"
    finally:
        if os.name == "nt":
            target.rmdir()
        else:
            target.unlink()


def test_approving_append_immediately_makes_same_file_rewrite_stale(repo_cfg: AppConfig) -> None:
    repo = repo_cfg.memory_repo
    rel = "core/preferences.md"
    doc, _ = parse_markdown_file(repo / rel, rel, "core")
    append_core_proposal(repo, "补充", "现场测试使用虚构样本。")
    append_core_proposal_with_bytes(
        repo, "精简", "使用虚构样本。", mode="rewrite", source_body_hash=sha256_text(doc.body.strip()),
    )

    with LiveServer(repo_cfg) as server:
        pending = {row["mode"]: row for row in server.get("/api/proposals")["proposals"]}
        assert pending["append"]["stale"] is pending["rewrite"]["stale"] is False
        assert server.post(f"/api/proposals/{pending['append']['proposal_id']}/approve", {})["status"] == "approved"
        rewrite, = server.get("/api/proposals")["proposals"]
        assert rewrite["proposal_id"] == pending["rewrite"]["proposal_id"]
        assert rewrite["stale"] is True
        assert rewrite["stale_reason"] == "核心档案正文已变化，原精简基准已过期，请暂不采纳并重新生成。"
        status, _, _ = server.request("POST", f"/api/proposals/{rewrite['proposal_id']}/approve", {}, headers=UI_HEADER)
        assert status == 409
        assert "现场测试使用虚构样本。" in server.get("/api/core/preferences.md")["body"]


def test_approve_proposal_merges_into_core_and_updates_badge(repo_cfg: AppConfig) -> None:
    append_core_proposal(repo_cfg.memory_repo, "先给结论", "回复先给一句结论，再给依据。", target_file="preferences.md")
    target = repo_cfg.memory_repo / "core" / "preferences.md"
    before, _ = parse_markdown_file(target, "core/preferences.md", "core")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        proposal_id = server.get("/api/proposals")["proposals"][0]["proposal_id"]
        result = server.post("/api/proposal/decide", {"proposal_id": proposal_id, "action": "approve"})
        remaining = server.get("/api/proposals")["proposals"]
        overview = server.get("/api/overview")["overview"]
        indexed = server.get("/api/search?q=" + urllib.parse.quote("再给依据"))["items"]
    raw = target.read_bytes()
    assert result["status"] == "approved" and result["target_path"] == "core/preferences.md"
    assert remaining == [] and overview["counts"]["pending_proposals"] == 0
    assert "- 回复先给一句结论，再给依据。" in raw.decode("utf-8")
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw
    after, _ = parse_markdown_file(target, "core/preferences.md", "core")
    assert after.id == before.id and after.tier == "hot" and after.pinned is True
    assert after.body.startswith(before.body), "原有内容必须保留，新内容为追加"
    assert after.updated_at >= before.updated_at
    assert any(item["id"] == after.id for item in indexed)
    assert "`approved`" in (repo_cfg.memory_repo / "proposals").glob("*.md").__next__().read_text(encoding="utf-8")


def test_approve_with_edited_content_uses_edit_not_suggestion(repo_cfg: AppConfig) -> None:
    append_core_proposal(repo_cfg.memory_repo, "原建议", "原始建议内容", target_file="rules.md")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        proposal_id = server.get("/api/proposals")["proposals"][0]["proposal_id"]
        server.post("/api/proposal/decide", {"proposal_id": proposal_id, "action": "approve", "content": "改过的合入内容"})
        body = server.get("/api/core/rules.md")["body"]
    assert "改过的合入内容" in body and "原始建议内容" not in body


def test_proposal_action_routes_match_existing_approval_and_rejection(repo_cfg: AppConfig) -> None:
    repo = repo_cfg.memory_repo
    append_core_proposal(repo, "通过新版入口审批", "需要编辑的建议。", target_file="rules.md")
    append_core_proposal(repo, "通过新版入口拒绝", "拒绝的建议。", target_file="rules.md")
    with LiveServer(repo_cfg) as server:
        proposals = {item["title"]: item["proposal_id"] for item in server.get("/api/proposals")["proposals"]}
        approve = f"/api/proposals/{proposals['通过新版入口审批']}/approve"
        reject = f"/api/proposals/{proposals['通过新版入口拒绝']}/reject"
        assert server.request("POST", approve, {}, headers={})[0] == 403
        assert server.request("POST", approve, {"content": "  "}, headers=UI_HEADER)[0] == 400
        assert server.post(approve, {"content": "最终批准的文字。"})["status"] == "approved"
        assert server.post(reject, {})["status"] == "rejected"
        assert server.get("/api/proposals")["proposals"] == []
        body = server.get("/api/core/rules.md")["body"]
    assert "最终批准的文字。" in body
    assert "拒绝的建议。" not in body and "需要编辑的建议。" not in body


def test_reject_proposal_leaves_core_untouched(repo_cfg: AppConfig) -> None:
    append_core_proposal(repo_cfg.memory_repo, "不该合入", "被拒绝的内容", target_file="rules.md")
    target = repo_cfg.memory_repo / "core" / "rules.md"
    before_bytes, before_stat = target.read_bytes(), target.stat().st_mtime_ns
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        proposal_id = server.get("/api/proposals")["proposals"][0]["proposal_id"]
        result = server.post("/api/proposal/decide", {"proposal_id": proposal_id, "action": "reject"})
        remaining = server.get("/api/proposals")["proposals"]
    assert result["status"] == "rejected"
    assert remaining == []
    assert target.read_bytes() == before_bytes and target.stat().st_mtime_ns == before_stat
    assert "`rejected`" in next((repo_cfg.memory_repo / "proposals").glob("*.md")).read_text(encoding="utf-8")


@pytest.mark.parametrize(("action", "status"), [("approve", "approved"), ("reject", "rejected")])
@pytest.mark.slow
def test_proposal_decision_commits_and_allows_same_day_dream(git_repo_cfg: AppConfig, action: str, status: str) -> None:
    repo = git_repo_cfg.memory_repo
    # 仅本用例使用两次独立会话的完整表态，连同提案建立干净基线。
    fragment, = (repo / "inbox/pending").glob("*.md")
    source, _ = parse_markdown_file(fragment, fragment.relative_to(repo).as_posix(), "inbox")
    quotes = ["我习惯先核对测试范围。", "我喜欢先核对测试范围。"]
    source.body = "用户：" + quotes[0]
    source.extra_meta.update(kind="harvest_chunk", session_id="fiction-a")
    atomic_write_text(fragment, serialize_document(source))
    other, _ = write_inbox_note(repo, "另一次讨论", "用户：" + quotes[1],
                                kind="harvest_chunk", session_id="fiction-b")
    proposal = append_core_proposal(repo, "待审批建议", "调整本地验证习惯。", target_file="preferences.md")
    proposal_rel = proposal.relative_to(repo).as_posix()
    run_git(repo, "add", "--", proposal_rel, source.rel_path, other.rel_path)
    run_git(repo, "commit", "-m", "待审批提案")

    with LiveServer(git_repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        proposal_id = server.get("/api/proposals")["proposals"][0]["proposal_id"]
        assert server.post("/api/proposal/decide", {"proposal_id": proposal_id, "action": action})["status"] == status
        assert server.flush_snapshots()

    expected_paths = {proposal_rel, "core/preferences.md"} if action == "approve" else {proposal_rel}
    assert _head_paths(repo) == expected_paths
    assert git_worktree_status(repo) == {}
    response = {
        "episodic_items": [], "project_updates": [], "discarded_count": 0,
        "core_proposals": [{"source_ids": [source.id, other.id], "user_quotes": quotes,
                            "target_file": "preferences.md", "title": "做梦生成的新建议",
                            "reason": "碎片中的重复经验。", "suggested_markdown": "先核对测试范围。"}],
    }
    report = run_dream(git_repo_cfg, skip_harvest=True, llm_client=MockLLMClient([(response, 10)]))
    assert report["status"] == "success", report
    assert report["proposals"] == [proposal_rel] and report["inbox_consumed"] == 2
    assert all(quote in proposal.read_text(encoding="utf-8") for quote in quotes)
    assert report["git_commit_sha"] and git_worktree_status(repo) == {}
    assert "做梦生成的新建议" in proposal.read_text(encoding="utf-8")


@pytest.mark.slow
def test_approval_returns_with_markdown_and_index_ready_while_git_is_blocked(
    git_repo_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from personal_memory.ui import server as ui

    repo = git_repo_cfg.memory_repo
    append_core_proposal(repo, "待审批建议", "先确认入口可用。", target_file="preferences.md")
    before = run_git(repo, "rev-parse", "HEAD").stdout
    git_started, release_git = threading.Event(), threading.Event()
    real_commit = ui.git_commit_paths

    def blocked_commit(*args, **kwargs):
        git_started.set()
        assert release_git.wait(5)
        return real_commit(*args, **kwargs)

    monkeypatch.setattr(ui, "git_commit_paths", blocked_commit)
    with LiveServer(git_repo_cfg) as server, ThreadPoolExecutor() as executor:
        proposal_id = server.get("/api/proposals")["proposals"][0]["proposal_id"]
        response = executor.submit(server.post, "/api/proposal/decide", {"proposal_id": proposal_id, "action": "approve"})
        try:
            assert git_started.wait(5)
            assert response.result(timeout=2)["status"] == "approved"
            assert not server.server.flush_background(timeout=0)
            assert "先确认入口可用。" in (repo / "core/preferences.md").read_text(encoding="utf-8")
            with open_db(git_repo_cfg) as conn:
                assert "先确认入口可用。" in conn.execute(
                    "SELECT body FROM documents WHERE id = 'core_preferences'",
                ).fetchone()[0]
            assert run_git(repo, "rev-parse", "HEAD").stdout == before
        finally:
            release_git.set()
        assert server.flush_snapshots()
    assert run_git(repo, "rev-parse", "HEAD").stdout != before
    assert git_worktree_status(repo) == {}


@pytest.mark.slow
def test_two_approvals_merge_into_one_commit_and_one_publish(
    git_repo_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from personal_memory.storage import publish

    repo = git_repo_cfg.memory_repo
    antigravity, claude, codex = (repo.parent / name for name in ("antigravity.md", "claude.md", "codex.md"))
    git_repo_cfg.publish = PublishConfig(
        enabled=True, antigravity_rule_file=antigravity, claude_rule_file=claude, codex_rule_file=codex,
    )
    first = append_core_proposal(repo, "第一条建议", "先核对数据来源。", target_file="preferences.md")
    second = append_core_proposal(repo, "第二条建议", "再检查索引结果。", target_file="preferences.md")
    before = run_git(repo, "rev-parse", "HEAD").stdout.strip()
    publish_calls: list[AppConfig] = []
    real_publish = publish.publish_memory_snapshot

    def track_publish(cfg: AppConfig):
        publish_calls.append(cfg)
        return real_publish(cfg)

    monkeypatch.setattr(publish, "publish_memory_snapshot", track_publish)
    # 给两次真实 HTTP 往返留出调度余量，避免机器负载拆散批次。
    monkeypatch.setattr(UiServer, "_snapshot_delay", 1.0)
    with LiveServer(git_repo_cfg) as server:
        for proposal in server.get("/api/proposals")["proposals"]:
            assert server.post("/api/proposal/decide", {
                "proposal_id": proposal["proposal_id"], "action": "approve",
            })["status"] == "approved"
        assert server.flush_snapshots()

    assert run_git(repo, "rev-list", "--count", f"{before}..HEAD").stdout.strip() == "1"
    assert _head_paths(repo) == {"core/preferences.md", *(path.relative_to(repo).as_posix() for path in (first, second))}
    saved = run_git(repo, "show", "HEAD:core/preferences.md").stdout
    assert "先核对数据来源。" in saved and "再检查索引结果。" in saved
    assert publish_calls == [git_repo_cfg]
    assert all(publish.BEGIN_MARKER in path.read_text(encoding="utf-8") for path in (antigravity, claude, codex))
    assert git_worktree_status(repo) == {}


@pytest.mark.slow
def test_snapshot_worker_retries_when_dream_holds_lock(git_repo_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    from personal_memory.ui import server as ui

    repo = git_repo_cfg.memory_repo
    start_attempt, lock_busy = threading.Event(), threading.Event()
    real_lock = ui.DreamLock

    class ObservedLock(real_lock):
        def __enter__(self):
            if threading.current_thread().name != "memory-snapshots":
                return super().__enter__()
            assert start_attempt.wait(5)
            try:
                return super().__enter__()
            except ui.DreamLockError:
                lock_busy.set()
                raise

    monkeypatch.setattr(ui, "DreamLock", ObservedLock)
    with LiveServer(git_repo_cfg) as server:
        server.post("/api/core/save", {"file": "profile.md", "body": "锁释放后再保存快照。"})
        with real_lock(repo, purpose="dream"):
            start_attempt.set()
            assert lock_busy.wait(5)
            assert not server.server.flush_background(timeout=0)
        assert server.flush_snapshots()
    assert _head_paths(repo) == {"core/profile.md"}
    assert git_worktree_status(repo) == {}


@pytest.mark.slow
def test_server_close_waits_for_inflight_write_to_queue_and_commit(
    git_repo_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from personal_memory.ui import server as ui

    index_started, release_index = threading.Event(), threading.Event()
    commit_started, release_commit = threading.Event(), threading.Event()
    real_commit = ui.git_commit_paths

    def observed_commit(*args, **kwargs):
        commit_started.set()
        assert release_commit.wait(5)
        return real_commit(*args, **kwargs)

    monkeypatch.setattr(ui, "git_commit_paths", observed_commit)

    def blocked_sync(cfg: AppConfig):
        index_started.set()
        assert release_index.wait(5)
        return sync_index(cfg)

    monkeypatch.setattr(ui, "sync_index", blocked_sync)
    with LiveServer(git_repo_cfg) as server, ThreadPoolExecutor() as executor:
        response = executor.submit(server.post, "/api/core/save", {"file": "profile.md", "body": "关闭前仍须提交。"})
        try:
            assert index_started.wait(5)
            server.server.shutdown()
            closing = executor.submit(server.server.server_close)
            with server.server._background:
                assert server.server._background.wait_for(lambda: server.server._closing, timeout=2)
            assert not closing.done()
        finally:
            release_index.set()
        try:
            assert response.result(timeout=5)["changed"]
            assert commit_started.wait(5), "在途写入未交给快照线程"
            assert not closing.done(), "Git 快照尚未完成就已关闭"
        finally:
            release_commit.set()
        # Git 子进程与索引刷新走现有后台排空预算，另行检查线程退出。
        assert server.flush_snapshots(), "Git 快照未在后台排空期限内完成"
        closing.result(timeout=5)
    assert _head_paths(git_repo_cfg.memory_repo) == {"core/profile.md"}
    assert git_worktree_status(git_repo_cfg.memory_repo) == {}


@pytest.mark.slow
def test_approve_duplicate_content_leaves_unrelated_core_edit_uncommitted(git_repo_cfg: AppConfig) -> None:
    repo = git_repo_cfg.memory_repo
    proposal = append_core_proposal(repo, "重复建议", "已经存在的核心条目。", target_file="preferences.md")
    proposal_rel = proposal.relative_to(repo).as_posix()
    target = repo / "core/preferences.md"
    body = target.read_text(encoding="utf-8").rstrip() + "\n\n- 已经存在的核心条目。\n"
    atomic_write_text(target, body)
    with LiveServer(git_repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        proposal_id = server.get("/api/proposals")["proposals"][0]["proposal_id"]
        assert server.post("/api/proposal/decide", {"proposal_id": proposal_id, "action": "approve"})["status"] == "approved"
        assert server.flush_snapshots()

    assert _head_paths(repo) == {proposal_rel}
    assert target.read_text(encoding="utf-8") == body
    assert git_worktree_status(repo) == {"core/preferences.md": " M"}


def test_decide_rejects_unknown_duplicate_or_already_handled_proposals(repo_cfg: AppConfig) -> None:
    append_core_proposal(repo_cfg.memory_repo, "唯一提案", "内容", target_file="rules.md")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        proposal_id = server.get("/api/proposals")["proposals"][0]["proposal_id"]
        assert server.request("POST", "/api/proposal/decide", body={"proposal_id": "prop_nope", "action": "approve"}, headers=UI_HEADER)[0] == 404
        assert server.request("POST", "/api/proposal/decide", body={"proposal_id": proposal_id, "action": "delete"}, headers=UI_HEADER)[0] == 400
        # 空白编辑内容按「已处理/无法审批」处理，不会合入空条目。
        assert server.request("POST", "/api/proposal/decide", body={"proposal_id": proposal_id, "action": "approve", "content": "   "}, headers=UI_HEADER)[0] == 409
        # 空白内容被拒后提案仍是待审状态。
        assert server.get("/api/proposals")["proposals"][0]["proposal_id"] == proposal_id
        server.post("/api/proposal/decide", {"proposal_id": proposal_id, "action": "reject"})
        assert server.request("POST", "/api/proposal/decide", body={"proposal_id": proposal_id, "action": "approve"}, headers=UI_HEADER)[0] == 409
        assert server.request("POST", "/api/proposal/decide", body={"proposal_id": proposal_id, "action": "reject"}, headers=UI_HEADER)[0] == 409


def test_approve_refuses_edited_content_containing_secret(repo_cfg: AppConfig) -> None:
    append_core_proposal(repo_cfg.memory_repo, "含密钥的编辑", "正常内容", target_file="rules.md")
    before = (repo_cfg.memory_repo / "core" / "rules.md").read_bytes()
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        proposal_id = server.get("/api/proposals")["proposals"][0]["proposal_id"]
        status, _, data = server.request("POST", "/api/proposal/decide", headers=UI_HEADER, body={
            "proposal_id": proposal_id, "action": "approve",
            "content": "token 是 ghp" + "_abcdefghijklmnopqrstuvwxyz012345",
        })
    assert status == 400 and "ghp" + "_abcdefghij" not in json.dumps(data, ensure_ascii=False)
    assert (repo_cfg.memory_repo / "core" / "rules.md").read_bytes() == before


def test_legacy_proposal_is_redacted_by_storage_on_list_and_approve(repo_cfg: AppConfig) -> None:
    """旧提案走统一存储接口，无编辑批准也不会把凭据合入核心。"""
    path = append_core_proposal(repo_cfg.memory_repo, "旧提案", "替换样本", target_file="decision_style.md")
    secret = "sk-" + "UiProposalFixture_" * 3
    atomic_write_text(path, path.read_text(encoding="utf-8").replace("替换样本", secret))
    with LiveServer(repo_cfg) as server:
        proposal, = server.get("/api/proposals")["proposals"]
        assert proposal["suggested_markdown"] == "[REDACTED:API_KEY]"
        result = server.post("/api/proposal/decide", {"proposal_id": proposal["proposal_id"], "action": "approve"})
        assert not server.get("/api/proposals")["proposals"]
    assert result["status"] == "approved"
    body = (repo_cfg.memory_repo / "core/decision_style.md").read_text(encoding="utf-8")
    assert secret not in body and "[REDACTED:API_KEY]" in body


def test_reports_listed_newest_first_and_readable(repo_cfg: AppConfig) -> None:
    for day, text in (("2026-11-28", "# 2026-11-28 做梦晨报\n\n- 状态：success\n"),
                      ("2026-11-30", "# 2026-11-30 做梦晨报\n\n- 状态：partial\n"),
                      ("2026-11-29", "# 2026-11-29 做梦晨报\n\n- 状态：failed\n")):
        atomic_write_text(repo_cfg.memory_repo / "logs" / f"{day}-dream-report.md", text)
    atomic_write_text(repo_cfg.memory_repo / "logs" / "notes.txt", "不是晨报")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        reports = server.get("/api/reports")["reports"]
        report = server.get("/api/report?date=2026-11-29")
    assert [item["date"] for item in reports] == ["2026-11-30", "2026-11-29", "2026-11-28"]
    assert reports[0]["title"] == "2026-11-30 做梦晨报" and reports[0]["rel_path"] == "logs/2026-11-30-dream-report.md"
    assert report["ok"] is True
    assert {"date": "2026-11-29", "content": "# 2026-11-29 做梦晨报\n\n- 状态：failed\n"}.items() <= report.items()


@pytest.mark.parametrize("size,truncated", [(600 * 1024, False), (2 * 1024 * 1024 + 20, True)])
def test_large_daily_report_returns_bounded_utf8_preview(repo_cfg: AppConfig, size: int, truncated: bool) -> None:
    day = "2026-11-30"
    head = "# 做梦晨报\n\n"
    body = head + "续" * (size // 3) + "末尾标记\n"
    path = repo_cfg.memory_repo / "logs" / f"{day}-dream-report.md"
    atomic_write_text(path, body)
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        report = server.get(f"/api/report?date={day}")
    assert report["content"].startswith(head)
    assert report["truncated"] is truncated
    if truncated:
        assert "末尾标记" not in report["content"] and "�" not in report["content"]
        assert len(report["content"].encode("utf-8")) <= 2 * 1024 * 1024
    else:
        assert report["content"] == body
    assert path.read_text(encoding="utf-8") == body


def test_weekly_report_can_be_listed_and_read_on_same_date_as_daily(repo_cfg: AppConfig) -> None:
    day = "2026-11-30"
    logs = repo_cfg.memory_repo / "logs"
    atomic_write_text(logs / f"{day}-dream-report.md", "# 做梦晨报\n")
    atomic_write_text(logs / f"{day}-weekly-dream-report.md", "# 周梦\n\n本周主线。\n")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        reports = server.get("/api/reports")["reports"]
        weekly = server.get(f"/api/report?date={day}&kind=weekly")
        daily = server.get(f"/api/report?date={day}")
        status, _, _ = server.request("GET", f"/api/report?date={day}&kind=..%2Fcore")
    assert [(item["date"], item["kind"]) for item in reports] == [(day, "weekly"), (day, "daily")]
    assert weekly["kind"] == "weekly" and "本周主线" in weekly["content"]
    assert daily["kind"] == "daily" and "做梦晨报" in daily["content"]
    assert status == 400


def test_historical_period_reports_have_distinct_readable_keys(repo_cfg: AppConfig) -> None:
    logs = repo_cfg.memory_repo / 'logs'
    entries = {
        ('2026-12-12_to_2026-12-18', 'weekly'): '历史周报甲',
        ('2026-12-11_to_2026-12-18', 'weekly'): '历史周报乙',
        ('2026-11-20_to_2026-12-19', 'monthly'): '历史月报',
        ('2026-12-18', 'weekly'): '正常周报',
    }
    for (key, kind), text in entries.items():
        atomic_write_text(logs / f'{key}-{kind}-dream-report.md', f'# {text}\n')
    atomic_write_text(logs / '2026-12-19_to_2026-12-18-weekly-dream-report.md', '# 无效窗口')
    atomic_write_text(logs / '2026-12-12_to_2026-12-18-dream-report.md', '# 无效日报窗口')
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        reports = server.get('/api/reports')['reports']
        assert len(reports) == len(entries)
        assert (reports[0]['date'], reports[0]['kind']) == ('2026-11-20_to_2026-12-19', 'monthly')
        for entry in reports:
            key, kind = entry['date'], entry['kind']
            result = server.get(f'/api/report?date={key}&kind={kind}')
            assert result['content'] == f'# {entries[(key, kind)]}\n'
            if '_to_' in key:
                assert (entry['window_start'], entry['window_end']) == tuple(key.split('_to_'))
        for query in ('date=2026-12-19_to_2026-12-18&kind=weekly',
                      'date=2026-12-12_to_2026-12-18&kind=daily',
                      'date=2026-02-30_to_2026-03-01&kind=monthly',
                      'date=2026-12-12_to_..%2Fconfig&kind=weekly'):
            assert server.request('GET', f'/api/report?{query}')[0] == 400


@pytest.mark.parametrize("date", ["2026-11-30/../../config", "../config", "2026-13-99", "20261130", "", "2026-11-30-dream-report.md"])
def test_read_report_rejects_invalid_date(repo_cfg: AppConfig, date: str) -> None:
    atomic_write_text(repo_cfg.memory_repo / "logs" / "2026-11-30-dream-report.md", "# 晨报\n")
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        status, _, data = server.request("GET", "/api/report?date=" + urllib.parse.quote(date, safe=""))
    assert status in (400, 404), (date, data)
    assert "memory_repo" not in json.dumps(data, ensure_ascii=False)


def test_read_report_returns_404_when_missing(repo_cfg: AppConfig) -> None:
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        status, _, data = server.request("GET", "/api/report?date=2020-01-01")
    assert status == 404 and data["ok"] is False


# ============================================================ 前端安全约束（静态检查）

def test_app_js_contains_required_api_endpoints() -> None:
    source = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert 'requestJSON(`/api/${path}`)' in source
    for endpoint in ('"overview"', '"proposals"', '"reports"', '`report?date=', '`search?q=',
                     '`doc?id=', '`core/${enc(file)}`', '`lineage${query}`'):
        assert f'getJSON({endpoint}' in source, endpoint
    assert '`?project=${enc(key)}`' in source
    assert 'postJSON(`/api/doc/${enc(doc.id)}/correct`' in source
    assert '`/api/proposals/${enc(p.proposal_id)}/${action}`' in source
    assert 'finish("approve")' in source and 'finish("reject")' in source
    assert 'requestJSON(`/api/core/${enc(file)}`, "PUT", { body, content_hash: data.content_hash })' in source
    # 四个轻操作共用一个拼接前缀。
    assert 'postJSON("/api/doc/" + kind, { id: doc.id })' in source
    for kind in ("pin", "supersede", "archive", "reactivate"):
        assert f'"{kind}"' in source or f"{kind}:" in source, kind
    # 写请求必须携带同源安全头，且破坏性操作先确认。
    assert 'init.headers[UI_HEADER] = "1"' in source
    assert 'mode: "same-origin"' in source and 'referrerPolicy: "same-origin"' in source
    assert "window.confirm" in source


def test_css_keeps_hidden_attribute_effective() -> None:
    """回归：.drawer 设了 display:flex，会盖掉浏览器对 [hidden] 的默认 display:none。

    一旦失效，隐藏的抽屉会铺在屏幕右侧吞掉指针事件。
    """
    css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    assert "[hidden] { display: none !important; }" in css


def test_css_has_no_gradients_glows_or_purple_palette() -> None:
    """禁渐变、发光与紫色系；无模糊半径的实心焦点环和单层抽屉投影属于合理样式。"""
    css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    lowered = css.lower()
    for forbidden in ("gradient(", "text-shadow", "purple", "violet", "#8b5cf6", "#a855f7", "#7c3aed", "#6d28d9"):
        assert forbidden not in lowered, forbidden
    # 任何带模糊半径的投影（第三个长度值为正）都算发光。
    for match in re.finditer(r"box-shadow:\s*([^;]+);", lowered):
        lengths = re.findall(r"-?\d+(?:\.\d+)?px", match.group(1))
        if len(lengths) >= 3:
            assert float(lengths[2].removesuffix("px")) == 0.0, match.group(0)


def test_css_and_js_have_no_external_urls() -> None:
    for name in ("index.html", "styles.css", "app.js"):
        text = (STATIC_DIR / name).read_text(encoding="utf-8")
        for forbidden in ("http://", "https://", "//cdn", "@import", "url("):
            assert forbidden not in text, (name, forbidden)


# ============================================================ 编码与文件约束

NEW_FILES = [
    Path(__file__).resolve().parents[1] / "src" / "personal_memory" / "ui" / "__init__.py",
    Path(__file__).resolve().parents[1] / "src" / "personal_memory" / "ui" / "server.py",
    STATIC_DIR / "index.html",
    STATIC_DIR / "styles.css",
    STATIC_DIR / "app.js",
]


@pytest.mark.parametrize("path", NEW_FILES, ids=lambda p: p.name)
def test_new_files_are_utf8_without_bom_and_lf(path: Path) -> None:
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "不得含 UTF-8 BOM"
    assert b"\r" not in raw, "换行必须是 LF"
    raw.decode("utf-8")
    assert raw.endswith(b"\n")


def test_run_ui_server_rejects_external_host_without_binding(repo_cfg: AppConfig, capsys: pytest.CaptureFixture[str]) -> None:
    from personal_memory.ui import run_ui_server

    code = run_ui_server(repo_cfg, "0.0.0.0", 0, open_browser=False)
    captured = capsys.readouterr()
    assert code == 2
    assert "只允许监听本机回环地址" in captured.err
    assert not (repo_cfg.memory_repo / ".index" / "dream.lock").exists()


def test_run_ui_server_starts_and_shuts_down_cleanly(repo_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from personal_memory.ui import run_ui_server

    opened: list[str] = []
    import personal_memory.ui.server as ui

    monkeypatch.setattr(ui.webbrowser, "open", lambda url: opened.append(url) or True)
    monkeypatch.setattr(ui, "probe_gateway_health", lambda *a, **k: GATEWAY_DOWN)

    def serve_then_interrupt(self: UiServer, *args: object, **kwargs: object) -> None:
        self.server_address  # 确认服务已真实绑定后再模拟 Ctrl+C
        raise KeyboardInterrupt

    monkeypatch.setattr(UiServer, "serve_forever", serve_then_interrupt)
    code = run_ui_server(repo_cfg, "127.0.0.1", 0, open_browser=True)
    captured = capsys.readouterr()
    assert code == 0
    assert opened and opened[0].startswith("http://127.0.0.1:")
    assert "个人记忆工作台已开启" in captured.out
    assert "控制台已关闭" in captured.out


def test_detail_payload_omits_high_frequency_stats_from_frontmatter(repo_cfg: AppConfig) -> None:
    """详情读取不改写 .md、不记访问统计（动静分离）。"""
    note, path = write_episodic_note(repo_cfg.memory_repo, "只读详情", "正文", project="demo")
    before_stat = path.stat().st_mtime_ns
    with LiveServer(repo_cfg, gateway_probe=lambda: GATEWAY_DOWN) as server:
        for _ in range(3):
            server.get(f"/api/doc?id={note.id}")
        hits = server.get("/api/search?q=" + urllib.parse.quote("只读详情"))["items"]
    assert path.stat().st_mtime_ns == before_stat
    assert hits[0]["hit_count"] == 0


def test_cli_ui_handles_null_stdio_for_pythonw(repo_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """pythonw.exe 静默常驻时 sys.stdout/sys.stderr 为 None，CLI 必须安全落盘空设备而不崩。"""
    import sys

    import personal_memory.ui.server as ui
    from personal_memory.cli import main

    monkeypatch.setattr(ui, "probe_gateway_health", lambda *a, **k: GATEWAY_DOWN)

    def serve_then_interrupt(self: UiServer, *args: object, **kwargs: object) -> None:
        self.server_address
        raise KeyboardInterrupt

    monkeypatch.setattr(UiServer, "serve_forever", serve_then_interrupt)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    try:
        code = main(["--repo", str(repo_cfg.memory_repo), "ui", "--host", "127.0.0.1", "--port", "0", "--no-open"])
        assert code == 0
        assert sys.stdout is not None and sys.stderr is not None
    finally:
        for stream in (sys.stdout, sys.stderr):
            if stream is not None and getattr(stream, "name", "") == os.devnull:
                stream.close()
