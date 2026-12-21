"""在本地派生库批量记录 MCP 调用，并提供只读体检统计。"""

from __future__ import annotations

import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager, closing, suppress
from datetime import datetime, timedelta
from statistics import fmean, median, quantiles
from threading import Lock, Timer
from typing import Any

from personal_memory.config import AppConfig
from personal_memory.index.db import open_db, transaction
from personal_memory.models import CHINA_TZ

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS mcp_telemetry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    called_at TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT '',
    project TEXT NOT NULL DEFAULT '',
    query_preview TEXT NOT NULL DEFAULT '',
    latency_ms REAL NOT NULL DEFAULT 0,
    hit_count INTEGER NOT NULL DEFAULT 0,
    budget_truncated INTEGER NOT NULL DEFAULT 0,
    is_error INTEGER NOT NULL DEFAULT 0
)
"""
_INSERT = """
INSERT INTO mcp_telemetry (called_at, tool_name, mode, project, query_preview, latency_ms,
                           hit_count, budget_truncated, is_error)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
_MODES = {
    "memory_search": "search",
    "memory_bootstrap": "bootstrap_full",
    "memory_read": "read",
    "memory_deep_recall": "deep_recall",
    "memory_write": "write",
    "memory_correct": "correct",
    "memory_proposals": "proposals_list",
}
_PREVIEW_FIELDS = {
    "memory_search": ("query", "next_step"),
    "memory_deep_recall": ("query",),
    "memory_read": ("id_or_path",),
}
_SEARCH_MODES = {"search", "activate", "deep_recall"}
_PRIVATE_KEY_TAIL = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*")
_PREVIEW_SENSITIVE = re.compile(
    r"(?P<EMAIL>[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)"
    r"|(?P<PHONE>(?<![0-9])(?:\+86[ -]?)?1[0-9]{10}(?![0-9]))"
    r'''|(?P<PATH>(?<![\w/\\])(?:[A-Za-z]:[\\/]|\\\\|/(?=\S))[^\r\n"'`<>|]*)'''
)
_MAX_PENDING = 1024
_PendingCall = tuple[AppConfig, tuple]
_pending: list[_PendingCall] = []
_pending_lock = Lock()
_flush_scheduled = False


def _safe_excerpt(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    from personal_memory.wechat_privacy import clean_wechat_text

    # 必须先完整识别账号与凭据，避免预览边界截掉识别所需的后缀。
    redacted = clean_wechat_text(value)
    redacted = _PRIVATE_KEY_TAIL.sub("[REDACTED:PRIVATE_KEY]", redacted)
    redacted = _PREVIEW_SENSITIVE.sub(lambda match: f"[REDACTED:{match.lastgroup}]", redacted)
    # 体检单直接打印预览，先去掉控制字符和换行。
    return " ".join("".join(c if c.isprintable() else " " for c in redacted).split())[:limit]


def _mode(tool_name: str, arguments: Mapping[str, Any]) -> str:
    if tool_name == "memory_search" and (arguments.get("next_step") is not None or arguments.get("subject")):
        return "activate"
    if tool_name == "memory_bootstrap" and arguments.get("project_only") is True:
        return "bootstrap_project_only"
    return _MODES.get(tool_name, "unknown")


def _hit_count(payload: Mapping[str, Any]) -> int:
    total = payload.get("total_returned")
    if type(total) is int and total >= 0:
        return total
    for key in ("hits", "items", "proposals"):
        if isinstance(items := payload.get(key), list):
            return len(items)
    # 开场分多个区段返回，每条实际返回的卡片计一次。
    return int(bool(payload.get("current_project"))) + sum(
        len(items) for key in ("core_summaries", "recent_project_decisions", "recent_highlights", "active_projects")
        if isinstance(items := payload.get(key), list)
    )


def _flush_pending() -> None:
    global _flush_scheduled
    while True:
        with _pending_lock:
            if not _pending:
                _flush_scheduled = False
                return
            batch = _pending.copy()
            _pending.clear()
        by_repo = defaultdict(list)
        for cfg, row in batch:
            by_repo[cfg.memory_repo].append((cfg, row))
        for entries in by_repo.values():
            cfg = entries[0][0]
            # 锁、损坏、权限或目录消失都只影响这一批观测。
            with suppress(Exception):
                if cfg.memory_repo.is_dir():
                    with open_db(cfg) as conn, transaction(conn):
                        conn.execute(_CREATE_TABLE)
                        conn.execute("CREATE INDEX IF NOT EXISTS idx_mcp_telemetry_called_at "
                                     "ON mcp_telemetry(called_at)")
                        conn.executemany(_INSERT, (row for _, row in entries))


def _enqueue_calls(calls: list[_PendingCall]) -> None:
    global _flush_scheduled
    with _pending_lock:
        _pending.extend(calls[:_MAX_PENDING - len(_pending)])
        if _pending and not _flush_scheduled:
            # 合并短时间内的调用，正常退出时让已提交批次完成。
            timer = Timer(0.5, _flush_pending)
            timer.daemon = False
            timer.start()
            _flush_scheduled = True


@asynccontextmanager
async def buffer_session_calls(_server: Any) -> AsyncIterator[list[_PendingCall]]:
    """嵌入式会话结束后再写观测，调用方可在会话内核对仓库状态。"""
    calls: list[_PendingCall] = []
    try:
        yield calls
    finally:
        with suppress(Exception):
            _enqueue_calls(calls)


def record_tool_call(
    cfg: AppConfig, *, tool_name: str, arguments: Mapping[str, Any] | None,
    result: Any, latency_ms: float, is_error: bool = False, session: list[_PendingCall] | None = None,
) -> None:
    """脱敏后提交给后台批量写入，数据库等待不进入工具响应路径。"""
    with suppress(Exception):
        arguments = arguments if isinstance(arguments, Mapping) else {}
        tool_name = tool_name if tool_name in _MODES else "unknown"
        payload = result if isinstance(result, Mapping) else getattr(result, "structured_content", None)
        payload = payload if isinstance(payload, Mapping) and not is_error else {}
        preview = next((text for field in _PREVIEW_FIELDS.get(tool_name, ())
                        if (text := _safe_excerpt(arguments.get(field), 60))), "")
        project = _safe_excerpt(payload.get("resolved_project") or arguments.get("project") or payload.get("project"), 120)
        called_at = datetime.now(CHINA_TZ) - timedelta(milliseconds=latency_ms)
        row = (called_at.isoformat(timespec="microseconds"), tool_name, _mode(tool_name, arguments),
               project, preview, latency_ms, _hit_count(payload), int(bool(payload.get("budget_truncated"))), int(is_error))
        if session is None:
            _enqueue_calls([(cfg, row)])
        elif len(session) < _MAX_PENDING:
            session.append((cfg, row))


def _load_calls(cfg: AppConfig, cutoff: datetime, now: datetime, recent: int) -> tuple[list[sqlite3.Row], list[dict]]:
    path = cfg.db_path
    if not path.is_file():
        return [], []
    bounds = (cutoff.isoformat(timespec="microseconds"), now.isoformat(timespec="microseconds"))
    # 读取当前 WAL 中已提交的数据，旧库和空库无需创建观测表。
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)) as conn:
        conn.row_factory = sqlite3.Row
        with transaction(conn, immediate=False):
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='mcp_telemetry'").fetchone():
                return [], []
            calls = conn.execute("""
                SELECT called_at, tool_name, mode, project, latency_ms, hit_count, budget_truncated, is_error
                FROM mcp_telemetry WHERE called_at BETWEEN ? AND ? ORDER BY called_at, id
            """, bounds).fetchall()
            latest = conn.execute("""
                SELECT called_at, tool_name, mode, project, query_preview, latency_ms, hit_count,
                       budget_truncated, is_error
                FROM mcp_telemetry WHERE called_at BETWEEN ? AND ? ORDER BY called_at DESC, id DESC LIMIT ?
            """, (*bounds, min(recent, len(calls))))
            return calls, [dict(row) for row in latest]


def _burst_windows(calls: list[sqlite3.Row]) -> dict[str, int]:
    """按调用起点滑动 60 秒，合并共享调用的达标窗口。"""
    timestamps = [datetime.fromisoformat(row["called_at"]) for row in calls]
    left = count = peak = 0
    last_burst_end = -1
    window = timedelta(seconds=60)
    for right, stamp in enumerate(timestamps):
        while stamp - timestamps[left] > window:
            left += 1
        size = right - left + 1
        peak = max(peak, size)
        if size >= 5:
            count += int(left > last_burst_end)
            last_burst_end = right
    return {"count": count, "max_calls": peak}


def _counts(rows: list[sqlite3.Row], key: str) -> dict[str, int]:
    counts = Counter(row[key] for row in rows)
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def summarize_telemetry(cfg: AppConfig, *, days: int = 7, recent: int = 10) -> dict[str, Any]:
    """统计北京时间近指定天数内的调用，排除错误调用后计算检索空命中率。"""
    if days < 1 or recent < 0:
        raise ValueError("--days 须至少为 1，--recent 须为非负整数。")
    now = datetime.now(CHINA_TZ)
    cutoff = now - timedelta(days=min(days, now.toordinal() - 1))
    calls, latest = _load_calls(cfg, cutoff, now, recent)
    by_tool = defaultdict(list)
    for row in calls:
        by_tool[row["tool_name"]].append(row["latency_ms"])
    latencies = [row["latency_ms"] for row in calls]
    p95 = quantiles(latencies, n=20, method="inclusive")[-1] if len(latencies) > 1 else max(latencies, default=0.0)
    searches = [row for row in calls if row["mode"] in _SEARCH_MODES and not row["is_error"]]
    zero_hits = sum(row["hit_count"] == 0 for row in searches)
    return {
        "days": days,
        "total_calls": len(calls),
        "error_calls": sum(row["is_error"] for row in calls),
        "by_tool": {tool: {"count": len(values), "avg_latency_ms": fmean(values)}
                    for tool, values in sorted(by_tool.items(), key=lambda item: (-len(item[1]), item[0]))},
        "by_mode": _counts(calls, "mode"),
        "by_project": _counts(calls, "project"),
        "search_zero_hit_count": zero_hits,
        "search_zero_hit_rate": zero_hits / len(searches) if searches else 0.0,
        "budget_truncated_count": sum(row["budget_truncated"] for row in calls),
        "latency_ms": {"p50": median(latencies) if latencies else 0.0, "p95": p95,
                       "max": max(latencies, default=0.0), "avg": fmean(latencies) if latencies else 0.0},
        "burst_windows": _burst_windows(calls),
        "recent_calls": latest,
    }
