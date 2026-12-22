"""在本地派生库批量记录 MCP 调用，并提供只读体检统计。"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
import time
from collections import Counter, defaultdict
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from statistics import fmean, median, quantiles
from tempfile import TemporaryDirectory
from threading import Lock, Timer
from typing import Any, TypeVar

from personal_memory import __version__
from personal_memory.config import AppConfig
from personal_memory.index.db import open_db, transaction
from personal_memory.models import CHINA_TZ
from personal_memory.storage.markdown_io import atomic_write_text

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
_CREATE_HEALTH = """
CREATE TABLE IF NOT EXISTS mcp_telemetry_health (
    repo_fingerprint TEXT PRIMARY KEY,
    loaded_version TEXT NOT NULL,
    started_at TEXT NOT NULL,
    last_flush_at TEXT NOT NULL,
    checked_at TEXT NOT NULL,
    queued_count INTEGER NOT NULL,
    dropped_count INTEGER NOT NULL,
    error_count INTEGER NOT NULL,
    last_error_code TEXT NOT NULL,
    last_error_at TEXT NOT NULL
)
"""
_UPSERT_HEALTH = """
INSERT INTO mcp_telemetry_health VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(repo_fingerprint) DO UPDATE SET
    loaded_version = CASE WHEN excluded.started_at >= started_at
        THEN excluded.loaded_version ELSE loaded_version END,
    started_at = max(started_at, excluded.started_at),
    last_flush_at = max(last_flush_at, excluded.last_flush_at),
    checked_at = max(checked_at, excluded.checked_at),
    queued_count = excluded.queued_count,
    dropped_count = dropped_count + excluded.dropped_count,
    error_count = error_count + excluded.error_count,
    last_error_code = CASE WHEN excluded.last_error_at > last_error_at
        THEN excluded.last_error_code ELSE last_error_code END,
    last_error_at = max(last_error_at, excluded.last_error_at)
"""
_ERROR_CODES = {"db_locked", "io_error", "queue_full", "init_error"}
_MARKER_NAME = "telemetry-error.json"
_RETRY_SECONDS = 5
_MARKER_INTERVAL = 30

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


def _now() -> str:
    return datetime.now(CHINA_TZ).isoformat(timespec="microseconds")


@dataclass
class TelemetryBuffer:
    cfg: AppConfig
    rows: list[tuple] = field(default_factory=list)
    started_at: str = ""
    dropped_count: int = 0
    error_count: int = 0
    last_error_code: str = ""
    last_error_at: str = ""
    last_marker_write: float = float("-inf")

    def note_error(self, code: str, dropped: int = 0) -> None:
        self.dropped_count += dropped
        self.error_count += int(code != "queue_full")
        self.last_error_code = code
        self.last_error_at = _now()

    def merge_health(self, other: TelemetryBuffer) -> None:
        self.started_at = max(self.started_at, other.started_at)
        self.dropped_count += other.dropped_count
        self.error_count += other.error_count
        if other.last_error_at > self.last_error_at:
            self.last_error_at, self.last_error_code = other.last_error_at, other.last_error_code
        self.last_marker_write = max(self.last_marker_write, other.last_marker_write)


_pending: dict[Path, TelemetryBuffer] = {}
_retry: dict[Path, TelemetryBuffer] = {}
_pending_count = 0
_pending_lock = Lock()
_flush_scheduled = False
_retry_scheduled = False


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


def _repo_fingerprint(repo: Path) -> str:
    return hashlib.sha256(str(repo.resolve()).encode()).hexdigest()[:12]


def _error_code(exc: Exception) -> str:
    if isinstance(exc, sqlite3.Error):
        primary = (getattr(exc, "sqlite_errorcode", 0) or 0) & 0xFF
        if primary in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            return "db_locked"
        if primary in (sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_READONLY, sqlite3.SQLITE_IOERR,
                       sqlite3.SQLITE_FULL, sqlite3.SQLITE_PERM, sqlite3.SQLITE_NOTADB, sqlite3.SQLITE_CORRUPT):
            return "io_error"
    return "io_error" if isinstance(exc, OSError) else "init_error"


def _write_batch(batch: TelemetryBuffer) -> None:
    cfg = batch.cfg
    if not cfg.memory_repo.is_dir():
        raise FileNotFoundError
    fingerprint = _repo_fingerprint(cfg.memory_repo)
    with open_db(cfg) as conn, transaction(conn):
        conn.execute(_CREATE_TABLE)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_mcp_telemetry_called_at ON mcp_telemetry(called_at)")
        conn.execute(_CREATE_HEALTH)
        if batch.rows:
            conn.executemany(_INSERT, batch.rows)
        with _pending_lock:
            waiting = _pending.get(cfg.memory_repo)
            queued = len(waiting.rows) if waiting else 0
        now = _now()
        conn.execute(_UPSERT_HEALTH, (
            fingerprint, __version__, batch.started_at, now if batch.rows else "", now, queued,
            batch.dropped_count, batch.error_count, batch.last_error_code, batch.last_error_at,
        ))


def _write_error_marker(batch: TelemetryBuffer) -> None:
    now = time.monotonic()
    if now - batch.last_marker_write < _MARKER_INTERVAL:
        return
    batch.last_marker_write = now
    try:
        if batch.cfg.index_dir.is_dir():
            atomic_write_text(batch.cfg.index_dir / _MARKER_NAME, json.dumps({
                "timestamp": batch.last_error_at, "last_error_code": batch.last_error_code,
                "dropped_count": batch.dropped_count,
            }))
    except Exception:
        # 目录也不可写时，计数保留在内存，等待下一次数据库事务。
        pass


def _schedule_flush_locked(delay: float = 0.5) -> None:
    global _flush_scheduled
    if _flush_scheduled or not _pending:
        return
    timer = Timer(delay, _flush_pending)
    timer.daemon = False  # 正常退出时让已排队的调用完成刷盘。
    try:
        timer.start()
    except RuntimeError:
        for batch in _pending.values():
            batch.note_error("init_error")
    else:
        _flush_scheduled = True


def _retry_flush() -> None:
    global _retry_scheduled, _flush_scheduled
    with _pending_lock:
        _retry_scheduled = False
        if _flush_scheduled or not _retry:
            return
        _flush_scheduled = True
    _flush_pending(retry_all=True)


def _flush_pending(*, retry_all: bool = False) -> None:
    global _pending, _pending_count, _flush_scheduled, _retry_scheduled
    with _pending_lock:
        batches, _pending = _pending, {}
        _pending_count = 0
        for repo in list(_retry) if retry_all else batches.keys():
            if previous := _retry.pop(repo, None):
                if repo in batches:
                    batches[repo].merge_health(previous)
                else:
                    batches[repo] = previous
    try:
        for repo, batch in batches.items():
            try:
                _write_batch(batch)
            except Exception as exc:
                batch.note_error(_error_code(exc), dropped=len(batch.rows))
                batch.rows.clear()
                with _pending_lock:
                    _retry[repo] = batch
                _write_error_marker(batch)
    finally:
        with _pending_lock:
            _flush_scheduled = False
            _schedule_flush_locked()
            if _retry and not _retry_scheduled:
                # 只重试失败登记，服务空闲时也能恢复，故障不会拖住正常退出。
                timer = Timer(_RETRY_SECONDS, _retry_flush)
                timer.daemon = True
                try:
                    timer.start()
                except RuntimeError:
                    pass  # 已保留失败计数，下次入队时仍可登记。
                else:
                    _retry_scheduled = True


def _enqueue(batch: TelemetryBuffer, *, delay: float = 0.5) -> None:
    global _pending_count
    if not (batch.rows or batch.started_at or batch.dropped_count or batch.error_count):
        return
    with _pending_lock:
        target = _pending.setdefault(batch.cfg.memory_repo, TelemetryBuffer(batch.cfg))
        target.merge_health(batch)
        accepted = min(len(batch.rows), max(0, _MAX_PENDING - _pending_count))
        target.rows.extend(batch.rows[:accepted])
        _pending_count += accepted
        if rejected := len(batch.rows) - accepted:
            target.note_error("queue_full", dropped=rejected)
        _schedule_flush_locked(delay)


def start_telemetry(cfg: AppConfig) -> None:
    """正式 Stdio 服务异步登记一次启动，构建服务时不访问索引。"""
    _enqueue(TelemetryBuffer(cfg, started_at=_now()), delay=0)


@asynccontextmanager
async def buffer_session_calls(_server: Any, *, cfg: AppConfig) -> AsyncIterator[TelemetryBuffer]:
    """嵌入式会话结束后再写观测，调用方可在会话内核对仓库状态。"""
    batch = TelemetryBuffer(cfg)
    try:
        yield batch
    finally:
        _enqueue(batch)


def record_tool_call(
    cfg: AppConfig, *, tool_name: str, arguments: Mapping[str, Any] | None,
    result: Any, latency_ms: float, is_error: bool = False, session: TelemetryBuffer | None = None,
) -> None:
    """脱敏后提交给后台批量写入，数据库等待不进入工具响应路径。"""
    batch = session if session is not None else TelemetryBuffer(cfg)
    try:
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
        if len(batch.rows) < _MAX_PENDING:
            batch.rows.append(row)
        else:
            batch.note_error("queue_full", dropped=1)
    except Exception as exc:
        batch.note_error(_error_code(exc), dropped=1)
    if session is None:
        _enqueue(batch)


_T = TypeVar("_T")


def _file_version(path: Path) -> tuple | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _digest(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def _read_snapshot(path: Path, lookup: Callable[[sqlite3.Connection], _T], empty: _T) -> _T:
    """读取稳定的 DB/WAL 组合，SQLite 只在临时副本中管理 WAL 和共享内存。"""
    path = path.resolve()
    wal, shm, journal = (path.with_name(path.name + suffix) for suffix in ("-wal", "-shm", "-journal"))

    def versions() -> tuple:
        return _file_version(path), _file_version(wal), shm.exists(), journal.exists()

    def query(database: Path, *, immutable: bool) -> _T:
        uri = database.as_uri() + "?mode=ro" + ("&immutable=1" if immutable else "")
        with closing(sqlite3.connect(uri, uri=True, timeout=5)) as conn, transaction(conn, immediate=False):
            conn.row_factory = sqlite3.Row
            return lookup(conn)

    for _ in range(3):
        before = versions()
        if before[0] is None:
            return empty
        if before[3]:
            continue  # 回滚日志尚未收尾，不能把主文件当作已提交快照。
        try:
            if before[1] is None and not before[2]:
                result = query(path, immutable=True)
                if before == versions():
                    return result
                continue
            with TemporaryDirectory(prefix="memory-telemetry-read-") as scratch:
                copy = Path(scratch).resolve() / path.name
                sources = (path, wal) if before[1] is not None else (path,)
                for source in sources:
                    shutil.copyfile(source, copy.with_name(source.name))
                # Windows 的文件时间可能延迟刷新，再校验字节避免拼接不同世代的 DB 和 WAL。
                if before == versions() and all(
                    _digest(source) == _digest(copy.with_name(source.name)) for source in sources
                ) and before == versions():
                    return query(copy, immutable=False)
        except (OSError, sqlite3.Error):
            if before == versions():
                raise
    raise sqlite3.OperationalError("unstable telemetry snapshot")


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?", (name,)).fetchone() is not None


def _safe_timestamp(value: object) -> str:
    if not isinstance(value, str) or len(value) > 40:
        return ""
    try:
        stamp = datetime.fromisoformat(value)
        return stamp.astimezone(CHINA_TZ).isoformat(timespec="microseconds") if stamp.tzinfo else ""
    except (ValueError, OverflowError):
        return ""


def _safe_count(value: object) -> int:
    return max(value, 0) if type(value) is int else 0


def _safe_error(value: object) -> str:
    return value if isinstance(value, str) and value in _ERROR_CODES else ""


def _read_error_marker(path: Path) -> tuple[str, str, int]:
    try:
        with path.open("rb") as stream:
            marker = json.loads(stream.read(1024))
        if isinstance(marker, dict):
            return (_safe_timestamp(marker.get("timestamp")), _safe_error(marker.get("last_error_code")),
                    _safe_count(marker.get("dropped_count")))
    except (OSError, ValueError, RecursionError):
        pass
    return "", "", 0


def read_telemetry_health(cfg_or_db: AppConfig | str | Path) -> dict[str, Any]:
    """读取脱敏健康状态。时间表示最近启动或刷盘，不能据此判断进程仍存活。"""
    cfg = cfg_or_db if isinstance(cfg_or_db, AppConfig) else None
    path = cfg.db_path if cfg else Path(cfg_or_db)
    repo = cfg.memory_repo if cfg else (path.parent.parent if path.parent.name == ".index" else path.parent)
    health = dict(state="uninitialized", loaded_version="", last_seen_at="", started_at="", repo_fingerprint="",
                  last_flush_at="", call_count=0, queued_count=0, dropped_count=0, error_count=0, last_error_code="")

    def lookup(conn: sqlite3.Connection) -> tuple[sqlite3.Row | None, int]:
        row = None
        if _has_table(conn, "mcp_telemetry_health"):
            row = conn.execute("SELECT * FROM mcp_telemetry_health WHERE repo_fingerprint=?",
                               (health["repo_fingerprint"],)).fetchone()
        count = conn.execute("SELECT count(*) FROM mcp_telemetry").fetchone()[0] if _has_table(conn, "mcp_telemetry") else 0
        return row, count

    checked_at = ""
    try:
        health["repo_fingerprint"] = _repo_fingerprint(repo)
        row, count = _read_snapshot(path, lookup, (None, 0))
        health["call_count"] = count
        if row is not None:
            loaded = row["loaded_version"]
            if isinstance(loaded, str) and re.fullmatch(r"[0-9][A-Za-z0-9.+_-]{0,63}", loaded):
                health["loaded_version"] = loaded
            checked_at = _safe_timestamp(row["checked_at"])
            for key in ("started_at", "last_flush_at"):
                health[key] = _safe_timestamp(row[key])
            for key in ("queued_count", "dropped_count", "error_count"):
                health[key] = _safe_count(row[key])
            health["last_error_code"] = _safe_error(row["last_error_code"])
        started, flushed = health["started_at"], health["last_flush_at"]
        health["last_seen_at"] = max(started, flushed)
        if count and (not started or flushed >= started):
            health["state"] = "active"
        elif started:
            health["state"] = "started_no_calls"
    except (OSError, sqlite3.Error, IndexError, RuntimeError, ValueError):
        health["state"] = "unknown"

    timestamp, code, dropped = _read_error_marker(path.parent / _MARKER_NAME)
    if timestamp > checked_at and code:
        health.update(state="flush_error", last_error_code=code,
                      dropped_count=health["dropped_count"] + dropped, error_count=health["error_count"] + 1)
    return health


def _load_calls(cfg: AppConfig, cutoff: datetime, now: datetime, recent: int) -> tuple[list[sqlite3.Row], list[dict]]:
    bounds = (cutoff.isoformat(timespec="microseconds"), now.isoformat(timespec="microseconds"))

    def lookup(conn: sqlite3.Connection) -> tuple[list[sqlite3.Row], list[dict]]:
        if not _has_table(conn, "mcp_telemetry"):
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

    return _read_snapshot(cfg.db_path, lookup, ([], []))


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
