"""本机记忆工作台 HTTP 服务：仅回环监听、同源校验、路径限制在数据仓内、零密钥输出。"""

from __future__ import annotations

import codecs
import json
import os
import re
import socket
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from datetime import datetime, timedelta
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from stat import S_ISREG
from subprocess import CalledProcessError
from typing import Any

from personal_memory.cli import telemetry_health
from personal_memory.config import AppConfig
from personal_memory.dream import DreamLock, DreamLockError
from personal_memory.harvest.redactor import redact_text
from personal_memory.harvest.wechat_sync_status import read_wechat_sync_health
from personal_memory.index.db import open_db, transaction
from personal_memory.index.embeddings import get_embedding_stats, refresh_after_write
from personal_memory.index.indexer import (
    _read_stable_document, _still_current, get_document_row, record_project_search_hits, sync_index, upsert_document,
)
from personal_memory.index.links import get_document_links
from personal_memory.index.search import resolve_project_filter, search_memories
from personal_memory.mcp_server.tools import (
    CORE_SUMMARY_MAX_CHARS, CorrectionError, correct_locked, project_correction_excerpt, refresh_correction_snapshot,
)
from personal_memory.models import CHINA_TZ, MemoryDocument, is_expired, normalize_project_name, now_iso, validate_valid_until
from personal_memory.storage.git_ops import git_commit_paths, git_worktree_status
from personal_memory.storage.markdown_io import (
    atomic_write_text,
    make_summary,
    normalize_lf,
    parse_markdown_file,
    serialize_document,
    sha256_text,
)
from personal_memory.storage.repo import (
    StaleCoreProposalError, infer_bucket, iter_markdown_stats, list_pending_proposals, reactivate_archived_doc,
    resolve_core_proposal,
)

__all__ = [
    "CORE_FILES",
    "CSP",
    "DEFAULT_PORT",
    "LOOPBACK_HOSTS",
    "STATIC_DIR",
    "RequestError",
    "UiRequestHandler",
    "UnsafePathError",
    "build_overview",
    "create_ui_server",
    "probe_gateway_health",
    "run_ui_server",
    "safe_repo_path",
    "validate_bind_host",
]


LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
CORE_FILES = ("profile.md", "preferences.md", "decision_style.md", "rules.md")
DEFAULT_PORT = 3789
STATIC_DIR = Path(__file__).resolve().parent / "static"

# 只放行自身脚本与样式，不含任何 unsafe-inline / unsafe-eval。
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; "
    "form-action 'self'; frame-ancestors 'none'"
)
_SECURITY_HEADERS = (
    ("Content-Security-Policy", CSP),
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Cross-Origin-Opener-Policy", "same-origin"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
)
_STATIC_ROUTES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
_UI_HEADER = "X-Personal-Memory-UI"
_MAX_BODY_BYTES = 2 * 1024 * 1024
_MAX_QUERY_CHARS = 200
_MAX_LIST_ITEMS = 40
_READABLE_TOPS = frozenset({"core", "projects", "episodic", "daily", "archive", "inbox"})
_BACKFILL_KIND = re.compile(r"^kind:[ \t]*['\"]?backfill_chunk", re.MULTILINE)
_WIN_RESERVED = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}
_CATEGORY_SCOPES = {
    "all": "d.bucket IN ('core', 'projects', 'episodic', 'daily', 'inbox')",
    "projects": "d.bucket = 'projects' AND d.status = 'active'",
    "episodic": "d.bucket = 'episodic'",
    "daily": "d.bucket = 'daily'",
    "inbox": "d.bucket = 'inbox'",
    "archive": "d.bucket = 'archive'",
}
_LIST_COLUMNS = (
    "d.id, d.rel_path, d.bucket, d.tier, d.status, d.project, d.tags_json, d.pinned, "
    "d.title, d.summary, d.body, d.updated_at, d.valid_until, COALESCE(a.hit_count, 0) AS hit_count"
)
_LIST_FROM = "FROM documents AS d LEFT JOIN access_stats AS a ON a.doc_id = d.id"


class UnsafePathError(ValueError):
    """请求的路径不在数据仓允许访问的范围内。"""


class RequestError(Exception):
    """可直接展示给本机用户的受控错误。"""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def validate_bind_host(host: str) -> str:
    """只接受本机回环地址，返回实际用于绑定的地址。"""
    candidate = str(host or "").strip().lower()
    if candidate == "[::1]":
        return "::1"
    if candidate == "localhost":
        return "127.0.0.1"
    if candidate in LOOPBACK_HOSTS:
        return candidate
    raise RequestError(403, "控制台只允许监听本机回环地址（127.0.0.1 / localhost / ::1）。")


def safe_repo_path(repo_root: Path, rel_path: str) -> Path:
    """把仓内相对路径解析为数据仓内的绝对路径，拒绝越界、绝对路径与链接。"""
    rel_path = str(rel_path)
    parts = rel_path.split("/")
    if not rel_path or rel_path.startswith("/"):
        raise UnsafePathError("只接受数据仓内的相对路径。")
    for part in parts:
        if part in ("", ".", "..") or part.endswith((" ", ".")):
            raise UnsafePathError("路径包含不允许的片段。")
        if any(ord(ch) < 32 or ch in '\\:<>"/|?*' for ch in part):
            raise UnsafePathError("路径包含不允许的字符。")
        if part.split(".")[0].lower() in _WIN_RESERVED:
            raise UnsafePathError("路径包含系统保留名。")
    root = repo_root.resolve()
    resolved = root.joinpath(*parts).resolve()
    # 逐级确认没有经过符号链接或目录联接，且最终仍在数据仓内（Windows 下忽略大小写差异）。
    if os.path.normcase(str(resolved)) != os.path.normcase(str(root.joinpath(*parts))) or not resolved.is_relative_to(root):
        raise UnsafePathError("路径越出数据仓或经过链接。")
    return resolved


def readable_repo_path(repo_root: Path, rel_path: str) -> Path:
    """在 safe_repo_path 之上再限定为可浏览的记忆区域（不含 .git、.index、logs 等）。"""
    parts = str(rel_path).split("/")
    top = parts[0].lower()
    allowed = top in _READABLE_TOPS and (top != "inbox" or (len(parts) >= 3 and parts[1] in ("pending", "backfill")))
    if not allowed or len(parts) < 2 or not parts[-1].lower().endswith(".md"):
        raise UnsafePathError("该位置不在可浏览的 Markdown 记忆范围内。")
    return safe_repo_path(repo_root, rel_path)


def _require_core_file(filename: str) -> str:
    """核心档案仅限四份固定文件名，杜绝借编辑接口触碰其他路径。"""
    if filename not in CORE_FILES:
        raise UnsafePathError("核心档案仅限四份固定文件。")
    return filename


def _reject_secrets(text: str, what: str) -> None:
    """写入前检测疑似凭据：命中则拒绝保存，不悄悄改写用户输入。"""
    _, counts = redact_text(text)
    if any(counts.values()):
        raise RequestError(400, f"{what}疑似包含 {sum(counts.values())} 处密钥或令牌，请删除后再保存。")


def _safe_output(value: Any) -> Any:
    """只清洗展示副本；读取既有记录时不改动源文件。"""
    if isinstance(value, str):
        return redact_text(value)[0]
    if isinstance(value, dict):
        return {key: _safe_output(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_safe_output(item) for item in value]
    return value


def _public_summary(body: str, summary: str, limit: int, offset: int = 0) -> str:
    """先处理完整正文再截断，避免输出被截断的凭据。"""
    clean, hits = redact_text(body)
    snippet = make_summary(clean) if hits else redact_text(summary)[0]
    return project_correction_excerpt(body, snippet, 0 if hits else offset)[:limit]


@contextmanager
def _write_guard(cfg: AppConfig) -> Iterator[None]:
    """复用收割/做梦的跨进程单实例锁，避免与后台任务同时改写同一份记忆。"""
    try:
        with DreamLock(cfg.memory_repo, purpose="harvest"):
            yield
    except DreamLockError:
        raise RequestError(409, "已有收割或做梦任务正在进行，请稍后再试。") from None


def _snapshot_changes(
    cfg: AppConfig, message: str, blobs: Mapping[str, bytes | None], *, publish: bool,
) -> str:
    """提交操作实际写入的版本，Git 失败时仍发布开场快照。"""
    try:
        if blobs and (cfg.memory_repo / ".git").exists():
            git_commit_paths(cfg.memory_repo, blobs, f"控制台：{message}", expected_blobs=blobs)
    except (CalledProcessError, OSError, RuntimeError, ValueError) as exc:
        print(f"控制台 Git 快照未能完成（{type(exc).__name__}），文件和索引已保存。", file=sys.stderr)
        message += "Git 快照未能完成，文件和索引已保存。"
    if publish:
        try:
            from personal_memory.storage.publish import publish_memory_snapshot

            result = publish_memory_snapshot(cfg)
            if result.get("errors"):
                print("控制台开场快照部分发布失败。", file=sys.stderr)
        except Exception as exc:
            print(f"控制台开场快照发布失败（{type(exc).__name__}）。", file=sys.stderr)
    return message


def _sync_and_snapshot(
    cfg: AppConfig, message: str, blobs: Mapping[str, bytes | None], *, background: UiServer | None, publish: bool = False,
) -> str:
    """在写锁内完成索引同步，Web 请求把冻结版本交给后台。"""
    sync_index(cfg)
    publish = publish and cfg.publish.enabled
    if background is None:
        return _snapshot_changes(cfg, message, blobs, publish=publish)
    if publish or (blobs and (cfg.memory_repo / ".git").exists()):
        background.queue_snapshot(message, blobs, publish=publish)
    return message


# ====================================================================== 网关探测

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """探测不跟随跳转，避免被重定向到本机以外的主机。"""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


def probe_gateway_health(base_url: str, *, timeout: float = 1.5) -> dict[str, Any]:
    """只对本机网关发一次 GET <base>/models 探测连通性；不带密钥、不发推理、不走代理。"""
    result: dict[str, Any] = {"state": "invalid", "endpoint": "", "message": "", "latency_ms": None, "model_count": None}

    def finish(state: str, message: str) -> dict[str, Any]:
        result.update(state=state, message=message)
        return result

    try:
        parsed = urllib.parse.urlsplit(str(base_url).strip())
        host = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:
        return finish("invalid", "网关地址格式无效。")
    if parsed.scheme not in ("http", "https") or not host:
        return finish("invalid", "尚未配置有效的网关地址。")
    if host not in LOOPBACK_HOSTS:
        # 非本机地址一律不探测，避免把任何请求发往外部主机。
        return finish("skipped", "网关不在本机，已跳过探测。")
    # 固定探测 Magpie 的模型列表；配置中的路径、查询和凭据均不转发。
    host = validate_bind_host(host)
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc += f":{port}"
    endpoint = f"{parsed.scheme}://{netloc}/v1/models"
    result["endpoint"] = endpoint
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    request = urllib.request.Request(endpoint, method="GET", headers={"Accept": "application/json"})
    started = time.monotonic()
    try:
        with opener.open(request, timeout=timeout) as response:
            payload = response.read(65536)
            status_code = int(response.status)
    except urllib.error.HTTPError as exc:
        return finish("auth" if exc.code in (401, 403) else "error", f"网关返回 HTTP {exc.code}。")
    except (urllib.error.URLError, TimeoutError, socket.timeout, OSError):
        return finish("unreachable", "网关没有响应，可能尚未启动。")
    result["latency_ms"] = int((time.monotonic() - started) * 1000)
    try:
        data = json.loads(payload.decode("utf-8"))
        models = data.get("data") if isinstance(data, dict) else None
        result["model_count"] = len(models) if isinstance(models, list) else None
    except (ValueError, UnicodeError):
        result["model_count"] = None
    return finish("ok", "网关有响应。")


# ====================================================================== 概览与体检

class _ProcessedBackfill:
    """只缓存文件头分类。每次都枚举文件，及时发现新增、修改与删除。"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.entries: dict[tuple[Path, int, int], bool] = {}


def _count_processed_backfill(repo: Path, cap: int = 20000, *, cache: _ProcessedBackfill | None = None) -> int:
    cache = cache if cache is not None else _ProcessedBackfill()
    with cache.lock:
        entries: dict[tuple[Path, int, int], bool] = {}
        try:
            directory = safe_repo_path(repo, "inbox/processed")
            for scanned, (path, info) in enumerate(iter_markdown_stats(directory), start=1):
                if scanned > cap:
                    break
                key = (path, info.st_mtime_ns, info.st_size)
                known = cache.entries.get(key)
                if known is None:
                    try:
                        with path.open("rb") as handle:
                            head = handle.read(1024)
                    except OSError:
                        continue
                    known = bool(_BACKFILL_KIND.search(head.decode("utf-8", "ignore")))
                entries[key] = known
        except (UnsafePathError, OSError):
            pass
        cache.entries = entries
        return sum(entries.values())


def _dream_duration(row: dict[str, Any]) -> int | None:
    """由起止时间算出耗时（秒）；未结束或时间不可解析时返回 None。"""
    try:
        started = datetime.fromisoformat(str(row.get("started_at")))
        finished = datetime.fromisoformat(str(row.get("finished_at")))
    except (TypeError, ValueError):
        return None
    return max(0, int((finished - started).total_seconds()))


@contextmanager
def _overview_db(cfg: AppConfig) -> Iterator[sqlite3.Connection]:
    """只读现有索引。空仓在内存中提供概览需要的空表，不创建仓或 SQLite 侧车。"""
    path = cfg.db_path.resolve()
    uri = ":memory:"
    if path.is_file():
        wal = path.with_name(path.name + "-wal")
        shm = path.with_name(path.name + "-shm")
        uri = path.as_uri() + "?mode=ro"
        if not (wal.is_file() and shm.is_file()):
            uri += "&immutable=1"
    with closing(sqlite3.connect(uri, uri=True, timeout=5)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("BEGIN")
        # 首次启动时也可能只有黑匣子表，不能由体检入口触发索引迁移。
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='documents'").fetchone():
            conn.execute("CREATE TEMP TABLE documents(id, rel_path, file_mtime_ns, file_size, bucket, status, "
                         "title, summary, body, project, created_at, updated_at, content_sha256)")
            conn.execute("CREATE TEMP TABLE harvest_cursors(source_agent, updated_at)")
            conn.execute("CREATE TEMP TABLE dream_runs(started_at)")
            conn.execute("CREATE TEMP TABLE document_embeddings(doc_id, model_name, dim, vector_blob, content_sha256)")
            conn.execute("CREATE TEMP TABLE embedding_cache_profile(singleton, model_key, dim)")
        yield conn


def _overview_index(conn: sqlite3.Connection, repo: Path) -> dict[str, int]:
    """复用索引差量扫描。仅在有变更时投影概览所需列，避免复制全文索引和向量。"""
    from personal_memory.index.indexer import _scan

    scanned, indexed, parsed, missing = _scan(conn, repo, full_verify=False, rebuild=False)
    if not parsed and not missing:
        return dict(scanned=scanned, upserted=0, unchanged=indexed, deleted=0, total=indexed)
    # 先构建临时表，最后才遮盖原表，失败时仍可查询原有快照。
    conn.execute("""CREATE TEMP TABLE preview AS
        SELECT id, rel_path, file_mtime_ns, bucket, status, title, summary,
               CASE WHEN bucket IN ('core','projects') THEN body ELSE '' END AS body,
               project, created_at, updated_at, content_sha256
        FROM documents WHERE rel_path NOT IN (SELECT value FROM json_each(?))""",
        (json.dumps(list(parsed.keys() | missing)),))
    conn.execute("CREATE UNIQUE INDEX temp.preview_id ON preview(id)")
    for rel, item in parsed.items():
        doc = item.doc
        conn.execute("""INSERT OR REPLACE INTO preview SELECT ?,?,?,?,?,?,?,?,?,?,?,?
            WHERE NOT EXISTS (SELECT 1 FROM preview WHERE id=? AND (file_mtime_ns, rel_path) > (?,?))""",
            (doc.id, rel, item.mtime, doc.bucket, doc.status, doc.title, make_summary(doc.body),
             doc.body if doc.bucket in ("core", "projects") else "", doc.project, doc.created_at, doc.updated_at,
             item.digest, doc.id, item.mtime, rel))
    total, retained, unchanged = conn.execute("""SELECT COUNT(*), COUNT(d.id),
        COUNT(CASE WHEN d.rel_path=p.rel_path AND d.content_sha256=p.content_sha256 THEN 1 END)
        FROM preview p LEFT JOIN documents d ON d.id=p.id""").fetchone()
    conn.execute("DROP TABLE IF EXISTS temp.documents")
    conn.execute("CREATE TEMP VIEW documents AS SELECT * FROM preview")
    return dict(scanned=scanned, upserted=total - unchanged, unchanged=unchanged,
                deleted=indexed - retained, total=total)


def build_overview(
    cfg: AppConfig, *, gateway: dict[str, Any] | None = None, backfill_cache: _ProcessedBackfill | None = None,
) -> dict[str, Any]:
    """汇总状态卡、四端收割游标、做梦历史、核心档案摘要与活跃项目。"""
    repo = cfg.memory_repo.resolve()
    overview: dict[str, Any] = {"generated_at": now_iso(), "index": None, "index_error": None}
    overview["telemetry_health"] = telemetry_health(cfg)
    overview["wechat_sync_health"] = read_wechat_sync_health(cfg)
    remaining = sum(1 for _ in iter_markdown_stats(repo / "inbox/backfill", recursive=False))
    processed = _count_processed_backfill(repo, cache=backfill_cache)
    total_backfill = remaining + processed
    overview["proposals_error"] = None
    try:
        # glob 对非目录也可能返回空列表，不能据此判断已清零。
        directory = safe_repo_path(repo, "proposals")
        if directory.exists() and not directory.is_dir():
            raise NotADirectoryError
        pending_count = len(list_pending_proposals(repo))
    except (OSError, ValueError):
        pending_count = None
        overview["proposals_error"] = "待审提案暂时无法读取，数量未知，请稍后重试。"
    with _overview_db(cfg) as conn:
        try:
            overview["index"] = _overview_index(conn, repo)
        except (sqlite3.Error, OSError, ValueError):
            overview["index_error"] = "索引暂时无法刷新，以下数字可能不是最新，请稍后重试。"

        def count(where: str) -> int:
            return int(conn.execute(f"SELECT COUNT(*) FROM documents WHERE {where}").fetchone()[0])

        harvest = [
            {"source_agent": row[0], "last_time": row[1], "files": int(row[2])}
            for row in conn.execute(
                "SELECT source_agent, MAX(updated_at), COUNT(*) FROM harvest_cursors "
                "GROUP BY source_agent ORDER BY MAX(updated_at) DESC"
            )
        ]
        _run_keys = (
            "run_id", "started_at", "finished_at", "status", "inbox_consumed", "docs_created",
            "docs_updated", "docs_archived", "proposals_count", "tokens_used", "error_message",
            "task_type", "stage", "status_code", "window_start", "window_end", "wait_seconds",
            "estimated_tokens", "settled_tokens", "usage_unknown",
        )
        runs = []
        for row in conn.execute("SELECT * FROM dream_runs ORDER BY started_at DESC, rowid DESC LIMIT 8"):
            run = {key: row[key] for key in _run_keys if key in row.keys()}
            run["duration_seconds"] = _dream_duration(run)
            runs.append(run)
        core = [
            {"id": row[0], "file": Path(row[1]).name, "title": row[2], "summary": _public_summary(row[5], row[3], 140),
             "updated_at": row[4], "chars": len(row[5].strip())}
            for row in conn.execute(
                "SELECT id, rel_path, title, summary, updated_at, body FROM documents "
                "WHERE bucket = 'core' AND status = 'active' ORDER BY rel_path"
            ) if _can_display_path(cfg, row[1])
        ]
        projects = [
            {"id": row[0], "title": row[1], "project": row[2], "summary": _public_summary(row[5], row[3], 110),
             "updated_at": row[4]}
            for row in conn.execute(
                "SELECT id, title, project, summary, updated_at, body, rel_path FROM documents "
                "WHERE bucket = 'projects' AND status = 'active' ORDER BY updated_at DESC LIMIT 12"
            ) if _can_display_path(cfg, row[6])
        ]
        overview["counts"] = {
            "active": count("bucket IN ('projects', 'episodic', 'daily') AND status = 'active'"),
            "archive": count("bucket = 'archive'"),
            "inbox_pending": count("bucket = 'inbox' AND status = 'active'"),
            "backfill": remaining,
            "pending_proposals": pending_count,
        }
        overview["project_total"] = count("bucket = 'projects' AND status = 'active'")
        overview["embedding"] = get_embedding_stats(conn, cfg)
        first_day, last_day = conn.execute(
            "SELECT MIN(substr(created_at, 1, 10)), MAX(substr(created_at, 1, 10)) FROM documents "
            "WHERE bucket = 'daily' OR (bucket = 'archive' AND id GLOB 'daily_*')"
        ).fetchone()
    overview.update(
        daily_range={"first": first_day, "last": last_day},
        backfill={
            "remaining": remaining, "processed": processed,
            "done_ratio": round(processed / total_backfill, 3) if total_backfill else None,
        },
        harvest=harvest,
        dream_runs=runs,
        gateway=gateway if gateway is not None else {"state": "disabled", "message": "已关闭网关探测。"},
        core=core,
        projects=projects,
    )
    return overview


# ====================================================================== 提案与晨报

def load_proposals(repo: Path) -> list[dict[str, Any]]:
    """列出待审提案，并附上正文字数及整篇替换是否已经过期。"""
    safe_repo_path(repo, "proposals")
    proposals = list_pending_proposals(repo)
    # 每次查询最多读取每个目标一次：保存正文字数、指纹及不可替换原因。
    core_state: dict[str, tuple[int, str, str]] = {}
    not_regular = (0, "", "核心档案不是普通文件，无法整篇替换。")
    for entry in proposals:
        filename = entry["target_file"]
        if filename in CORE_FILES and filename not in core_state:
            rel = f"core/{filename}"
            try:
                path = safe_repo_path(repo, rel)
                if S_ISREG(path.stat().st_mode):
                    doc, _ = parse_markdown_file(path, rel, "core")
                    body = doc.body.strip()
                    body_hash = "" if doc.extra_meta.get("frontmatter_error") else sha256_text(body)
                    core_state[filename] = (len(body), body_hash, "")
                else:
                    core_state[filename] = not_regular
            except (FileNotFoundError, NotADirectoryError):
                core_state[filename] = (0, "", "核心档案已不存在，无法整篇替换。")
            except IsADirectoryError:
                core_state[filename] = not_regular
            except UnsafePathError:
                core_state[filename] = (0, "", "核心档案路径无效，无法整篇替换。")
            except (OSError, UnicodeError):
                core_state[filename] = (0, "", "")
        chars, body_hash, unavailable_reason = core_state.get(filename, (0, "", ""))
        stale_reason = ""
        if entry["mode"] == "rewrite":
            stale_reason = unavailable_reason
            source_hash = entry.get("source_body_hash")
            if not stale_reason and source_hash and body_hash and source_hash != body_hash:
                stale_reason = "核心档案正文已变化，原精简基准已过期，请暂不采纳并重新生成。"
        entry.update(current_chars=chars, suggested_chars=len(entry["suggested_markdown"].strip()),
                     stale=bool(stale_reason), stale_reason=stale_reason)
    return sorted(proposals, key=lambda entry: entry["created_at"], reverse=True)


def resolve_proposal(
    cfg: AppConfig, proposal_id: str, action: str, edited: str = "", *, background: UiServer | None = None,
) -> dict[str, Any]:
    """人工审批一条提案；写操作在跨进程锁内完成，之后同步索引。"""
    if action not in ("approve", "reject"):
        raise RequestError(400, "审批动作仅接受 approve 或 reject。")
    if action == "approve" and edited:
        _reject_secrets(edited, "提案内容")
    repo = cfg.memory_repo.resolve()
    with _write_guard(cfg):
        safe_repo_path(repo, "proposals")
        written: dict[str, bytes | None] = {}
        try:
            with open_db(cfg) as conn, transaction(conn):
                result = resolve_core_proposal(repo, proposal_id, action, edited, written_blobs=written)
        except StaleCoreProposalError as exc:
            raise RequestError(409, str(exc)) from None
        except ValueError:
            raise RequestError(409, "提案无法处理，可能已经审批或内容无效。") from None
        result["message"] = _sync_and_snapshot(cfg, result["message"], written, background=background,
                                               publish=(action == "approve"))
    return result


# ====================================================================== 晨报

_REPORT_DATE = r"\d{4}-\d{2}-\d{2}"
_REPORT_NAME = re.compile(rf"({_REPORT_DATE}(?:_to_{_REPORT_DATE})?)(?:-(weekly|monthly))?-dream-report\.md", re.IGNORECASE)
_REPORT_SUFFIX = {"daily": "-dream-report.md", "weekly": "-weekly-dream-report.md", "monthly": "-monthly-dream-report.md"}
_REPORT_LABEL = {"daily": "晨报", "weekly": "周梦", "monthly": "月梦"}
_REPORT_ORDER = {"daily": 0, "weekly": 1, "monthly": 2}
_REPORT_MAX_BYTES = 2 * 1024 * 1024


def _report_window(key: str, kind: str) -> tuple[str, str]:
    """原有日期键不变；窗口键保留两端，兼容既有前端的 date/kind 路由。"""
    if kind not in _REPORT_SUFFIX or not re.fullmatch(rf"{_REPORT_DATE}(?:_to_{_REPORT_DATE})?", key):
        raise UnsafePathError("报告日期或类型无效。")
    start, _, end = key.partition("_to_")
    end = end or start
    try:
        valid = datetime.fromisoformat(start) <= datetime.fromisoformat(end)
    except ValueError:
        valid = False
    if not valid or ("_to_" in key and kind == "daily"):
        raise UnsafePathError("报告日期或类型无效。")
    return start, end


def list_reports(cfg: AppConfig) -> dict[str, Any]:
    """按日期倒序列出历次晨报的日期、标题与大小（字节）。"""
    directory = cfg.memory_repo / "logs"
    reports: list[dict[str, Any]] = []
    if safe_repo_path(cfg.memory_repo, "logs").is_dir():
        for path in directory.iterdir():
            match = _REPORT_NAME.fullmatch(path.name)
            if not match or path.is_symlink() or not path.is_file():
                continue
            key, kind = match[1].lower(), (match[2] or "daily").lower()
            try:
                start, end = _report_window(key, kind)
                safe_repo_path(cfg.memory_repo, f"logs/{path.name}")
                size = path.stat().st_size
                with path.open("rb") as report:
                    head = redact_text(report.read(4096).decode("utf-8-sig", errors="replace"))[0][:200]
            except (OSError, UnsafePathError):
                continue
            first_line = next((line for line in head.splitlines() if line.strip()), "")
            label = _REPORT_LABEL[kind]
            item = {
                "date": key, "kind": kind, "title": first_line.lstrip("# ").strip() or f"{key} {label}",
                "bytes": size, "rel_path": path.relative_to(cfg.memory_repo).as_posix(),
            }
            if "_to_" in key:
                item.update(window_start=start, window_end=end)
            reports.append(item)
    reports.sort(key=lambda item: (item.get("window_end", item["date"]), _REPORT_ORDER[item["kind"]], item["date"]), reverse=True)
    return {"reports": reports}


def read_report(cfg: AppConfig, date: str, kind: str = "daily") -> dict[str, Any]:
    """读取指定日期和类型的报告，旧链接仍默认打开晨报。"""
    _report_window(date, kind)
    path = safe_repo_path(cfg.memory_repo, f"logs/{date}{_REPORT_SUFFIX[kind]}")
    if not path.is_file():
        raise FileNotFoundError("该日期没有晨报。")
    with path.open("rb") as report:
        raw = report.read(_REPORT_MAX_BYTES + 1)
    truncated = len(raw) > _REPORT_MAX_BYTES
    decoder = codecs.getincrementaldecoder("utf-8-sig")()
    content = decoder.decode(raw[:_REPORT_MAX_BYTES], final=not truncated)
    return {"date": date, "kind": kind, "content": normalize_lf(content), "truncated": truncated}


# ====================================================================== 记忆读取

def _hit_count(cfg: AppConfig, doc_id: str) -> int:
    try:
        with open_db(cfg) as conn:
            row = conn.execute("SELECT hit_count FROM access_stats WHERE doc_id = ?", (doc_id,)).fetchone()
    except sqlite3.Error:
        return 0
    return int(row[0]) if row is not None else 0


def _doc_payload(doc: MemoryDocument, hit_count: int) -> dict[str, Any]:
    """详情载荷；四个轻操作的能力位由所在区域决定，core/ 与 Frontmatter 损坏的文档一律只读。"""
    archived = doc.bucket == "archive"
    locked = doc.bucket == "core" or bool(doc.extra_meta.get("frontmatter_error"))
    return {
        "id": doc.id,
        "rel_path": doc.rel_path,
        "bucket": doc.bucket,
        "title": doc.title,
        "body": doc.body,
        "tier": doc.tier,
        "status": doc.status,
        "pinned": bool(doc.pinned),
        "project": doc.project,
        "source_agent": doc.source_agent,
        "tags": list(doc.tags),
        "created_at": doc.created_at,
        "updated_at": doc.updated_at,
        "valid_until": doc.valid_until,
        "is_expired": is_expired(doc.valid_until),
        "salience": round(doc.salience, 3),
        "hit_count": hit_count,
        "frontmatter_error": bool(doc.extra_meta.get("frontmatter_error")),
        "can_pin": not locked and not archived,
        "can_supersede": not locked and not archived and doc.status == "active",
        "can_correct": not locked and doc.bucket in ("projects", "episodic") and doc.status == "active",
        "can_archive": not locked and not archived,
        "can_reactivate": archived,
    }


def _sync_best_effort(cfg: AppConfig, *, what: str) -> str | None:
    """尽力同步索引；失败时返回提示并沿用现有索引（索引只是可重建的派生缓存）。

    典型场景：数据仓里有目录经链接指向仓外，索引扫描无法给出相对路径。
    这类情况不应让整个页面打不开。
    """
    try:
        sync_index(cfg)
    except (sqlite3.Error, OSError, ValueError):
        return f"{what}暂时无法刷新索引，以下内容可能不是最新，请稍后重试。"
    return None


def _resolve_rel(cfg: AppConfig, ref: str) -> str:
    """把文档 ID 或仓内相对路径解析为仓内相对路径；ID 形式先经索引查找。"""
    ref = str(ref).strip()
    if not ref:
        raise FileNotFoundError("未指定记忆。")
    if "/" in ref:
        readable_repo_path(cfg.memory_repo, ref)
        return ref
    _sync_best_effort(cfg, what="读取记忆时")
    with open_db(cfg) as conn:
        row = get_document_row(conn, ref)
    if row is None:
        raise FileNotFoundError("未找到这条记忆，可能尚未建立索引。")
    rel_path = str(row["rel_path"])
    readable_repo_path(cfg.memory_repo, rel_path)
    return rel_path


def _load_doc(cfg: AppConfig, ref: str) -> MemoryDocument:
    """从磁盘真相源读取文档；只读不改写、不记访问统计。"""
    rel = _resolve_rel(cfg, ref)
    path = readable_repo_path(cfg.memory_repo, rel)
    if not path.is_file():
        raise FileNotFoundError("这条记忆的文件已不存在。")
    bucket = infer_bucket(rel) or "inbox"
    doc, _ = parse_markdown_file(path, rel, bucket)
    return doc


def _load_detail(cfg: AppConfig, ref: str) -> MemoryDocument:
    """命中时仅核验目标原件；索引缺失、文件移动或身份变化时再重新定位。"""
    ref = ref.strip()
    if not ref:
        raise FileNotFoundError("未指定记忆。")
    by_path = "/" in ref
    if by_path:
        readable_repo_path(cfg.memory_repo, ref)
    with open_db(cfg) as conn:
        for retry in (False, True):
            if retry:
                _sync_best_effort(cfg, what="读取记忆时")
            if by_path:
                row = conn.execute("SELECT * FROM documents WHERE rel_path = ?", (ref,)).fetchone()
            else:
                row = get_document_row(conn, ref)
            if row is None:
                continue
            rel = row["rel_path"]
            path = readable_repo_path(cfg.memory_repo, rel)
            try:
                item = _read_stable_document(path, rel, infer_bucket(rel) or "inbox")
            except FileNotFoundError:
                continue
            if item.doc.id != row["id"]:
                continue
            if item.digest != row["content_sha256"] or item.mtime != row["file_mtime_ns"]:
                with transaction(conn):
                    if not _still_current(cfg.memory_repo, {rel: item}, set()):
                        continue
                    upsert_document(conn, item.doc, item.digest, item.mtime)
            return item.doc
    if by_path:
        # 未进索引的回溯碎片仍可按受限路径只读预览。
        return _load_doc(cfg, ref)
    raise FileNotFoundError("未找到这条记忆，可能已经移动。")


def read_doc(cfg: AppConfig, ref: str) -> dict[str, Any]:
    """读取单条记忆的完整正文与元信息。"""
    doc = _load_detail(cfg, ref)
    with open_db(cfg) as conn, transaction(conn, immediate=False):
        stat = conn.execute("SELECT hit_count FROM access_stats WHERE doc_id = ?", (doc.id,)).fetchone()
        payload = _doc_payload(doc, int(stat[0]) if stat else 0)
        existing = _relation_rows(cfg, conn, doc=doc)
        payload["relations"] = _doc_relations(cfg, conn, doc, existing)
        payload["links"] = {group: [row for row in rows if row["id"] in existing]
                            for group, rows in get_document_links(conn, doc.id).items()}
    return {"doc": payload}


def _list_item(
    item: Any, *, tags: list[str], pinned: Any, updated_at: Any, snippet: Any, score: Any, hit_count: Any,
) -> dict[str, Any]:
    """统一列表项；检索命中与 SQL 行都先归一化再输出。"""
    deadline = item["valid_until"] or ""
    return {
        "id": item["id"], "rel_path": item["rel_path"], "bucket": item["bucket"], "title": item["title"],
        "snippet": snippet, "tier": item["tier"], "status": item["status"], "project": item["project"],
        "tags": list(tags), "pinned": bool(pinned), "updated_at": updated_at, "hit_count": hit_count, "score": score,
        "valid_until": deadline, "is_expired": is_expired(deadline),
    }


def _can_display_path(cfg: AppConfig, rel_path: str) -> bool:
    """派生索引中的旧路径也必须通过当前的仓内检查。"""
    try:
        return readable_repo_path(cfg.memory_repo, rel_path).is_file()
    except (UnsafePathError, OSError, RuntimeError):
        return False


_RELATION_COLUMNS = ("id, title, rel_path, bucket, status, project, created_at, updated_at, "
                     "valid_until, supersedes_json, related_ids_json")


def _relation_rows(
    cfg: AppConfig, conn: sqlite3.Connection, *, project: str = "", doc: MemoryDocument | None = None,
) -> dict[str, sqlite3.Row]:
    """在索引内选定邻居或项目，再校验路径。旧卡的反向指针可能没有对应的边。"""
    where, params = "", ()
    if doc is not None:
        pointer = doc.extra_meta.get("superseded_by")
        where = """WHERE id IN (
            SELECT dst_id FROM document_links WHERE src_id = ?
            UNION ALL SELECT src_id FROM document_links WHERE dst_id = ?
            UNION ALL SELECT ?
        )"""
        params = (doc.id, doc.id, pointer if isinstance(pointer, str) else None)
    elif project:
        where, params = "WHERE project = ?", (project,)
    rows = conn.execute(
        f"SELECT {_RELATION_COLUMNS} FROM documents {where} ORDER BY julianday(updated_at) DESC, id", params,
    )
    return {row["id"]: row for row in rows if _can_display_path(cfg, row["rel_path"])}


def _relation_card(row: sqlite3.Row, now: datetime) -> dict[str, Any]:
    card = {key: row[key] for key in ("id", "title", "rel_path", "bucket", "status", "project")}
    deadline = row["valid_until"] or ""
    return {**card, "date": row["created_at"][:10], "valid_until": deadline, "is_expired": is_expired(deadline, now)}


def _doc_relations(
    cfg: AppConfig, conn: sqlite3.Connection, doc: MemoryDocument, rows: dict[str, sqlite3.Row],
) -> dict[str, list[dict[str, Any]]]:
    now = datetime.now(CHINA_TZ)
    outgoing = list(dict.fromkeys(ref for ref in doc.supersedes if ref in rows and ref != doc.id))
    incoming = [ref for ref, row in rows.items() if ref != doc.id and doc.id in json.loads(row["supersedes_json"])]
    # 兼容已写入反向指针的旧卡，同时始终从新卡反查。
    pointer = doc.extra_meta.get("superseded_by")
    if isinstance(pointer, str) and pointer in rows and pointer != doc.id and pointer not in incoming:
        incoming.append(pointer)
    excluded = {doc.id, *outgoing, *incoming}
    related = dict.fromkeys(ref for ref in doc.related_ids if ref in rows and ref not in excluded)
    if len(related) < 6:
        for ref, row in rows.items():
            if ref not in excluded and doc.id in json.loads(row["related_ids_json"]):
                related.setdefault(ref, None)
                if len(related) == 6:
                    break
    cards = [_relation_card(rows[ref], now) for ref in list(related)[:6]]
    if doc.project and len(cards) < 6:
        cutoff = (now.date() - timedelta(days=30)).isoformat()
        candidates = conn.execute(f"""
            SELECT {_RELATION_COLUMNS} FROM documents
            WHERE project = ? AND status = 'active' AND bucket IN ('episodic', 'projects')
              AND updated_at >= ? AND id NOT IN (SELECT value FROM json_each(?))
            ORDER BY julianday(updated_at) DESC, id LIMIT 12
        """, (doc.project, cutoff, json.dumps([*excluded, *related])))
        for row in candidates:
            if not is_expired(row["valid_until"], now) and (row["id"] in rows or _can_display_path(cfg, row["rel_path"])):
                cards.append(_relation_card(row, now))
                if len(cards) == 6:
                    break
    return {
        "supersedes": [_relation_card(rows[ref], now) for ref in outgoing],
        "superseded_by": [_relation_card(rows[ref], now) for ref in incoming],
        "related": cards,
    }


def read_relations(cfg: AppConfig, project: str = "") -> dict[str, Any]:
    """读取项目脉络或全库演变链，边的起点为声明关系的记忆。"""
    index_error = _sync_best_effort(cfg, what="读取脉络时")
    now = datetime.now(CHINA_TZ)
    with open_db(cfg) as conn, transaction(conn, immediate=False):
        project = resolve_project_filter(conn, project)
        rows = _relation_rows(cfg, conn, project=project)
        # 项目选择器保留其他项目名，不为下拉列表逐篇读取外部项目路径。
        names = conn.execute("SELECT DISTINCT project FROM documents WHERE project <> ''")
        projects = sorted((row[0] for row in names), key=str.casefold)
        supersedes, related = [], []
        for ref, row in rows.items():
            for kind, field, edges in (("supersedes", "supersedes_json", supersedes),
                                       ("related", "related_ids_json", related)):
                for target in dict.fromkeys(json.loads(row[field])):
                    if target in rows and target != ref:
                        edges.append({"source": ref, "target": target, "type": kind})
        evolved = {edge[key] for edge in supersedes for key in ("source", "target")}
        if not project:
            related = [edge for edge in related if edge["source"] in evolved or edge["target"] in evolved]
        edges = [*supersedes, *related]
        included = rows.keys() if project else {edge[key] for edge in edges for key in ("source", "target")}
        summaries = {
            row["id"]: _public_summary(row["body"], row["summary"], 180)
            for row in conn.execute(
                "SELECT id, body, summary FROM documents WHERE id IN (SELECT value FROM json_each(?))",
                (json.dumps(list(included)),),
            )
        }
    nodes = [{**_relation_card(row, now), "summary": summaries[ref]} for ref, row in rows.items() if ref in included]
    return {"project": project, "projects": projects, "nodes": nodes, "edges": edges, "index_error": index_error}


def search_docs(cfg: AppConfig, query: str, category: str = "all", project: str = "") -> dict[str, Any]:
    """实时检索或按分类浏览；冷库单独用 only_archive 召回。"""
    category = category if category in _CATEGORY_SCOPES else "all"
    query = redact_text((query or "").strip())[0][:_MAX_QUERY_CHARS]
    project = normalize_project_name(project or "")
    index_error: str | None = None
    items: list[dict[str, Any]] = []
    if not query:
        index_error = _sync_best_effort(cfg, what="浏览记忆时")
    if query:
        hits = search_memories(
            cfg, query, top_k=_MAX_LIST_ITEMS, only_archive=(category == "archive"),
            bucket=category if category != "all" else "", project=project, exact_project=True,
        )
        with open_db(cfg) as conn:
            marks = {
                row["id"]: row
                for row in conn.execute(
                    "SELECT id, pinned, updated_at, body FROM documents WHERE id IN (%s)" % ",".join("?" * len(hits)),
                    [hit.id for hit in hits],
                )
            } if hits else {}
        for hit in hits:
            row = marks.get(hit.id)
            if row is None or not _can_display_path(cfg, hit.rel_path):
                continue
            pinned, updated_at = row["pinned"], row["updated_at"]
            items.append(_list_item(
                {"id": hit.id, "rel_path": hit.rel_path, "bucket": hit.bucket, "title": hit.title,
                 "tier": hit.tier, "status": hit.status, "project": hit.project, "valid_until": hit.valid_until},
                tags=list(hit.tags), pinned=pinned, updated_at=updated_at,
                snippet=_public_summary(row["body"], hit.snippet, 200, getattr(hit, "match_offset", 0)),
                score=round(hit.score, 5), hit_count=hit.hit_count,
            ))
        record_project_search_hits(cfg, (row["id"] for row in items if row["bucket"] == "projects"))
        return {"query": query, "category": category, "items": items, "limit": _MAX_LIST_ITEMS}

    # 无关键词：按分类浏览。分类只取固定键，SQL 片段来自下方白名单。
    scope = _CATEGORY_SCOPES[category]
    sql = f"SELECT {_LIST_COLUMNS} {_LIST_FROM} WHERE {scope}"
    params: list[Any] = []
    with open_db(cfg) as conn, transaction(conn, immediate=False):
        if project:
            selected = resolve_project_filter(conn, project, active_cards_only=(category == "projects"))
            cards = resolve_project_filter(conn, project, active_cards_only=True) if category == "all" else selected
            if cards == selected:
                sql += " AND d.project = ?"
                params.append(selected)
            else:
                sql += " AND d.project = CASE WHEN d.bucket = 'projects' AND d.status = 'active' THEN ? ELSE ? END"
                params.extend((cards, selected))
        sql += " ORDER BY (d.status = 'active') DESC, d.pinned DESC, d.updated_at DESC LIMIT ?"
        params.append(_MAX_LIST_ITEMS)
        for row in conn.execute(sql, params):
            if not _can_display_path(cfg, row["rel_path"]):
                continue
            items.append(_list_item(
                dict(row), tags=json.loads(row["tags_json"]), pinned=row["pinned"], updated_at=row["updated_at"],
                snippet=_public_summary(row["body"], row["summary"], 200), score=None, hit_count=row["hit_count"],
            ))
    return {"query": "", "category": category, "items": items, "limit": _MAX_LIST_ITEMS, "index_error": index_error}


# ====================================================================== 轻操作（仅限非 core/ 文档）

def _mutable_doc(cfg: AppConfig, ref: str, capability: str) -> tuple[MemoryDocument, Path]:
    """读取可修改的文档；core/、Frontmatter 损坏或越界的文档一律拒绝。"""
    doc = _load_doc(cfg, ref)
    path = readable_repo_path(cfg.memory_repo, doc.rel_path)
    _validate_mutable(doc, capability)
    return doc, path


def _validate_mutable(doc: MemoryDocument, capability: str) -> None:
    if doc.bucket == "core":
        raise RequestError(403, "核心档案只能通过提案审批或专门的编辑页修改。")
    if doc.extra_meta.get("frontmatter_error"):
        raise RequestError(409, "这条记忆的元信息已损坏，请先在数据仓里修复。")
    _reject_secrets(serialize_document(doc), "记忆档案")
    _reject_secrets(doc.rel_path, "记忆路径")
    if not _doc_payload(doc, 0)[f"can_{capability}"]:
        raise RequestError(409, "这条记忆当前不支持该操作。")


def correct_doc(cfg: AppConfig, doc_id: str, data: dict[str, Any], *, background: UiServer) -> dict[str, Any]:
    """更正活跃项目卡或情景卡。索引随更正事务更新，后台只接收已冻结的版本。"""
    content, reason, deadline = data.get("content"), data.get("reason", ""), data.get("valid_until")
    title = data.get("title", data.get("replacement_title", ""))
    if not isinstance(title, str):
        raise RequestError(400, "新标题必须是字符串。")
    _reject_secrets(title, "新标题")
    if not isinstance(content, str) or not content.strip():
        raise RequestError(400, "新正文必须是非空字符串。")
    if not isinstance(reason, str):
        raise RequestError(400, "更正原因必须是字符串。")
    if "valid_until" in data:
        if not isinstance(deadline, str):
            raise RequestError(400, "有效期必须是字符串。")
        try:
            validate_valid_until(deadline)
        except ValueError:
            raise RequestError(400, "有效期请填写有效日期或 ISO 时间戳，留空表示长期有效。") from None
    _reject_secrets(content, "新正文")
    _reject_secrets(reason, "更正原因")
    repo = cfg.memory_repo
    use_git = (repo / ".git").exists()

    def check_source(doc: MemoryDocument, before: bytes) -> None:
        if doc.id != doc_id:
            raise RequestError(404, "没有找到指定 ID 的记忆。")
        readable_repo_path(repo, doc.rel_path)
        _validate_mutable(doc, "correct")
        if use_git:
            try:
                status = git_worktree_status(repo).get(doc.rel_path)
            except (CalledProcessError, OSError):
                raise RequestError(503, "暂时无法确认原件有无未提交的修改，请稍后再试。") from None
            if status and not (status in (" M", "??") and background.is_pending_version(doc.rel_path, before)):
                raise RequestError(409, "这条记忆有未提交的修改，请先处理草稿再更正。")

    message = "已更正并更新索引。"
    written: dict[str, bytes | None] = {}
    with _write_guard(cfg):
        try:
            result = correct_locked(cfg, doc_id, "supersede", title, content.strip(), reason, "web", deadline,
                                    check_source=check_source, written_blobs=written)
        except CorrectionError as exc:
            raise RequestError(409, str(exc)) from None
        if use_git:
            background.queue_snapshot(message, written, publish=False)
        # Git 仍在后台合并，开场同步独立于 Git，以便当次就能报告失败。
        snapshot = refresh_correction_snapshot(cfg)
        message = snapshot.pop("message", message)
    rel = result["replacement_rel_path"]
    refresh = refresh_after_write(cfg, result["replacement_id"])
    message += {"queued": "语义索引正在后台更新。", "ready": "语义索引已更新。",
                "deferred": "语义索引待常规同步。", "skipped": "未自动更新语义索引。"}.get(
                    refresh.get("embedding_status"), "")
    return {"doc_id": result["replacement_id"], "old_id": result["id"], "bucket": infer_bucket(rel),
            "rel_path": rel, "message": message, **snapshot, **refresh}


def _save_and_sync(
    cfg: AppConfig, doc: MemoryDocument, path: Path, message: str, background: UiServer | None,
) -> dict[str, Any]:
    """原子写盘、同步索引并登记快照，返回最新详情。"""
    written = atomic_write_text(path, serialize_document(doc))
    message = _sync_and_snapshot(cfg, message, {doc.rel_path: written}, background=background)
    return {"ok": True, "doc": _doc_payload(doc, _hit_count(cfg, doc.id)), "message": message}


def toggle_pin(cfg: AppConfig, ref: str, *, background: UiServer | None = None) -> dict[str, Any]:
    """切换置顶；置顶后做梦衰减永不沉降。"""
    with _write_guard(cfg):
        doc, path = _mutable_doc(cfg, ref, "pin")
        doc.pinned = not doc.pinned
        doc.updated_at = now_iso()
        message = "已置顶，这条记忆不会再被遗忘。" if doc.pinned else "已取消置顶。"
        return _save_and_sync(cfg, doc, path, message, background)


def mark_superseded(cfg: AppConfig, ref: str, *, background: UiServer | None = None) -> dict[str, Any]:
    """标记过时：文件原地保留，状态改为 superseded，不再参与正常召回。"""
    with _write_guard(cfg):
        doc, path = _mutable_doc(cfg, ref, "supersede")
        doc.status = "superseded"
        doc.updated_at = now_iso()
        return _save_and_sync(cfg, doc, path, "已标记过时，文件仍在原位。", background)


def _available_path(path: Path) -> Path:
    """同名已存在时寻找空闲文件名，绝不覆盖已有记忆。"""
    candidate, index = path, 1
    while candidate.exists() or candidate.is_symlink():
        candidate = path.with_name(f"{path.stem}-{index}{path.suffix}")
        index += 1
    return candidate


def archive_doc(cfg: AppConfig, ref: str, *, background: UiServer | None = None) -> dict[str, Any]:
    """移入冷库：原子迁到 archive/YYYY-MM/，设为 cold + archived；写完新位置才删原件。"""
    with _write_guard(cfg):
        doc, path = _mutable_doc(cfg, ref, "archive")
        month = datetime.now(CHINA_TZ).strftime("%Y-%m")
        dest = _available_path(safe_repo_path(cfg.memory_repo, f"archive/{month}/{path.name}"))
        dest_rel = dest.relative_to(cfg.memory_repo.resolve()).as_posix()
        old_rel = doc.rel_path
        doc.bucket, doc.rel_path, doc.tier, doc.status = "archive", dest_rel, "cold", "archived"
        doc.pinned = False
        doc.updated_at = now_iso()
        written = atomic_write_text(dest, serialize_document(doc))
        try:
            path.unlink()
        except OSError:
            # 删不掉原件就撤回刚建的副本，避免同一 ID 两份文件。
            dest.unlink(missing_ok=True)
            raise RequestError(500, "原文件无法移除，已取消本次归档。") from None
        message = _sync_and_snapshot(cfg, f"已移入冷库 {dest_rel}。", {old_rel: None, dest_rel: written},
                                     background=background)
    return {"ok": True, "doc": _doc_payload(doc, _hit_count(cfg, doc.id)), "message": message}


def reactivate_doc(cfg: AppConfig, ref: str, *, background: UiServer | None = None) -> dict[str, Any]:
    """从冷库捞回，保留每日日志分类与原有置顶状态。"""
    with _write_guard(cfg):
        doc, _ = _mutable_doc(cfg, ref, "reactivate")
        written: dict[str, bytes | None] = {}
        try:
            revived, _, old_rel = reactivate_archived_doc(cfg.memory_repo, doc, written_blobs=written)
        except (OSError, ValueError) as exc:
            raise RequestError(500, "捞回失败，原归档文件未被改动。") from exc
        message = _sync_and_snapshot(
            cfg, f"已从冷库捞回：{old_rel} → {revived.rel_path}。", written, background=background,
        )
    return {"ok": True, "doc": _doc_payload(revived, _hit_count(cfg, revived.id)), "message": message}


# ====================================================================== 核心档案编辑（仅四份固定文件）

def read_core(cfg: AppConfig, filename: str) -> dict[str, Any]:
    """读取一份核心档案的正文与内容指纹，供编辑页展示与保存前冲突检测。"""
    _require_core_file(filename)
    rel = f"core/{filename}"
    path = safe_repo_path(cfg.memory_repo, rel)
    if not path.is_file():
        raise FileNotFoundError("核心档案不存在，请先初始化数据仓。")
    doc, digest = parse_markdown_file(path, rel, "core")
    body_chars = len(doc.body.strip())
    return {
        "file": filename, "rel_path": rel, "title": doc.title, "body": doc.body, "content_hash": digest,
        "updated_at": doc.updated_at, "frontmatter_error": bool(doc.extra_meta.get("frontmatter_error")),
        "body_chars": body_chars, "bootstrap_limit": CORE_SUMMARY_MAX_CHARS,
        "over_budget": body_chars > CORE_SUMMARY_MAX_CHARS,
    }


def save_core(
    cfg: AppConfig, filename: str, body: str, content_hash: str = "", *, background: UiServer | None = None,
) -> dict[str, Any]:
    """保存核心档案正文：保留 Frontmatter，只刷新 updated_at，原子落盘后同步索引。"""
    _require_core_file(filename)
    if not isinstance(body, str):
        raise RequestError(400, "正文必须是文本。")
    body = normalize_lf(body).strip()
    if not body:
        raise RequestError(400, "正文不能为空。")
    if len(body) > 400_000:
        raise RequestError(413, "正文过长，控制台单次最多保存 40 万字符。")
    _reject_secrets(body, "正文")
    rel = f"core/{filename}"
    with _write_guard(cfg):
        path = safe_repo_path(cfg.memory_repo, rel)
        if not path.is_file():
            raise FileNotFoundError("核心档案不存在，请先初始化数据仓。")
        doc, digest = parse_markdown_file(path, rel, "core")
        if doc.extra_meta.get("frontmatter_error"):
            raise RequestError(409, "这份档案的元信息已损坏，请先在数据仓里修复再编辑。")
        if content_hash and content_hash != digest:
            raise RequestError(409, "这份档案在别处被改过。请先重新载入，再决定是否覆盖。")
        if body == doc.body:
            return {"ok": True, "changed": False, "file": filename, "message": "内容没有变化。"}
        doc.body = body
        doc.updated_at = now_iso()
        serialized = serialize_document(doc)
        _reject_secrets(serialized, "核心档案")
        written = atomic_write_text(path, serialized)
        message = _sync_and_snapshot(cfg, "已保存核心档案。", {rel: written}, background=background, publish=True)
    return {"ok": True, "changed": True, "file": filename, "updated_at": doc.updated_at,
            "content_hash": sha256(written).hexdigest(), "message": message}


# ====================================================================== HTTP 层

def _allowed_hosts(port: int) -> set[str]:
    return {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}


class UiServer(ThreadingHTTPServer):
    """仅回环监听，快照由单个后台线程合并处理。"""

    daemon_threads = True
    allow_reuse_address = True
    _snapshot_delay = 0.3

    def __init__(self, address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler]) -> None:
        self.cfg: AppConfig | None = None
        self.gateway_probe: Callable[[], dict[str, Any]] | None = None
        self.backfill_cache = _ProcessedBackfill()
        self._background = threading.Condition()
        self._snapshot_thread: threading.Thread | None = None
        self._active_writes = 0
        self._closing = False
        self._snapshot_running = False
        self._snapshot_due = 0.0
        self._pending_blobs: dict[str, bytes | None] = {}
        self._pending_count = 0
        self._pending_message = ""
        self._pending_publish = False
        super().__init__(address, handler_cls)

    @contextmanager
    def write_request(self) -> Iterator[None]:
        """关闭时等待已经进入写入流程的请求登记快照。"""
        with self._background:
            if self._closing:
                raise RequestError(503, "控制台正在关闭，请稍后再试。")
            self._active_writes += 1
        try:
            yield
        finally:
            with self._background:
                self._active_writes -= 1
                self._background.notify_all()

    def is_pending_version(self, rel_path: str, before: bytes) -> bool:
        """连续操作时，仅允许接续本控制台尚未完成快照的原样版本。"""
        with self._background:
            return self._pending_blobs.get(rel_path) == before

    def queue_snapshot(self, message: str, blobs: Mapping[str, bytes | None], *, publish: bool) -> None:
        """在写锁内登记已落盘的字节，同一路径以最后一次操作为准。"""
        with self._background:
            self._pending_blobs.update(blobs)
            self._pending_count += 1
            self._pending_message = message
            self._pending_publish |= publish
            self._snapshot_due = time.monotonic() + self._snapshot_delay
            if self._snapshot_thread is None:
                self._snapshot_thread = threading.Thread(target=self._run_snapshots, name="memory-snapshots", daemon=True)
                self._snapshot_thread.start()
            self._background.notify_all()

    def _run_snapshots(self) -> None:
        cfg = self.cfg
        assert cfg is not None
        while True:
            with self._background:
                while self._active_writes or not self._pending_count:
                    if self._closing and not self._active_writes:
                        return
                    self._background.wait()
                delay = self._snapshot_due - time.monotonic()
                if delay > 0:
                    self._background.wait(delay)
                    continue
            try:
                with DreamLock(cfg.memory_repo, purpose="harvest"):
                    with self._background:
                        if self._active_writes or time.monotonic() < self._snapshot_due:
                            continue
                        blobs, publish = self._pending_blobs, self._pending_publish
                        count = self._pending_count
                        message = self._pending_message if count == 1 else f"合并保存 {count} 次操作。"
                        self._pending_blobs = {}
                        self._pending_count = 0
                        self._pending_publish = False
                        self._snapshot_running = True
                    _snapshot_changes(cfg, message, blobs, publish=publish)
            except (DreamLockError, OSError):
                # 锁忙时保留原批次，后续登记仍可合并进来。
                with self._background:
                    self._snapshot_due = max(self._snapshot_due, time.monotonic() + self._snapshot_delay)
            finally:
                # 先退出 DreamLock，再通知可立即开始做梦的调用方。
                with self._background:
                    self._snapshot_running = False
                    self._background.notify_all()

    def flush_background(self, timeout: float | None = 10.0) -> bool:
        """等待在途写入及后台快照结束，超时返回 False。"""
        with self._background:
            return self._background.wait_for(
                lambda: not (self._active_writes or self._pending_count or self._snapshot_running), timeout,
            )

    def server_close(self) -> None:
        with self._background:
            self._closing = True
            self._background.notify_all()
        super().server_close()
        self.flush_background(timeout=None)
        if self._snapshot_thread is not None:
            self._snapshot_thread.join()

    def handle_error(self, request: Any, client_address: Any) -> None:  # noqa: D401
        """只打印受控摘要，不把请求内容或堆栈里的路径回显到终端。"""
        print(f"控制台连接异常（{client_address}）。", file=sys.stderr)


class _UiServerIPv6(UiServer):
    """使用 IPv6 套接字，仍只绑定具体的 ::1 地址。"""

    address_family = socket.AF_INET6


class UiRequestHandler(BaseHTTPRequestHandler):
    """处理静态页面与 /api/* 接口；所有输出统一 JSON + 严格安全头。"""

    server: UiServer
    protocol_version = "HTTP/1.1"
    timeout = 10

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """协议层错误也使用安全响应头，不回显原始请求内容。"""
        self.close_connection = True
        self._error(code, "请求无效或方法不受支持。")

    def log_message(self, fmt: str, *args: Any) -> None:
        """默认不打印访问日志，保持终端安静；按需由调用方重写。"""

    # ---------------------------------------------------------------- 基础输出

    def _security_headers(self) -> None:
        for name, value in _SECURITY_HEADERS:
            self.send_header(name, value)

    def _send_bytes(self, status: int, payload: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        # 每个响应后主动关闭连接，并明确告知，避免浏览器复用已关闭的连接。
        self.send_header("Connection", "close")
        self._security_headers()
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def _send_json(self, status: int, data: Any) -> None:
        body = json.dumps(_safe_output(data), ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._send_json(status, {"ok": False, "error": message})

    def _ok(self, data: dict[str, Any]) -> None:
        self._send_json(200, {"ok": True, **data})

    # ---------------------------------------------------------------- 请求校验

    def _host_allowed(self) -> bool:
        """Host 必须精确指向本服务的回环地址，拦截 DNS 重绑定。"""
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0].lower() not in _allowed_hosts(self.server.server_address[1]):
            return False
        # 不支持代理接入，不采信任何常见的转发信息。
        return not any(name.lower() == "forwarded" or name.lower().startswith("x-forwarded-")
                       for name in self.headers)

    def _origin_allowed(self) -> bool:
        """写请求必须携带唯一的自定义头，并与实际 Host 精确同源。"""
        expected = f"http://{self.headers['Host'].lower()}"
        if self.headers.get_all(_UI_HEADER, []) != ["1"]:
            return False
        origins = self.headers.get_all("Origin", [])
        if len(origins) != 1 or origins[0].lower() != expected:
            return False
        referers = self.headers.get_all("Referer", [])
        if not referers:
            return True
        try:
            parsed = urllib.parse.urlsplit(referers[0])
        except ValueError:
            return False
        return len(referers) == 1 and f"{parsed.scheme}://{parsed.netloc.lower()}" == expected

    def _read_json(self) -> dict[str, Any]:
        """读取 JSON 请求体；超限或格式错误直接受控报错。"""
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or self.headers.get_all("Transfer-Encoding"):
            raise RequestError(400, "请求体长度无效。")
        try:
            length = int(lengths[0])
        except ValueError:
            raise RequestError(400, "请求体长度无效。")
        if length <= 0:
            raise RequestError(400, "请求体不能为空。")
        if length > _MAX_BODY_BYTES:
            raise RequestError(413, "请求体过大。")
        if self.headers.get_content_type() != "application/json":
            raise RequestError(415, "只接受 application/json 请求体。")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeError):
            raise RequestError(400, "请求体不是有效的 JSON。") from None
        if not isinstance(data, dict):
            raise RequestError(400, "请求体必须是 JSON 对象。")
        return data

    # ---------------------------------------------------------------- 路由

    def _serve_static(self, path: str) -> None:
        route = _STATIC_ROUTES.get(path)
        if route is None:
            self._error(404, "页面不存在。")
            return
        name, content_type = route
        target = STATIC_DIR / name
        if not target.is_file():
            self._error(503, "前端资源尚未安装。")
            return
        self._send_bytes(200, target.read_bytes(), content_type)

    def _dispatch_api(self, method: str, path: str, query: dict[str, str]) -> None:
        cfg = self.server.cfg
        if cfg is None:
            self._error(503, "服务尚未配置数据仓。")
            return
        ref = path.removeprefix("/api/")
        if method == "GET":
            if ref == "overview":
                probe = self.server.gateway_probe
                gateway = probe() if probe is not None else {"state": "disabled", "message": "已关闭网关探测。"}
                self._ok({"overview": build_overview(cfg, gateway=gateway, backfill_cache=self.server.backfill_cache)})
            elif ref == "proposals":
                self._ok({"proposals": load_proposals(cfg.memory_repo)})
            elif ref == "reports":
                self._ok(list_reports(cfg))
            elif ref == "report":
                self._ok(read_report(cfg, query.get("date", ""), query.get("kind", "daily")))
            elif ref == "search":
                self._ok(search_docs(cfg, query.get("q", ""), query.get("category", "all"), query.get("project", "")))
            elif ref == "doc":
                self._ok(read_doc(cfg, query.get("id", "")))
            elif detail := re.fullmatch(r"doc/([^/\\]+)", ref):
                self._ok(read_doc(cfg, detail[1]))
            elif ref in ("lineage", "relations"):
                self._ok(read_relations(cfg, query.get("project", "")))
            elif ref.startswith("core/"):
                self._ok(read_core(cfg, ref.removeprefix("core/")))
            else:
                self._error(404, "接口不存在。")
            return
        core_put = method == "PUT" and ref.startswith("core/")
        if method != "POST" and not core_put:
            self._error(405, "不支持的请求方法。")
            return
        data = self._read_json()
        with self.server.write_request():
            if core_put:
                content_hash = data.get("content_hash")
                if not isinstance(content_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", content_hash):
                    raise RequestError(400, "保存需携带当前档案的内容指纹，请重新载入。")
                result = save_core(cfg, ref.removeprefix("core/"), data.get("body", ""), content_hash,
                                   background=self.server)
            else:
                result = self._dispatch_write(cfg, ref, data)
        self._ok(result)

    def _dispatch_write(self, cfg: AppConfig, ref: str, data: dict[str, Any]) -> dict[str, Any]:
        proposal = re.fullmatch(r"proposals/([^/]+)/(approve|reject)", ref)
        if proposal:
            proposal_id, action = proposal.groups()
            content = data.get("content", "")
            if "content" in data and (not isinstance(content, str) or not content.strip()):
                raise RequestError(400, "编辑后的提案内容不能为空。")
            return resolve_proposal(cfg, proposal_id, action, content, background=self.server)
        correction = re.fullmatch(r"doc/([^/\\]+)/correct", ref)
        if correction:
            return correct_doc(cfg, correction[1], data, background=self.server)
        if ref == "doc/pin":
            return toggle_pin(cfg, str(data.get("id", "")), background=self.server)
        if ref == "doc/supersede":
            return mark_superseded(cfg, str(data.get("id", "")), background=self.server)
        if ref == "doc/archive":
            return archive_doc(cfg, str(data.get("id", "")), background=self.server)
        if ref == "doc/reactivate":
            return reactivate_doc(cfg, str(data.get("id", "")), background=self.server)
        if ref == "proposal/decide":
            return resolve_proposal(
                cfg, str(data.get("proposal_id", "")), str(data.get("action", "")), str(data.get("content", "") or ""),
                background=self.server,
            )
        if ref == "core/save":
            return save_core(
                cfg, str(data.get("file", "")), data.get("body", ""), str(data.get("content_hash", "") or ""),
                background=self.server,
            )
        raise RequestError(404, "接口不存在。")

    def _handle(self, method: str) -> None:
        self.close_connection = True
        if not self._host_allowed():
            self._error(403, "请求的 Host 不被允许。")
            return
        if method in ("POST", "PUT", "DELETE", "PATCH") and not self._origin_allowed():
            self._error(403, "写请求必须来自本控制台页面。")
            return
        try:
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.scheme or parsed.netloc or not parsed.path.startswith("/"):
                raise RequestError(400, "请求路径无效。")
            path = urllib.parse.unquote(parsed.path)
            if path.startswith("/api/"):
                self._dispatch_api(method, path, dict(urllib.parse.parse_qsl(parsed.query, max_num_fields=20)))
            elif method in ("GET", "HEAD") and path in _STATIC_ROUTES:
                self._serve_static(path)
            else:
                self._error(404, "页面不存在。")
        except RequestError as exc:
            self._error(exc.status, exc.message)
        except UnsafePathError as exc:
            self._error(400, "路径不在允许访问的范围内。")
        except FileNotFoundError:
            self._error(404, "没有找到这条内容。")
        except (sqlite3.Error, OSError):
            self._error(503, "数据仓暂时无法访问，可能正被其他任务占用。")
        except (ValueError, TypeError, KeyError):
            self._error(400, "请求内容无效。")
        except Exception:
            # 兜底：只记录类型名到终端，不向浏览器回显任何细节。
            print(f"控制台内部错误（{type(sys.exc_info()[1]).__name__}）。", file=sys.stderr)
            self._error(500, "操作未能完整完成，请刷新页面确认状态。")

    def do_GET(self) -> None:
        self._handle("GET")

    def do_HEAD(self) -> None:
        self._handle("HEAD")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_PUT(self) -> None:
        self._handle("PUT")

    def do_DELETE(self) -> None:
        self._handle("DELETE")

    def do_PATCH(self) -> None:
        self._handle("PATCH")


# ====================================================================== 启动入口

def create_ui_server(
    cfg: AppConfig,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    *,
    gateway_probe: Callable[[], dict[str, Any]] | None = None,
) -> UiServer:
    """创建并绑定控制台服务（不进入服务循环），返回可 serve_forever / shutdown 的实例。"""
    bind_host = validate_bind_host(host)
    port = int(port)
    if not 0 <= port <= 65535:
        raise RequestError(400, "监听端口必须在 0 至 65535 之间。")
    server_cls = _UiServerIPv6 if bind_host == "::1" else UiServer
    server = server_cls((bind_host, port), UiRequestHandler)
    server.cfg = cfg
    server.gateway_probe = gateway_probe
    return server


def run_ui_server(
    cfg: AppConfig,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    open_browser: bool = True,
) -> int:
    """启动本机记忆工作台，阻塞到用户关闭（Ctrl+C）；返回进程退出码。

    非 127.0.0.1 的回环地址需要浏览器访问对应的回环主机；仅回环监听，拒绝 0.0.0.0。
    """
    try:
        server = create_ui_server(cfg, host, port, gateway_probe=lambda: probe_gateway_health(cfg.dream.base_url))
    except RequestError as exc:
        print(f"无法启动控制台：{exc.message}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"无法启动控制台：端口 {port} 可能已被占用（{type(exc).__name__}）。", file=sys.stderr)
        return 2
    bind_host, actual_port = server.server_address[:2]
    shown_host = f"[{bind_host}]" if ":" in bind_host else bind_host
    url = f"http://{shown_host}:{actual_port}/"
    print(f"个人记忆工作台已开启：{url}（按 Ctrl+C 关闭，不常驻）")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            print("无法自动打开浏览器，请手动访问上面的地址。", file=sys.stderr)
    try:
        server.serve_forever(poll_interval=0.4)
    except KeyboardInterrupt:
        print("\n控制台已关闭。")
    finally:
        server.server_close()
    return 0
