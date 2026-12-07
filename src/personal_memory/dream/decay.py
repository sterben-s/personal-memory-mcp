"""纯数学记忆衰减与冷层沉降。"""

from __future__ import annotations

import logging
import math
import sqlite3
from collections.abc import Collection
from datetime import datetime
from pathlib import Path
from typing import Any

from personal_memory.config import AppConfig
from personal_memory.index import open_db, sync_index, transaction, upsert_document
from personal_memory.models import CHINA_TZ, is_expired
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file, serialize_document, sha256_text
from personal_memory.storage.repo import iter_indexable_files

__all__ = ["run_decay"]

_DECAY_BUCKETS = ("episodic", "daily", "projects")
_LOG = logging.getLogger(__name__)


def _local_time(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(CHINA_TZ)
    return now.replace(tzinfo=CHINA_TZ) if now.tzinfo is None else now.astimezone(CHINA_TZ)


def _repo_path(repo: Path, rel_path: str) -> Path:
    """拒绝越界路径以及指向其他目录的符号链接。"""
    root = repo.resolve()
    relative = Path(rel_path)
    path = root / relative
    if relative.anchor or ".." in relative.parts or path.resolve() != path:
        raise OSError("做梦数据仓路径越界或指向链接。")
    return path


def _available_path(path: Path, reserved: set[Path] | None = None) -> Path:
    """发生同名冲突时寻找空闲文件名，避免覆盖已有记忆。"""
    occupied = reserved if reserved is not None else set()
    candidate = path
    index = 1
    while candidate in occupied or candidate.exists() or candidate.is_symlink():
        candidate = path.with_name(f"{path.stem}-{index}{path.suffix}")
        index += 1
    return candidate


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return _local_time(datetime.fromisoformat(value))
    except (ValueError, OverflowError):
        return None


def _scores_for_preview(cfg: AppConfig) -> dict[str, tuple[int, str | None]]:
    """读取现有统计，不初始化数据库或启用写连接。"""
    if not cfg.db_path.is_file():
        return {}
    wal = cfg.db_path.with_name(f"{cfg.db_path.name}-wal")
    try:
        wal_has_frames = wal.stat().st_size > 32
    except FileNotFoundError:
        wal_has_frames = False
    if wal_has_frames:
        raise sqlite3.OperationalError("索引有未检查点的 WAL，请在空闲时预览衰减。")
    # 不可变只读连接不会创建或改写 WAL、SHM 侧车。
    uri = cfg.db_path.resolve().as_uri()
    conn = sqlite3.connect(f"{uri}?mode=ro&immutable=1", uri=True)
    try:
        if conn.execute("SELECT 1 FROM sqlite_schema WHERE name = 'access_stats'").fetchone() is None:
            return {}
        return {doc_id: (count, accessed) for doc_id, count, accessed in conn.execute(
            "SELECT doc_id, hit_count, last_accessed FROM access_stats"
        )}
    finally:
        conn.close()


def _decay(
    cfg: AppConfig, now: datetime, conn: sqlite3.Connection | None, failures: list[dict[str, str]],
    protected_paths: Collection[str], expected_blobs: dict[str, bytes | None] | None,
    deferred_paths: Collection[str],
) -> list[dict[str, Any]]:
    """使用磁盘元数据计算衰减，需要落盘时在同一写事务保护下迁移。"""
    if conn is None:
        stats = _scores_for_preview(cfg)
    else:
        stats = {row[0]: (row[1], row[2]) for row in conn.execute(
            "SELECT doc_id, hit_count, last_accessed FROM access_stats"
        )}
    archived: list[dict[str, Any]] = []
    root = cfg.memory_repo.resolve()
    planned_paths = {root / rel for rel in protected_paths if rel.startswith("archive/")}
    for path, rel_path, bucket in iter_indexable_files(cfg.memory_repo):
        if bucket not in _DECAY_BUCKETS or path.is_symlink() or rel_path.split("/", 1)[0] != bucket:
            continue
        path = _repo_path(cfg.memory_repo, rel_path)
        try:
            doc, _ = parse_markdown_file(path, rel_path, bucket)
        except FileNotFoundError:
            continue
        if doc.pinned or doc.status != "active" or doc.extra_meta.get("frontmatter_error"):
            continue
        expired = bucket == "episodic" and is_expired(doc.valid_until, now)
        created = _parse_time(doc.created_at)
        if created is None:
            if not expired:
                continue
            created = now
        hits, accessed = stats.get(doc.id, (0, None))
        latest = max(created, _parse_time(accessed) or created)
        if bucket == "projects":
            latest = max(latest, _parse_time(doc.updated_at) or created)
        elapsed_days = max(0.0, (now - latest).total_seconds() / 86400)
        age_days = (now - created).total_seconds() / 86400
        score = doc.salience * (1 + cfg.decay.alpha * math.log1p(hits)) * math.exp(-cfg.decay.lambda_rate * elapsed_days)
        if conn is not None:
            # 并发新增的文件若尚未同步，下次处理，避免写入悬空的外键。
            changed = conn.execute(
                """
                INSERT INTO access_stats (doc_id, last_score)
                SELECT id, ? FROM documents WHERE id = ? AND rel_path = ?
                ON CONFLICT(doc_id) DO UPDATE SET last_score = excluded.last_score
                """,
                (score, doc.id, rel_path),
            ).rowcount
            if not changed:
                continue
        # 显式过期优先于自然衰减和本轮暂留，仍走下方的文件保护与归档流程。
        if not expired and (rel_path in deferred_paths or score >= cfg.decay.archive_threshold
                            or age_days < cfg.decay.grace_days):
            continue
        if rel_path in protected_paths:
            failures.append({"id": doc.id, "rel_path": rel_path, "reason": "保留已有未提交改动。"})
            continue

        dest = _repo_path(cfg.memory_repo, f"archive/{now:%Y-%m}/{path.name}")
        dest = _available_path(dest, planned_paths)
        planned_paths.add(dest)
        archived_path = dest.relative_to(cfg.memory_repo.resolve()).as_posix()
        if conn is not None:
            doc.tier = "cold"
            doc.status = "archived"
            doc.updated_at = now.isoformat(timespec="seconds")
            # 写完新位置才能删除原件。删除原件失败时撤销刚创建的副本。
            text = serialize_document(doc)
            written = atomic_write_text(dest, text)
            try:
                path.unlink(missing_ok=True)
            except OSError:
                try:
                    dest.unlink(missing_ok=True)
                except OSError as exc:
                    failures.append({"id": doc.id, "rel_path": rel_path, "reason": "归档副本回滚失败。"})
                    raise OSError("无法回滚刚创建的归档副本。") from exc
                reason = "无法删除活跃源文件，已撤销归档副本。"
                failures.append({"id": doc.id, "rel_path": rel_path, "reason": reason})
                _LOG.warning("沉降失败（%r）：%s", rel_path, reason)
                continue
            if expected_blobs is not None:
                expected_blobs[rel_path] = None
                expected_blobs[archived_path] = written
            doc.rel_path = archived_path
            doc.bucket = "archive"
            upsert_document(conn, doc, sha256_text(text), dest.stat().st_mtime_ns)
        archived.append({"id": doc.id, "rel_path": rel_path, "archive_path": archived_path, "score": score})
    return archived


def run_decay(
    cfg: AppConfig, *, dry_run: bool = False, now: datetime | None = None,
    failures: list[dict[str, str]] | None = None, protected_paths: Collection[str] = (),
    expected_blobs: dict[str, bytes | None] | None = None, deferred_paths: Collection[str] = (),
) -> list[dict[str, Any]]:
    """返回沉降条目，并可记录归档字节或延后指定路径的沉降。"""
    current = _local_time(now)
    errors = failures if failures is not None else []
    if dry_run:
        return _decay(cfg, current, None, errors, protected_paths, None, deferred_paths)
    sync_index(cfg)
    with open_db(cfg) as conn, transaction(conn):
        return _decay(cfg, current, conn, errors, protected_paths, expected_blobs, deferred_paths)
