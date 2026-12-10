"""Markdown 派生索引的同步、查询与访问统计。"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from contextlib import nullcontext
from pathlib import Path

from personal_memory.config import AppConfig
from personal_memory.index.db import open_db, transaction
from personal_memory.index.links import rebuild_document_links, refresh_document_links
from personal_memory.index.tokenizer import segment_for_fts
from personal_memory.models import MemoryDocument, now_iso, validate_valid_until
from personal_memory.storage.markdown_io import make_summary, parse_markdown_file
from personal_memory.storage.repo import iter_indexable_stats

__all__ = [
    "upsert_document",
    "delete_document",
    "sync_index",
    "rebuild_index",
    "record_access",
    "get_document_row",
    "list_core_documents",
    "list_active_projects",
    "get_access_stats",
    "count_pending_proposals",
]


_UPSERT_DOCUMENT = """
INSERT INTO documents (
    id, rel_path, bucket, title, summary, body, tier, status, pinned, salience,
    project, source_agent, tags_json, supersedes_json, created_at, updated_at,
    content_sha256, file_mtime_ns, indexed_at, valid_until, related_ids_json
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(id) DO UPDATE SET
    rel_path = excluded.rel_path,
    bucket = excluded.bucket,
    title = excluded.title,
    summary = excluded.summary,
    body = excluded.body,
    tier = excluded.tier,
    status = excluded.status,
    pinned = excluded.pinned,
    salience = excluded.salience,
    project = excluded.project,
    source_agent = excluded.source_agent,
    tags_json = excluded.tags_json,
    supersedes_json = excluded.supersedes_json,
    created_at = excluded.created_at,
    updated_at = excluded.updated_at,
    content_sha256 = excluded.content_sha256,
    file_mtime_ns = excluded.file_mtime_ns,
    indexed_at = excluded.indexed_at,
    valid_until = excluded.valid_until,
    related_ids_json = excluded.related_ids_json
"""


def _delete_fts_rows(conn: sqlite3.Connection, doc_id: str) -> None:
    """清理两个独立全文表中属于指定文档的行。"""
    conn.execute("DELETE FROM documents_fts WHERE doc_id = ?", (doc_id,))
    conn.execute("DELETE FROM documents_trigram WHERE doc_id = ?", (doc_id,))


def _delete_document(conn: sqlite3.Connection, doc_id: str) -> None:
    """在已有写事务中删除文档及其派生数据。"""
    _delete_fts_rows(conn, doc_id)
    conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))


def delete_document(conn: sqlite3.Connection, doc_id: str) -> None:
    """按 ID 原子删除文档、全文索引、访问统计及向量缓存。"""
    with transaction(conn):
        old = conn.execute("SELECT id, rel_path, title FROM documents WHERE id = ?", (doc_id,)).fetchone()
        _delete_document(conn, doc_id)
        if old is not None:
            refresh_document_links(conn, doc_id, changed_targets=(tuple(old),))


def _static_metadata(doc: MemoryDocument) -> tuple[str, str]:
    return validate_valid_until(doc.valid_until), json.dumps(doc.related_ids, ensure_ascii=False)


def _upsert_document(
    conn: sqlite3.Connection, doc: MemoryDocument, content_sha256: str, file_mtime_ns: int
) -> None:
    """在已有写事务中更新文档及双路索引。"""
    displaced = conn.execute(
        "SELECT id FROM documents WHERE rel_path = ? AND id != ?", (doc.rel_path, doc.id)
    ).fetchone()
    if displaced is not None:
        _delete_document(conn, displaced[0])

    valid_until, related_ids = _static_metadata(doc)
    conn.execute(
        _UPSERT_DOCUMENT,
        (
            doc.id, doc.rel_path, doc.bucket, doc.title, make_summary(doc.body), doc.body,
            doc.tier, doc.status, int(doc.pinned), doc.salience, doc.project, doc.source_agent,
            json.dumps(doc.tags, ensure_ascii=False), json.dumps(doc.supersedes, ensure_ascii=False),
            doc.created_at, doc.updated_at, content_sha256, file_mtime_ns, now_iso(), valid_until, related_ids,
        ),
    )
    # 原位更新主表，避免触发访问统计的级联删除。
    _delete_fts_rows(conn, doc.id)
    conn.execute(
        "INSERT INTO documents_fts (doc_id, title_seg, tags_seg, body_seg) VALUES (?, ?, ?, ?)",
        (doc.id, segment_for_fts(doc.title), segment_for_fts(" ".join(doc.tags)), segment_for_fts(doc.body)),
    )
    conn.execute(
        "INSERT INTO documents_trigram (doc_id, title_raw, body_raw) VALUES (?, ?, ?)",
        (doc.id, doc.title, doc.body),
    )


def upsert_document(
    conn: sqlite3.Connection, doc: MemoryDocument, content_sha256: str, file_mtime_ns: int
) -> None:
    """原子更新同 ID 文档及双路索引，保留该 ID 的访问统计。"""
    with transaction(conn):
        new_target = (doc.id, doc.rel_path, doc.title)
        previous = tuple(tuple(row) for row in conn.execute(
            "SELECT id, rel_path, title FROM documents WHERE id = ? OR rel_path = ?", (doc.id, doc.rel_path),
        ))
        _upsert_document(conn, doc, content_sha256, file_mtime_ns)
        changed = () if previous == (new_target,) else (*previous, new_target)
        refresh_document_links(conn, doc.id, changed_targets=changed)


def _read_stable_document(path: Path, rel_path: str, bucket: str) -> tuple[MemoryDocument, str, int]:
    """重试读取期间被替换的文件，避免把旧内容与新修改时间配对。"""
    before = path.stat()
    for _ in range(3):
        if path.resolve() != path:
            raise ValueError("索引文件不可指向链接。")
        doc, digest = parse_markdown_file(path, rel_path, bucket)
        after = path.stat()
        if (before.st_ino, before.st_mtime_ns, before.st_size) == (
            after.st_ino, after.st_mtime_ns, after.st_size
        ):
            return doc, digest, after.st_mtime_ns
        before = after
    raise OSError(f"扫描期间文件持续变更：{rel_path}")


def _sync(
    cfg: AppConfig, *, full_verify: bool, rebuild: bool, conn: sqlite3.Connection | None = None,
) -> dict[str, int]:
    """在单个写事务内完成扫描与替换，避免并发同步覆盖较新的索引。"""
    with (open_db(cfg) if conn is None else nullcontext(conn)) as conn, transaction(conn):
        existing = {
            row["rel_path"]: row
            for row in conn.execute("SELECT id, rel_path, file_mtime_ns, content_sha256 FROM documents")
        }
        candidates: dict[str, tuple[int, str]] = {}
        parsed: dict[str, tuple[MemoryDocument, str]] = {}
        scanned = 0
        for path, rel_path, bucket, info in iter_indexable_stats(cfg.memory_repo):
            cached = existing.get(rel_path)
            try:
                mtime = info.st_mtime_ns
                if full_verify or cached is None or cached["file_mtime_ns"] != mtime:
                    doc, digest, mtime = _read_stable_document(path, rel_path, bucket)
                    parsed[rel_path] = (doc, digest)
                    doc_id = doc.id
                else:
                    doc_id = cached["id"]
            except FileNotFoundError:
                continue
            scanned += 1
            # 冷层迁移时可能同时存在两份文件，优先保留最新版本。
            candidate = (mtime, rel_path)
            if doc_id not in candidates or candidate > candidates[doc_id]:
                candidates[doc_id] = candidate

        deleted = 0
        for rel_path, row in existing.items():
            candidate = candidates.get(row["id"])
            if candidate is None:
                _delete_document(conn, row["id"])
                deleted += 1
            elif candidate[1] != rel_path:
                # 先腾出旧路径，处理路径互换时仍可保留两个 ID 的统计。
                conn.execute("UPDATE documents SET rel_path = ? WHERE id = ?", (f"/{rel_path}", row["id"]))

        if rebuild:
            conn.execute("DELETE FROM documents_fts")
            conn.execute("DELETE FROM documents_trigram")

        upserted = 0
        for mtime, rel_path in candidates.values():
            if rel_path not in parsed:
                continue
            doc, digest = parsed[rel_path]
            cached = existing.get(rel_path)
            if rebuild or cached is None or cached["id"] != doc.id or cached["content_sha256"] != digest:
                _upsert_document(conn, doc, digest, mtime)
                upserted += 1
            elif cached["file_mtime_ns"] != mtime:
                conn.execute(
                    "UPDATE documents SET file_mtime_ns = ?, valid_until = ?, related_ids_json = ? WHERE id = ?",
                    (mtime, *_static_metadata(doc), doc.id),
                )

        if rebuild or upserted or deleted or any(row["file_mtime_ns"] == -1 for row in existing.values()):
            rebuild_document_links(conn)

        return {
            "scanned": scanned,
            "upserted": upserted,
            "unchanged": len(candidates) - upserted,
            "deleted": deleted,
            "total": len(candidates),
        }


def sync_index(
    cfg: AppConfig, full_verify: bool = False, *, conn: sqlite3.Connection | None = None,
) -> dict[str, int]:
    """同步新增、变更和删除的文档，完整校验时也重读时间戳未变的文件。"""
    return _sync(cfg, full_verify=full_verify, rebuild=False, conn=conn)


def rebuild_index(cfg: AppConfig) -> dict[str, int]:
    """从磁盘重建双路索引，保留现有数据库中仍有效的访问统计。"""
    return _sync(cfg, full_verify=True, rebuild=True)


def _record_access(conn: sqlite3.Connection, doc_id: str, reactivated: bool) -> int:
    """原子增加访问次数并返回新值。"""
    timestamp = now_iso()
    row = conn.execute(
        """
        INSERT INTO access_stats (doc_id, hit_count, last_accessed, reactivated_at)
        VALUES (?, 1, ?, ?)
        ON CONFLICT(doc_id) DO UPDATE SET
            hit_count = access_stats.hit_count + 1,
            last_accessed = excluded.last_accessed,
            reactivated_at = COALESCE(excluded.reactivated_at, access_stats.reactivated_at)
        RETURNING hit_count
        """,
        (doc_id, timestamp, timestamp if reactivated else None),
    ).fetchone()
    return row[0]


def record_access(
    cfg_or_conn: AppConfig | sqlite3.Connection, doc_id: str, reactivated: bool = False
) -> int:
    """记录一次已入索引文档的访问，返回最新次数，仅修改 SQLite。"""
    if isinstance(cfg_or_conn, sqlite3.Connection):
        return _record_access(cfg_or_conn, doc_id, reactivated)
    with open_db(cfg_or_conn) as conn:
        return _record_access(conn, doc_id, reactivated)


def record_project_search_hits(cfg: AppConfig, doc_ids: Iterable[str]) -> None:
    """记录实际返回的项目卡，不改变检索排序使用的访问次数。"""
    ids = tuple(dict.fromkeys(doc_ids))
    if not ids:
        return
    try:
        with open_db(cfg) as conn, transaction(conn):
            timestamp = now_iso()
            conn.executemany("""
                INSERT INTO project_search_hits (doc_id, last_hit)
                SELECT id, ? FROM documents WHERE id = ? AND bucket = 'projects' AND status = 'active'
                ON CONFLICT(doc_id) DO UPDATE SET last_hit = excluded.last_hit
            """, ((timestamp, doc_id) for doc_id in ids))
    except sqlite3.OperationalError:
        # 统计写入失败时，仍返回已经找到的搜索结果。
        return


def get_document_row(conn: sqlite3.Connection, id_or_path: str) -> sqlite3.Row | None:
    """按 ID 或仓内相对路径查询文档，同名时优先匹配 ID。"""
    rel_path = id_or_path.replace("\\", "/").removeprefix("./")
    return conn.execute(
        "SELECT * FROM documents WHERE id = ? OR rel_path = ? ORDER BY (id = ?) DESC LIMIT 1",
        (id_or_path, rel_path, id_or_path),
    ).fetchone()


def list_core_documents(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """返回活跃核心文档，按仓内相对路径排序。"""
    return conn.execute(
        "SELECT * FROM documents WHERE bucket = 'core' AND status = 'active' ORDER BY rel_path"
    ).fetchall()


def list_active_projects(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """返回活跃项目背景卡，优先展示近期更新及高权重的卡片。"""
    return conn.execute(
        """SELECT * FROM documents WHERE bucket = 'projects' AND status = 'active'
           ORDER BY updated_at DESC, salience DESC, id ASC"""
    ).fetchall()


def get_access_stats(conn: sqlite3.Connection, doc_id: str) -> sqlite3.Row | None:
    """返回访问统计行，尚未记录访问时返回 None。"""
    return conn.execute("SELECT * FROM access_stats WHERE doc_id = ?", (doc_id,)).fetchone()


def count_pending_proposals(repo_root: Path) -> int:
    """与审批列表共用解析规则，统计仍待审批的条目。"""
    from personal_memory.storage.repo import list_pending_proposals

    return len(list_pending_proposals(repo_root))
