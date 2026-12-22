"""Markdown 派生索引的同步、查询与访问统计。"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from collections.abc import Iterable
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from personal_memory.config import AppConfig
from personal_memory.index.db import indexed_file_size, open_db, transaction
from personal_memory.index.entities import (
    EntityEdge, derive_entity_links, entities_for_ids, replace_entity_links, write_entity_projection,
)
from personal_memory.index.links import rebuild_document_links, refresh_document_links
from personal_memory.index.tokenizer import segment_for_fts
from personal_memory.models import MemoryDocument, now_iso, validate_valid_until
from personal_memory.storage.markdown_io import make_summary, parse_markdown_file
from personal_memory.storage.repo import iter_indexable_stats, iter_markdown_stats

__all__ = [
    "upsert_document",
    "delete_document",
    "sync_index",
    "rebuild_index",
    "audit_entity_links",
    "repair_entity_links",
    "record_access",
    "get_document_row",
    "list_core_documents",
    "list_active_projects",
    "get_access_stats",
    "count_pending_proposals",
]


_INSERT_DOCUMENT = """
INSERT INTO documents (
    id, rel_path, bucket, title, summary, body, tier, status, pinned, salience,
    project, source_agent, tags_json, supersedes_json, created_at, updated_at,
    content_sha256, file_mtime_ns, indexed_at, valid_until, related_ids_json, file_size
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
_UPSERT_DOCUMENT = _INSERT_DOCUMENT + """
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
    file_size = excluded.file_size,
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


def _write_document(
    conn: sqlite3.Connection, doc: MemoryDocument, content_sha256: str, file_mtime_ns: int,
    file_size: int | None, *, insert: bool,
) -> None:
    """写入主表并直插双路全文索引，调用方已腾出路径、清理旧全文行。"""
    valid_until, related_ids = _static_metadata(doc)
    conn.execute(
        _INSERT_DOCUMENT if insert else _UPSERT_DOCUMENT,
        (
            doc.id, doc.rel_path, doc.bucket, doc.title, make_summary(doc.body), doc.body,
            doc.tier, doc.status, int(doc.pinned), doc.salience, doc.project, doc.source_agent,
            json.dumps(doc.tags, ensure_ascii=False), json.dumps(doc.supersedes, ensure_ascii=False),
            doc.created_at, doc.updated_at, content_sha256, file_mtime_ns, now_iso(), valid_until, related_ids, file_size,
        ),
    )
    replace_entity_links(conn, doc, insert=insert)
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
        for old_id, _, _ in previous:
            if old_id != doc.id:
                _delete_document(conn, old_id)
        _delete_fts_rows(conn, doc.id)
        size = indexed_file_size(conn, doc.rel_path, file_mtime_ns)
        is_new = not any(old_id == doc.id for old_id, _, _ in previous)
        _write_document(conn, doc, content_sha256, file_mtime_ns, size, insert=is_new)
        changed = () if previous == (new_target,) else (*previous, new_target)
        refresh_document_links(conn, doc.id, changed_targets=changed)


@dataclass(frozen=True)
class _Parsed:
    doc: MemoryDocument
    digest: str
    inode: int
    mtime: int
    size: int


def _read_stable_document(path: Path, rel_path: str, bucket: str) -> _Parsed:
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
            return _Parsed(doc, digest, after.st_ino, after.st_mtime_ns, after.st_size)
        before = after
    raise OSError(f"扫描期间文件持续变更：{rel_path}")


_ENTITY_BUCKETS = ("projects", "episodic", "archive", "inbox/pending")


@dataclass(frozen=True)
class _EntityCandidate:
    identity: tuple[str, str, str]
    bucket: str
    expected: tuple[EntityEdge, ...]


def _read_entity_projection(db: Path, *, immutable: bool) -> tuple[dict, dict]:
    uri = db.as_uri() + "?mode=ro" + ("&immutable=1" if immutable else "")
    with closing(sqlite3.connect(uri, uri=True, timeout=5)) as conn, transaction(conn, immediate=False):
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        if "documents" not in tables:
            return {}, {}
        rows = {rel: (key, rel, digest) for key, rel, digest in conn.execute("""
            SELECT id, rel_path, content_sha256 FROM documents
            WHERE (bucket IN ('projects', 'episodic') AND status='active')
               OR (bucket='archive' AND status IN ('active', 'archived'))
               OR (bucket='inbox' AND status='active' AND rel_path GLOB 'inbox/pending/*')
        """)}
        edges = entities_for_ids(conn, (row[0] for row in rows.values())) if "entity_links" in tables else {}
        return rows, edges


def _snapshot_file_version(path: Path) -> tuple | None:
    try:
        info = path.stat()
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    except FileNotFoundError:
        return None


def _file_digest(path: Path) -> bytes:
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').digest()


def _entity_index_snapshot(cfg: AppConfig) -> tuple[dict, dict]:
    """只读原库；活跃 WAL 的恢复及共享内存均限制在隔离副本内。"""
    db = cfg.db_path.resolve()
    if not db.is_file():
        return {}, {}
    wal = db.with_name(db.name + "-wal")
    shm = db.with_name(db.name + "-shm")

    def versions() -> tuple:
        return _snapshot_file_version(db), _snapshot_file_version(wal), shm.exists()

    for _ in range(3):
        before = versions()
        try:
            if before[1] is None and not before[2]:
                projection = _read_entity_projection(db, immutable=True)
                if before == versions():
                    return projection
                continue
            with TemporaryDirectory(prefix="memory-entity-audit-") as scratch:
                copy = Path(scratch).resolve() / db.name
                sources = (db, wal) if before[1] is not None else (db,)
                for source in sources:
                    shutil.copyfile(source, copy.with_name(source.name))
                # Windows 的文件时间可能延后刷新。再核对字节摘要及版本，防止
                # WAL 重置、checkpoint 或并发提交把两个不同时代的文件拼在一起。
                if before != versions() or any(
                    _file_digest(source) != _file_digest(copy.with_name(source.name)) for source in sources
                ) or before != versions():
                    continue
                return _read_entity_projection(copy, immutable=False)
        except (FileNotFoundError, sqlite3.Error):
            # 并发 checkpoint 可能在复制时删除 WAL，有限重试；稳定的坏库直接报错。
            if before == versions():
                raise
    raise sqlite3.OperationalError("索引持续变更，请在空闲时重新核对实体边。")


def _entity_link_differences(cfg: AppConfig) -> tuple[dict, list[_EntityCandidate]]:
    root = cfg.memory_repo.resolve()
    indexed, actual = _entity_index_snapshot(cfg)
    report = {"scanned": 0, "different": 0, "missing": 0, "extra": 0, "repaired": 0, "skipped": 0, "by_kind": {}}
    candidates = []
    for directory in _ENTITY_BUCKETS:
        bucket = directory.split('/')[0]
        for path, _ in iter_markdown_stats(root / directory):
            if path.name.startswith('.'):
                continue
            rel = path.relative_to(root).as_posix()
            stored = indexed.pop(rel, None)
            try:
                item = _read_stable_document(path, rel, bucket)
            except (OSError, UnicodeError, ValueError):
                report["skipped"] += 1
                continue
            doc = item.doc
            if doc.status != "active" and not (bucket == "archive" and doc.status == "archived"):
                continue
            report["scanned"] += 1
            expected = derive_entity_links(doc)
            current = set(actual.get(stored[0], ())) if stored else set()
            missing, extra = set(expected) - current, current - set(expected)
            if not (missing or extra):
                continue
            report["different"] += 1
            for direction, edges in (("missing", missing), ("extra", extra)):
                report[direction] += len(edges)
                for edge in edges:
                    report["by_kind"].setdefault(edge.kind, {"missing": 0, "extra": 0})[direction] += 1
            identity = (doc.id, rel, item.digest)
            if identity == stored:
                candidates.append(_EntityCandidate(identity, bucket, expected))
            else:
                report["skipped"] += 1
    report["skipped"] += len(indexed)  # Indexed paths with no readable original are never changed.
    report["by_kind"] = dict(sorted(report["by_kind"].items()))
    return report, candidates


def audit_entity_links(cfg: AppConfig) -> dict:
    """Compare active Markdown projections and return counts without exposing values."""
    return _entity_link_differences(cfg)[0]


class _EntitySourceChanged(Exception):
    """Rollback a per-document replacement if the source changed inside its transaction."""


def _entity_source_current(root: Path, rel: str, item: _Parsed) -> bool:
    path = root / rel
    try:
        return path.resolve() == path and _still_current(root, {rel: item}, set())
    except (OSError, RuntimeError):
        return False


def repair_entity_links(cfg: AppConfig) -> dict:
    """Revalidate each candidate under DreamLock; only its entity rows may change."""
    from personal_memory.dream.lock import DreamLock

    report, candidates = _entity_link_differences(cfg)
    if not candidates:
        return report
    root = cfg.memory_repo.resolve()
    uri = cfg.db_path.resolve().as_uri() + "?mode=rw"
    with DreamLock(root, purpose="repair-entity-links"), closing(sqlite3.connect(uri, uri=True, timeout=5)) as conn:
        if conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
            raise sqlite3.OperationalError("实体边修复需要 WAL 索引。")
        conn.execute("PRAGMA foreign_keys=ON")
        for candidate in candidates:
            key, rel, digest = candidate.identity
            try:
                item = _read_stable_document(root / rel, rel, candidate.bucket)
            except (OSError, UnicodeError, ValueError):
                report["skipped"] += 1
                continue
            try:
                with transaction(conn):
                    row = conn.execute("SELECT id, rel_path, content_sha256 FROM documents WHERE id=?", (key,)).fetchone()
                    if ((item.doc.id, item.digest) != (key, digest) or row != candidate.identity
                            or not _entity_source_current(root, rel, item)):
                        report["skipped"] += 1
                        continue
                    if entities_for_ids(conn, (key,)).get(key, ()) == candidate.expected:
                        continue
                    write_entity_projection(conn, key, candidate.expected)
                    if not _entity_source_current(root, rel, item):
                        raise _EntitySourceChanged
            except _EntitySourceChanged:
                report["skipped"] += 1
            else:
                report["repaired"] += 1
    return report


def _scan(
    conn: sqlite3.Connection, root: Path, full_verify: bool, rebuild: bool,
) -> tuple[int, int, dict[str, _Parsed], set[str]]:
    """只读枚举，未变化的普通检索只需覆盖索引与目录项。"""
    columns = "id, rel_path, file_mtime_ns, file_size" + (", content_sha256" if full_verify else "")
    remaining = {row[1]: row for row in conn.execute(f"SELECT {columns} FROM documents")}
    indexed = len(remaining)
    parsed: dict[str, _Parsed] = {}
    scanned = 0
    for path, rel, bucket, info in iter_indexable_stats(root):
        row = remaining.get(rel)
        same = row is not None and row[2] == info.st_mtime_ns and row[3] == info.st_size
        if full_verify or not same:
            try:
                item = _read_stable_document(path, rel, bucket)
            except FileNotFoundError:
                continue
            if rebuild or not same or (row[0], row[2], row[3], row[4]) != (item.doc.id, item.mtime, item.size, item.digest):
                parsed[rel] = item
        remaining.pop(rel, None)
        scanned += 1
    # 只有额外路径时，过滤未胜出的同 ID 原件，避免每次检索都空开写事务。
    if not rebuild and indexed and not remaining and parsed and len(parsed) == scanned - indexed:
        current = {key: (mtime, rel) for key, mtime, rel in conn.execute(
            "SELECT id, file_mtime_ns, rel_path FROM documents WHERE id IN (SELECT value FROM json_each(?))",
            (json.dumps([item.doc.id for item in parsed.values()]),),
        )}
        parsed = {rel: item for rel, item in parsed.items()
                  if item.doc.id not in current or (item.mtime, rel) > current[item.doc.id]}
    return scanned, indexed, parsed, set(remaining)


def _still_current(root: Path, parsed: dict[str, _Parsed], missing: set[str]) -> bool:
    """写锁内复核增删改，等待期间被替换或恢复的原件必须重新扫描。"""
    for rel, item in parsed.items():
        path = root / rel
        try:
            info = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            return False
        if (info.st_ino, info.st_mtime_ns, info.st_size) != (item.inode, item.mtime, item.size):
            return False
    # Windows 下只改大小写时，旧拼写也会命中新文件。
    renamed = {Path(rel) for rel in parsed}
    return all(Path(rel) in renamed or not (root / rel).exists() for rel in missing)


@contextmanager
def _empty_index(conn: sqlite3.Connection):
    """同事务暂存外键依赖，清表重建后仅恢复仍存在的 ID。"""
    retained = ("access_stats", "project_search_hits", "document_embeddings")
    for table in retained:
        conn.execute(f"CREATE TEMP TABLE saved_{table} AS SELECT * FROM {table}")
    for table in ("entity_links", "document_links", "documents_fts", "documents_trigram", "documents"):
        conn.execute(f"DELETE FROM {table}")
    yield
    for table in retained:
        conn.execute(f"""INSERT INTO {table} SELECT s.* FROM temp.saved_{table} AS s
                         JOIN documents AS d ON d.id = s.doc_id""")
        conn.execute(f"DROP TABLE temp.saved_{table}")


def _apply_changes(conn: sqlite3.Connection, parsed: dict[str, _Parsed], missing: set[str],
                   *, rebuild: bool) -> tuple[int, int] | None:
    """在当前写快照中重新查受影响的路径和 ID，保留并发写入的其他记录。"""
    sql = "SELECT id, rel_path, title, file_mtime_ns, content_sha256, file_size FROM documents"
    params = ()
    if not rebuild:
        sql += " WHERE rel_path IN (SELECT value FROM json_each(?)) OR id IN (SELECT value FROM json_each(?))"
        params = (json.dumps(list(parsed.keys() | missing)), json.dumps([v.doc.id for v in parsed.values()]))
    old = {row[0]: row for row in conn.execute(sql, params)}
    if rebuild and any(row[1] not in parsed and row[1] not in missing for row in old.values()):
        # 其他写者在枚举后加入了新路径，放锁后重扫，不能把它当作已删除。
        return None
    # 同 ID 跨路径移动或冷热共存时，沿用时间戳、路径的确定性优先级。
    winners = {key: (row[3], row[1]) for key, row in old.items()
               if not rebuild and row[1] not in parsed and row[1] not in missing}
    for rel, item in parsed.items():
        key = item.doc.id
        if key not in winners or (item.mtime, rel) > winners[key]:
            winners[key] = (item.mtime, rel)

    deleted = old.keys() - winners.keys()
    writes = {}
    changed_targets = [tuple(old[key][:3]) for key in deleted]
    for key, (_, rel) in winners.items():
        if rel not in parsed:
            continue
        item = parsed[rel]
        row = old.get(key)
        if rebuild or row is None or row[1] != rel or row[4] != item.digest:
            writes[key] = item
            target = (key, rel, item.doc.title)
            if row is None or row[:3] != target:
                if row is not None:
                    changed_targets.append(row[:3])
                changed_targets.append(target)
        elif (row[3], row[5]) != (item.mtime, item.size):
            conn.execute("""UPDATE documents SET file_mtime_ns = ?, file_size = ?, valid_until = ?,
                            related_ids_json = ? WHERE id = ?""", (item.mtime, item.size, *_static_metadata(item.doc), key))
            replace_entity_links(conn, item.doc)

    if not rebuild:
        # doc_id 在 FTS5 中未建索引，每张表每批至多扫描一次。新 ID 无旧行。
        stale = deleted | (writes.keys() & old.keys())
        if stale:
            keys = json.dumps(list(stale))
            for table in ("documents_fts", "documents_trigram"):
                conn.execute(f"DELETE FROM {table} WHERE doc_id IN (SELECT value FROM json_each(?))", (keys,))
        conn.executemany("DELETE FROM documents WHERE id = ?", ((key,) for key in deleted))
        # 同批互换路径先腾位，原位更新 ID 保留统计。
        for key, item in writes.items():
            if key in old and old[key][1] != item.doc.rel_path:
                conn.execute("UPDATE documents SET rel_path = '/' || rel_path WHERE id = ?", (key,))

    with _empty_index(conn) if rebuild else nullcontext():
        for key, item in writes.items():
            _write_document(conn, item.doc, item.digest, item.mtime, item.size, insert=rebuild or key not in old)
        if rebuild or any(row[3] == -1 for row in old.values()):
            rebuild_document_links(conn)
        elif writes or deleted:
            rebuild_document_links(conn, sources=set(writes), changed_targets=tuple(changed_targets))
    return len(writes), len(deleted)


def _sync(
    cfg: AppConfig, *, full_verify: bool, rebuild: bool, conn: sqlite3.Connection | None = None,
) -> dict[str, int]:
    root = cfg.memory_repo.resolve()
    with (open_db(cfg) if conn is None else nullcontext(conn)) as conn:
        for _ in range(3):
            scanned, indexed, parsed, missing = _scan(conn, root, full_verify, rebuild)
            if not rebuild and not parsed and not missing:
                return {"scanned": scanned, "upserted": 0, "unchanged": indexed, "deleted": 0, "total": indexed}
            with transaction(conn):
                if not _still_current(root, parsed, missing):
                    continue
                result = _apply_changes(conn, parsed, missing, rebuild=rebuild)
                if result is None:
                    continue
                upserted, deleted = result
                total = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
                return {"scanned": scanned, "upserted": upserted, "unchanged": total - upserted,
                        "deleted": deleted, "total": total}
        raise OSError("同步期间原件持续变更，请稍后重试。")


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
