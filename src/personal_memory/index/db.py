"""SQLite 连接、索引表结构及事务管理。"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from personal_memory.config import AppConfig

__all__ = ["connect_db", "open_db", "transaction"]

_BUSY_TIMEOUT_MS = 5000
_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id              TEXT PRIMARY KEY,
    rel_path        TEXT NOT NULL UNIQUE,
    bucket          TEXT NOT NULL,
    title           TEXT NOT NULL,
    summary         TEXT NOT NULL,
    body            TEXT NOT NULL,
    tier            TEXT NOT NULL,
    status          TEXT NOT NULL,
    pinned          INTEGER NOT NULL DEFAULT 0,
    salience        REAL NOT NULL DEFAULT 0.5,
    project         TEXT NOT NULL DEFAULT '',
    source_agent    TEXT NOT NULL DEFAULT '',
    tags_json       TEXT NOT NULL DEFAULT '[]',
    supersedes_json TEXT NOT NULL DEFAULT '[]',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    content_sha256  TEXT NOT NULL,
    file_mtime_ns   INTEGER NOT NULL,
    indexed_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_docs_bucket_status ON documents(bucket, status, tier);
CREATE INDEX IF NOT EXISTS idx_docs_project ON documents(project);

CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
    doc_id UNINDEXED,
    title_seg,
    tags_seg,
    body_seg,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE VIRTUAL TABLE IF NOT EXISTS documents_trigram USING fts5(
    doc_id UNINDEXED,
    title_raw,
    body_raw,
    tokenize = 'trigram'
);

CREATE TABLE IF NOT EXISTS access_stats (
    doc_id          TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    hit_count       INTEGER NOT NULL DEFAULT 0,
    last_accessed   TEXT,
    last_score      REAL,
    reactivated_at  TEXT
);

CREATE TABLE IF NOT EXISTS harvest_cursors (
    source_agent     TEXT NOT NULL,
    source_file      TEXT NOT NULL,
    last_byte_offset INTEGER NOT NULL DEFAULT 0,
    last_line_no     INTEGER NOT NULL DEFAULT 0,
    last_mtime_ns    INTEGER NOT NULL DEFAULT 0,
    updated_at       TEXT NOT NULL,
    PRIMARY KEY (source_agent, source_file)
);

CREATE TABLE IF NOT EXISTS dream_runs (
    run_id          TEXT PRIMARY KEY,
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    status          TEXT NOT NULL,
    harvested_count INTEGER NOT NULL DEFAULT 0,
    inbox_consumed  INTEGER NOT NULL DEFAULT 0,
    docs_created    INTEGER NOT NULL DEFAULT 0,
    docs_updated    INTEGER NOT NULL DEFAULT 0,
    docs_archived   INTEGER NOT NULL DEFAULT 0,
    proposals_count INTEGER NOT NULL DEFAULT 0,
    tokens_used     INTEGER NOT NULL DEFAULT 0,
    git_commit_sha  TEXT,
    report_path     TEXT,
    error_message   TEXT
);

CREATE TABLE IF NOT EXISTS document_embeddings (
    doc_id          TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    model_name      TEXT NOT NULL,
    dim             INTEGER NOT NULL,
    vector_blob     BLOB NOT NULL,
    content_sha256  TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
"""


def _enable_wal(conn: sqlite3.Connection) -> None:
    """多个进程首次打开数据库时，在等待窗口内重试 WAL 切换。"""
    deadline = time.monotonic() + _BUSY_TIMEOUT_MS / 1000
    while True:
        try:
            mode = conn.execute("PRAGMA journal_mode = WAL").fetchone()[0]
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY or time.monotonic() >= deadline:
                raise
            time.sleep(0.025)
        else:
            if mode != "wal":
                raise sqlite3.OperationalError(f"无法开启 SQLite WAL，当前模式为 {mode}")
            return


def connect_db(cfg_or_path: AppConfig | str | Path) -> sqlite3.Connection:
    """打开文件数据库并按需建表，返回由调用方负责关闭的连接。"""
    path = cfg_or_path.db_path if isinstance(cfg_or_path, AppConfig) else Path(cfg_or_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=_BUSY_TIMEOUT_MS / 1000, isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
        _enable_wal(conn)
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA foreign_keys = ON")
        if conn.execute("PRAGMA user_version").fetchone()[0] < 5:
            with transaction(conn):
                # 在写锁内二次核对，避免多进程同时迁移旧库。
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                if version < 2:
                    for statement in _SCHEMA.split(";"):
                        if statement.strip():
                            conn.execute(statement)
                    conn.execute("ALTER TABLE documents ADD COLUMN valid_until TEXT DEFAULT ''")
                    conn.execute("ALTER TABLE documents ADD COLUMN related_ids_json TEXT NOT NULL DEFAULT '[]'")
                    # 首次同步重读旧 Markdown 元数据，全文索引和访问统计原位保留。
                    conn.execute("UPDATE documents SET file_mtime_ns = -1")
                if version < 3:
                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS project_search_hits (
                            doc_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
                            last_hit TEXT NOT NULL
                        )
                    """)
                if version < 4:
                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS document_links (
                            src_id    TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                            dst_id    TEXT NOT NULL,
                            link_type TEXT NOT NULL,
                            raw_ref   TEXT NOT NULL DEFAULT '',
                            PRIMARY KEY (src_id, dst_id, link_type)
                        )
                    """)
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_document_links_dst ON document_links(dst_id)")
                if version < 5:
                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS embedding_cache_profile (
                            singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                            model_key TEXT NOT NULL,
                            dim INTEGER NOT NULL CHECK (dim > 0)
                        )
                    """)
                    # 首次同步重算受围栏解析修正影响的边，旧向量暂留，待下次构建替换。
                    conn.execute("UPDATE documents SET file_mtime_ns = -1")
                    conn.execute("PRAGMA user_version = 5")
    except BaseException:
        conn.close()
        raise
    return conn


@contextmanager
def open_db(cfg_or_path: AppConfig | str | Path) -> Iterator[sqlite3.Connection]:
    """打开已初始化的连接，退出上下文时关闭连接。"""
    conn = connect_db(cfg_or_path)
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def transaction(conn: sqlite3.Connection, *, immediate: bool = True) -> Iterator[None]:
    """管理读写事务，已有事务时以保存点隔离当前操作。"""
    if conn.in_transaction:
        conn.execute("SAVEPOINT memory_index_tx")
        try:
            yield
        except BaseException:
            conn.execute("ROLLBACK TO memory_index_tx")
            raise
        finally:
            conn.execute("RELEASE memory_index_tx")
        return

    conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
    try:
        yield
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
