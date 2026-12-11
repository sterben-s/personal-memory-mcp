"""中文词法召回、可选语义召回及融合排序。"""

from __future__ import annotations

import heapq
import json
import logging
import math
import sqlite3
from datetime import datetime
from itertools import chain

from personal_memory.config import AppConfig
from personal_memory.index import embeddings
from personal_memory.index.db import open_db, transaction
from personal_memory.index.indexer import sync_index
from personal_memory.index.tokenizer import build_fts_query, tokenize_text
from personal_memory.models import CHINA_TZ, PROJECT_SLUG_PREFIX_LEN, SearchHit, is_expired, normalize_project_name
from personal_memory.storage.markdown_io import slugify_filename

__all__ = ["resolve_project_filter", "search_memories"]

_HIT_COLUMNS = """
    d.id, d.rel_path, d.bucket, d.title, d.summary, d.tier, d.status, d.project,
    d.salience, d.tags_json, COALESCE(a.hit_count, 0) AS hit_count, d.valid_until,
    memory_expired(d.valid_until) AS is_expired,
    (d.bucket = 'episodic' AND memory_expired(d.valid_until)) AS expired_episode
"""
_STATS_JOIN = "LEFT JOIN access_stats AS a ON a.doc_id = d.id"
_ACTIVE_FILTER = "(d.bucket IN ('core', 'projects', 'episodic', 'daily', 'inbox') AND d.status = 'active')"
_ARCHIVE_FILTER = "d.bucket = 'archive'"
_LOG = logging.getLogger(__name__)


def _semantic_rows(
    conn: sqlite3.Connection, cfg: AppConfig, query: str, scope: str, params: tuple[str, ...], limit: int,
    backend: embeddings.EmbeddingBackend | None,
) -> list[sqlite3.Row]:
    settings = cfg.embedding
    if not (settings.enabled or backend is not None) or not math.isfinite(settings.vector_weight) or settings.vector_weight <= 0:
        return []
    model_key = embeddings.embedding_model_key(cfg, backend)
    rows = conn.execute(f"""
        SELECT {_HIT_COLUMNS}, e.vector_blob, e.dim FROM document_embeddings AS e
        JOIN documents AS d ON d.id = e.doc_id {_STATS_JOIN}
        WHERE e.model_name = ? AND e.content_sha256 = d.content_sha256 AND {embeddings.USABLE_VECTOR} AND {scope}
        ORDER BY d.id
    """, (model_key, *params))
    first = rows.fetchone()
    if first is None:
        return []

    try:
        backend = backend if backend is not None else embeddings.create_embedding_backend(cfg)
        vector = backend.embed_query(query[:settings.max_chars])
        scores = embeddings.cosine_scores(vector, (
            (row, row["vector_blob"]) for row in chain((first,), rows) if row["dim"] == len(vector)
        ))
        ranked = heapq.nlargest(limit, ((row, score) for row, score in scores if score >= settings.min_score),
                               key=lambda item: item[1])
        return [row for row, _ in ranked]
    except Exception as exc:
        _LOG.warning("语义检索不可用（%s），已回退到全文检索。", type(exc).__name__)
        return []


def _match_rows(
    conn: sqlite3.Connection,
    table: str,
    rank: str,
    expression: str,
    scope: str,
    params: tuple[str, ...],
    limit: int,
) -> list[sqlite3.Row]:
    """在召回路内先过滤存储层级，再按相关度取候选。"""
    return conn.execute(
        f"""
        SELECT {_HIT_COLUMNS}
        FROM {table} JOIN documents AS d ON d.id = {table}.doc_id
        {_STATS_JOIN}
        WHERE {table} MATCH ? AND {scope}
        ORDER BY expired_episode, {rank}, d.id
        LIMIT ?
        """,
        (expression, *params, limit),
    ).fetchall()


def _short_query_rows(
    conn: sqlite3.Connection, query: str, scope: str, params: tuple[str, ...], limit: int
) -> list[sqlite3.Row]:
    """两路均未召回时，对短查询执行字面子串匹配。"""
    literal = query.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")
    pattern = f"%{literal}%"
    return conn.execute(
        rf"""
        SELECT {_HIT_COLUMNS}
        FROM documents AS d {_STATS_JOIN}
        WHERE {scope} AND (d.title LIKE ? ESCAPE '\' OR d.body LIKE ? ESCAPE '\')
        ORDER BY expired_episode, (d.title LIKE ? ESCAPE '\') DESC, d.id
        LIMIT ?
        """,
        (*params, pattern, pattern, pattern, limit),
    ).fetchall()


def _snippet(row: sqlite3.Row, max_chars: int) -> str:
    """从预计算摘要生成单行片段并严格限制字符数。"""
    if max_chars <= 0:
        return ""
    text = " ".join((row["summary"] or row["title"]).split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def resolve_project_filter(conn: sqlite3.Connection, project: str, *, active_cards_only: bool = False) -> str:
    """优先保留完整归属；定位项目卡时，只检查活跃项目卡是否有精确归属。"""
    name = normalize_project_name(project)
    if not name or len(name) > PROJECT_SLUG_PREFIX_LEN:
        return name
    legacy = slugify_filename(name).lower()
    if legacy == name or len(legacy) > PROJECT_SLUG_PREFIX_LEN:
        return name
    scope = " AND bucket = 'projects' AND status = 'active'" if active_cards_only else ""
    exact = conn.execute(f"SELECT 1 FROM documents WHERE project = ?{scope} LIMIT 1", (name,)).fetchone()
    # 不需要额外探测旧 slug 是否存在，筛选缺失的归属自然返回空集。
    return name if exact else legacy


def search_memories(
    cfg: AppConfig,
    query: str,
    top_k: int = 5,
    project: str = "",
    tier_filter: str = "",
    include_archive: bool = False,
    only_archive: bool = False,
    *,
    bucket: str = "",
    exact_project: bool = False,
    embedding_backend: embeddings.EmbeddingBackend | None = None,
) -> list[SearchHit]:
    """同步索引后融合词法与可选的语义召回，并保留原业务排序。"""
    query = query.replace("\x00", " ").strip()
    if not query or top_k <= 0:
        return []

    if only_archive:
        scope = _ARCHIVE_FILTER
    elif include_archive:
        scope = f"({_ACTIVE_FILTER} OR {_ARCHIVE_FILTER})"
    else:
        scope = _ACTIVE_FILTER
    params: tuple[str, ...] = ()
    if tier_filter:
        scope += " AND d.tier = ?"
        params = (tier_filter,)
    if bucket:
        scope += " AND d.bucket = ?"
        params += (bucket,)

    tokens = tokenize_text(query)
    rank = "bm25(documents_fts, 0.0, 5.0, 3.0, 1.0)"
    long_query = sum(not c.isspace() for c in query) >= 3
    limit = top_k * 4
    sync_index(cfg)
    with open_db(cfg) as conn, transaction(conn, immediate=False):
        if project and exact_project:
            project = resolve_project_filter(conn, project, active_cards_only=(bucket == "projects"))
            if project:
                scope += " AND d.project = ?"
                params += (project,)
        now = datetime.now(CHINA_TZ)
        conn.create_function("memory_expired", 1, lambda deadline: is_expired(deadline, now), deterministic=True)
        fts: dict[str, sqlite3.Row] = {}
        if tokens:
            rows = _match_rows(conn, "documents_fts", rank, build_fts_query(tokens, "AND"), scope, params, limit)
            fts.update((row["id"], row) for row in rows)
            if len(fts) < top_k and len(set(tokens)) > 1:
                rows = _match_rows(conn, "documents_fts", rank, build_fts_query(tokens, "OR"), scope, params, limit)
                for row in rows:
                    if len(fts) == limit:
                        break
                    fts.setdefault(row["id"], row)

        trigram: list[sqlite3.Row] = []
        fallback: list[sqlite3.Row] = []
        if long_query:
            phrase = build_fts_query([query], "AND")
            trigram = _match_rows(conn, "documents_trigram", "bm25(documents_trigram)", phrase, scope, params, limit)
        vector_scope, vector_params = scope, params
        if project and not exact_project:
            vector_scope += " AND d.project = ?"
            vector_params += (project,)
        semantic = _semantic_rows(conn, cfg, query, vector_scope, vector_params, max(top_k * 6, 30), embedding_backend)
        if not long_query and not fts and not trigram:
            fallback = _short_query_rows(conn, query, scope, params, limit)

    # 保留原双路的常数和权重，向量路使用其独立配置。
    candidates = {row["id"]: row for row in fallback}
    rrf: dict[str, float] = {}
    for rows, weight, rrf_k in ((fts.values(), 1.0, 60), (trigram, 0.7, 60),
                               (semantic, cfg.embedding.vector_weight, max(0, cfg.embedding.rrf_k))):
        for rank, row in enumerate(rows, start=1):
            doc_id = row["id"]
            candidates.setdefault(doc_id, row)
            rrf[doc_id] = rrf.get(doc_id, 0.0) + weight / (rrf_k + rank)

    scores: dict[str, float] = {}
    for doc_id, row in candidates.items():
        same_project = bool(project) and row["project"] == project
        scores[doc_id] = rrf.get(doc_id, 0.0) * (
            1 + 0.15 * row["salience"] + 0.15 * same_project + 0.05 * math.log1p(row["hit_count"])
        )
        if row["expired_episode"]:
            scores[doc_id] *= 0.1

    hits: list[SearchHit] = []
    literal_order = {row["id"]: rank for rank, row in enumerate(fallback)}
    ordered = sorted(scores, key=lambda doc_id: (
        candidates[doc_id]["expired_episode"], literal_order.get(doc_id, len(literal_order)), -scores[doc_id],
    ))
    for doc_id in ordered[:top_k]:
        row = candidates[doc_id]
        hits.append(
            SearchHit(
                id=doc_id,
                rel_path=row["rel_path"],
                bucket=row["bucket"],
                title=row["title"],
                tier=row["tier"],
                status=row["status"],
                project=row["project"],
                salience=row["salience"],
                score=scores[doc_id],
                snippet=_snippet(row, cfg.search.snippet_max_chars),
                hit_count=row["hit_count"],
                tags=json.loads(row["tags_json"]),
                valid_until=row["valid_until"] or "",
                is_expired=bool(row["is_expired"]),
            )
        )
    return hits
