"""中文词法召回、可选语义召回及融合排序。"""

from __future__ import annotations

import heapq
import json
import logging
import math
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from itertools import chain
from pathlib import Path

from personal_memory.config import AppConfig
from personal_memory.index import embeddings
from personal_memory.index.db import open_db, transaction
from personal_memory.index.indexer import sync_index
from personal_memory.index.tokenizer import build_fts_query, tokenize_text
from personal_memory.models import CHINA_TZ, PROJECT_SLUG_PREFIX_LEN, SearchHit, is_expired, normalize_project_name
from personal_memory.storage.markdown_io import parse_markdown_file, slugify_filename
from personal_memory.storage.repo import project_note_rel_path

__all__ = ["project_sources", "resolve_project_alias", "resolve_project_filter", "search_memories"]

_HIT_COLUMNS = """
    d.id, d.rel_path, d.bucket, d.title, d.summary, d.tier, d.status, d.project,
    d.salience, d.tags_json, COALESCE(a.hit_count, 0) AS hit_count, d.valid_until, d.updated_at,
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


@dataclass(slots=True)
class _LocatedHit(SearchHit):
    """保留 SearchHit 接口，偏移按索引正文的 Unicode 字符计。"""

    matched_excerpt: str = ""
    match_offset: int = 0
    match_reason: str = ""
    updated_at: str = ""
    source_projects: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        result = {**SearchHit.to_dict(self), "matched_excerpt": self.matched_excerpt,
                  "match_offset": self.match_offset, "match_reason": self.match_reason, "updated_at": self.updated_at}
        if self.source_projects:
            result["source_projects"] = list(self.source_projects)
        return result


def _locate(body: str, title: str, tags: list[str], query: str, tokens: list[str],
            max_chars: int, semantic_only: bool) -> tuple[str, int, str]:
    """优先定位原文短语，再按同段命中的不同关键词选取上下文。"""
    phrase = re.compile(re.escape(query), re.IGNORECASE)
    match = phrase.search(body)
    if match:
        offset, width = match.start(), len(match[0])
    elif phrase.search(title):
        return "", 0, "标题"
    elif any(phrase.search(tag) for tag in tags):
        return "", 0, "标签"
    elif semantic_only:
        return "", 0, "语义"
    else:
        # jieba 同时给出长词和组成词。按不同词的覆盖量评分，避免重复单词刷高分数。
        terms = sorted(set(tokens), key=lambda t: (-len(t), t))[:32]
        best = 0
        for line in re.finditer(r"[^\n]+", body):
            matches = [m for term in terms if (m := re.search(re.escape(term), line[0], re.IGNORECASE))]
            score = sum(len(m[0]) for m in matches)
            if score > best:
                best = score
                offset, width = line.start() + matches[0].start(), len(matches[0][0])
        if not best:
            folded = title.casefold()
            return "", 0, "标题" if any(t.casefold() in folded for t in terms) else "标签"

    # 直接在原文上定位，避免大小写折叠或压缩空白造成字符位置偏移。
    size = max(0, max_chars)
    start = max(body.rfind("\n", 0, offset) + 1, offset - max(0, size - width) // 3)
    end = body.find("\n", offset + width, start + size)
    return body[start:end if end >= 0 else start + size], offset, "正文段落"


def resolve_project_filter(conn: sqlite3.Connection, project: str, *, active_cards_only: bool = False) -> str:
    """优先保留完整归属。已退役的精确项目卡不能回落到碰巧同名的 slug。"""
    name = normalize_project_name(project)
    if not name or len(name) > PROJECT_SLUG_PREFIX_LEN:
        return name
    legacy = slugify_filename(name).lower()
    if legacy == name or len(legacy) > PROJECT_SLUG_PREFIX_LEN:
        return name
    scope = " AND bucket = 'projects' AND status IN ('active', 'superseded')" if active_cards_only else ""
    exact = conn.execute(f"SELECT 1 FROM documents WHERE project = ?{scope} LIMIT 1", (name,)).fetchone()
    # 不需要额外探测旧 slug 是否存在，筛选缺失的归属自然返回空集。
    return name if exact else legacy


def resolve_project_alias(cfg: AppConfig, conn: sqlite3.Connection, project: str) -> sqlite3.Row | None:
    """只有已退役的项目卡可扩展范围，沿存储层验证过的链仅放行最终主卡。"""
    name = normalize_project_name(project)
    if not name:
        return None
    names = [name]
    if len(name) <= PROJECT_SLUG_PREFIX_LEN:
        legacy = slugify_filename(name).lower()
        if legacy != name:
            names.append(legacy)
    for candidate in names:
        cards = conn.execute("""SELECT status, rel_path FROM documents WHERE bucket = 'projects' AND project = ?
                                AND status IN ('active', 'superseded') LIMIT 2""", (candidate,)).fetchall()
        if not cards:
            continue
        if len(cards) != 1 or cards[0]["status"] != "superseded":
            return None
        try:
            # 手工命名的短项目卡可能与另一张卡共用 slug，不能从另一张卡开始追链。
            if len(candidate) <= PROJECT_SLUG_PREFIX_LEN:
                canonical = f"projects/{slugify_filename(candidate).lower()}.md"
                if cards[0]["rel_path"] != canonical and (cfg.memory_repo / canonical).exists():
                    return None
            path = project_note_rel_path(cfg.memory_repo, candidate)
        except (OSError, ValueError, RuntimeError):
            return None
        primary = conn.execute("""SELECT * FROM documents WHERE bucket = 'projects' AND status = 'active'
                                  AND rel_path = ?""", (path,)).fetchone()
        if primary is not None and not is_expired(primary["valid_until"]):
            return primary
        return None
    return None


@lru_cache(maxsize=1024)
def _read_sources(root: Path, rel: str, digest: str) -> tuple[str, ...]:
    """按当前索引的内容指纹缓存来源，Markdown 改写后自动失效。"""
    path = root / rel
    if path.resolve() != path or not path.is_relative_to(root / "episodic"):
        return ()
    doc, actual = parse_markdown_file(path, rel, "episodic")
    if digest != actual:
        raise ValueError("合并卡已变化，等待下一次索引同步。")
    sources = doc.extra_meta.get("source_projects")
    if not isinstance(sources, list) or not all(isinstance(s, str) and s.strip() for s in sources):
        return ()
    return tuple(sorted(set(sources)))


def project_sources(cfg: AppConfig, conn: sqlite3.Connection, project: str, *,
                    resolved: str | None = None) -> dict[str, tuple[str, ...]]:
    """保留原名命中，仅在普通项目过滤允许回退时兼容旧 slug。"""
    name = normalize_project_name(project)
    if not name:
        return {}
    names = {name, resolved if resolved is not None else resolve_project_filter(conn, name)}
    rows = conn.execute("""WITH candidates AS (
            SELECT id, rel_path, content_sha256, updated_at,
                   (supersedes_json != '[]' OR source_agent = 'monthly-dream') AS merged
            FROM documents WHERE bucket = 'episodic' AND status = 'active' AND project = ''
        ) SELECT * FROM candidates WHERE merged
          UNION ALL SELECT * FROM (SELECT * FROM candidates WHERE NOT merged ORDER BY updated_at DESC, id LIMIT 32)""")
    root = cfg.memory_repo.resolve()
    matches = {}
    for row in rows:
        try:
            sources = _read_sources(root, row["rel_path"], row["content_sha256"])
        except (OSError, RuntimeError, ValueError):
            continue
        if not names.isdisjoint(sources):
            matches[row["id"]] = sources
    return matches


@contextmanager
def _search_snapshot(cfg: AppConfig):
    """复用连接，增量同步结束后再开启一致的只读快照。"""
    with open_db(cfg) as conn:
        sync_index(cfg, conn=conn)
        with transaction(conn, immediate=False):
            yield conn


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
    with _search_snapshot(cfg) as conn:
        sources = {}
        if project and exact_project:
            requested = normalize_project_name(project)
            project = resolve_project_filter(conn, requested, active_cards_only=(bucket == "projects"))
            if project:
                if not only_archive and bucket in ("", "episodic"):
                    sources = project_sources(cfg, conn, requested, resolved=project)
                extra_ids = list(sources)
                if not only_archive and bucket in ("", "projects"):
                    primary = resolve_project_alias(cfg, conn, requested)
                    if primary is not None:
                        extra_ids.append(primary["id"])
                scope += " AND (d.project = ?"
                params += (project,)
                if extra_ids:
                    scope += " OR d.id IN (SELECT value FROM json_each(?))"
                    params += (json.dumps(extra_ids),)
                scope += ")"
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

        ranked = _rank_rows(cfg, project, fts, trigram, fallback, semantic)
        lexical = set(fts) | {row["id"] for row in (*trigram, *fallback)}
        hits: list[SearchHit] = []
        size = max(0, cfg.search.snippet_max_chars)
        for row, score in ranked[:top_k]:
            # 同一只读快照中仅为最终命中取正文，不把正文加载到向量候选集。
            body = conn.execute("SELECT body FROM documents WHERE id = ?", (row["id"],)).fetchone()[0]
            tags = json.loads(row["tags_json"])
            excerpt, offset, reason = _locate(body, row["title"], tags, query, tokens, size, row["id"] not in lexical)
            snippet = " ".join((excerpt or row["summary"] or row["title"]).split())
            if len(snippet) > size:
                snippet = snippet[:size - 1].rstrip() + "…" if size else ""
            hits.append(_LocatedHit(
                id=row["id"], rel_path=row["rel_path"], bucket=row["bucket"], title=row["title"],
                tier=row["tier"], status=row["status"], project=row["project"], salience=row["salience"],
                score=score, snippet=snippet, hit_count=row["hit_count"], tags=tags,
                valid_until=row["valid_until"] or "", is_expired=bool(row["is_expired"]),
                matched_excerpt=excerpt, match_offset=offset, match_reason=reason, updated_at=row["updated_at"],
                source_projects=sources.get(row["id"], ()),
            ))
        return hits


def _rank_rows(cfg: AppConfig, project: str, fts: dict[str, sqlite3.Row], trigram: list[sqlite3.Row],
               fallback: list[sqlite3.Row], semantic: list[sqlite3.Row]) -> list[tuple[sqlite3.Row, float]]:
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

    literal_order = {row["id"]: rank for rank, row in enumerate(fallback)}
    ordered = sorted(scores, key=lambda doc_id: (
        candidates[doc_id]["expired_episode"], literal_order.get(doc_id, len(literal_order)), -scores[doc_id],
    ))
    return [(candidates[doc_id], scores[doc_id]) for doc_id in ordered]
