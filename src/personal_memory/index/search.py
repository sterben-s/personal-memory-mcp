"""中文词法召回、可选语义召回及融合排序。"""

from __future__ import annotations

import heapq
import json
import logging
import math
import re
import sqlite3
from contextlib import contextmanager, nullcontext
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

__all__ = ["is_explicit_change", "is_explicit_note", "project_sources", "resolve_project_alias",
           "resolve_project_filter", "search_memories"]

_HIT_COLUMNS = """
    d.id, d.rel_path, d.bucket, d.title, d.summary, d.tier, d.status, d.project,
    d.salience, d.tags_json, COALESCE(a.hit_count, 0) AS hit_count, d.valid_until, d.updated_at, d.content_sha256, d.file_mtime_ns,
    d.supersedes_json,
    memory_expired(d.valid_until) AS is_expired,
    (d.bucket = 'episodic' AND memory_expired(d.valid_until)) AS expired_episode
"""
_STATS_JOIN = "LEFT JOIN access_stats AS a ON a.doc_id = d.id"
_ACTIVE_FILTER = "(d.bucket IN ('core', 'projects', 'episodic', 'daily', 'inbox') AND d.status = 'active')"
_ARCHIVE_FILTER = "d.bucket = 'archive'"
_LOG = logging.getLogger(__name__)

# 所有召回路共用，必须在各自的候选截取之前应用。旧容器可能保留原大小写且没有微信元数据。
CONTAINERS = ('wechat-work', 'wechat-personal')
OUTSIDE_CONTAINERS = "d.project COLLATE NOCASE NOT IN ('wechat-work','wechat-personal')"
ORDINARY_SCOPE = f"""(d.bucket NOT IN ('episodic','inbox') OR (
    {OUTSIDE_CONTAINERS} AND d.source_agent <> 'wechat' AND NOT EXISTS (
        SELECT 1 FROM entity_links wx WHERE wx.doc_id=d.id AND wx.kind='project' AND wx.channel<>'ordinary'
    )))"""

# 来源反查和按人反查都须核对仍然存在的唯一目标。不能用正文 Wiki 引用补路由。
ROUTED_SCOPE = """(d.bucket='episodic' AND d.status='active' AND NOT memory_expired(d.valid_until)
    AND EXISTS (SELECT 1 FROM entity_links s WHERE s.doc_id=d.id AND s.kind='source_project'
                AND s.entity_key='wechat-work' AND s.channel='work_routed')
    AND EXISTS (SELECT 1 FROM document_links l JOIN documents p ON p.id=l.dst_id
                JOIN entity_links pe ON pe.doc_id=p.id AND pe.kind='project' AND pe.entity_key=p.project
                WHERE l.src_id=d.id AND l.link_type='related' AND p.bucket='projects'
                  AND p.project=d.project AND p.status='active' AND p.tier<>'cold' AND NOT memory_expired(p.valid_until)
                  AND NOT EXISTS (SELECT 1 FROM documents other INDEXED BY idx_docs_project
                                  WHERE other.project=p.project AND other.bucket='projects'
                                    AND other.status='active' AND other.id<>p.id)))"""


def normalize_search_project(project: str) -> str:
    """仅微信保留容器名忽略大小写，业务项目沿用精确身份。"""
    name = normalize_project_name(project)
    folded = name.casefold()
    return folded if folded in CONTAINERS else name


def _semantic_rows(
    conn: sqlite3.Connection, cfg: AppConfig, query: str, scope: str, params: tuple[str, ...], limit: int,
    backend: embeddings.EmbeddingBackend | None,
    similarities: dict[str, float],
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
        similarities.update((row["id"], float(score)) for row, score in ranked)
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
    # 仅内部筛选使用。融合名次不代表相似度，普通搜索的序列化协议保持不变。
    similarity: float | None = None
    source_kind: str = ""
    file_mtime_ns: int = 0
    manual_correction: bool = False
    topic_anchor: str = ""
    decision_text: str = ""

    def to_dict(self) -> dict:
        result = {**SearchHit.to_dict(self), "matched_excerpt": self.matched_excerpt,
                  "match_offset": self.match_offset, "match_reason": self.match_reason, "updated_at": self.updated_at}
        if self.source_kind:
            result["source_kind"] = self.source_kind
        if self.source_projects:
            result["source_projects"] = list(self.source_projects)
        return result


_GENERIC = frozenset("用户 希望 需要 什么 哪些 怎么 如何 一下 比较 合适 选择 偏好 喜欢 个人 处理 之前 现在 这次 应该 "
                     "安排 考虑 帮忙 相关 有哪些 注意 要求 哪个 是否 可以 时候 方案 记录 具体 情况".split())

_CHANGE = re.compile(r"改用|改为|换成|改成|调整为|变更为|不再|取消|统一用|统一使用|决定用|确定用|只用|仅用|只使用|仅使用"
                     r"|(?:以后|今后)(?:都|一律)(?:装|用|使用|采用)")
_CHECK_VALUE = re.compile(r"还是用|还用|仍然用|仍用|继续用")
_UNSETTLED = re.compile(
    r"是否|要不要|建议|考虑|待定|假如|如果|可能|拟议|[?？]|[不未别](?:要|再)?(?:改|换|调整|变更|取消|只用)"
    r"|本次|这次|这批|本批|今天(?!起|开始)|未决定|仅限|临时|暂时|暂用|照旧|恢复原"
    r"|(?:会议|例会|开会|会期|日程|时间)(?:现|已|将)?(?:改为|改成|调整为|变更为|取消)"
)
_SCHEDULE_OBJECT = re.compile(r"会议|例会|会期|日程|时间|地点|位置|房间|会议室|会场|场地")


def is_explicit_note(root: Path, rel_path: str, content_sha256: str) -> bool:
    """只认证当前索引版本的主动入箱来源。状态、有效期及归属由查询限定。"""
    path = root / rel_path
    if path.parent != root / "inbox" / "pending" or re.match(r"^\d{8}-\d{6}-harvest-", path.name):
        return False
    try:
        return _decision_origin(path, rel_path, content_sha256, "inbox")
    except (OSError, RuntimeError, ValueError):
        return False


@lru_cache(maxsize=1024)
def _decision_origin(path: Path, rel_path: str, content_sha256: str, bucket: str) -> bool:
    # 仅缓存同一内容指纹的解析结果。瞬时读取失败或并发改写后允许重试。
    if path.resolve() != path:
        raise ValueError("记忆文件不能指向链接。")
    doc, digest = parse_markdown_file(path, rel_path, bucket)
    if digest != content_sha256:
        raise ValueError("记忆文件与检索快照不一致。")
    if bucket == "episodic":
        # 月度合并也有 supersedes，不能据此推断为人工纠错。
        return bool(doc.supersedes) and doc.extra_meta.get("evidence_kind") == "manual_correction"
    return (doc.extra_meta.get("kind") == "explicit_note"
            and "event_time" not in doc.extra_meta and "project_from_path" not in doc.extra_meta)


def _specific_terms(tokens: list[str]) -> set[str]:
    return {t.casefold() for t in tokens if len(t) >= 2 and t not in _GENERIC}


def _lexical(terms: set[str], evidence: str) -> int:
    """重叠分词只算一次，避免长复合词在弱相关候选中重复计票。"""
    matched = {term for term in terms if term in evidence}
    return sum(len(term) for term in matched if not any(term != other and term in other for other in matched))


def is_explicit_change(text: str) -> bool:
    """判断正文是否明确改口。仅用于排序，不证明来源或永久有效性。"""
    change = _CHANGE.search(text)
    if change is None or _UNSETTLED.search(text):
        return False
    # 会议安排和空间位置属于短时事项。按变更对象判断，避免把主题词相同的安排抢成长期结论。
    return _SCHEDULE_OBJECT.search(text[:change.start()]) is None


def _change_matches(text: str, terms: set[str], required: int) -> bool:
    """限定语看全文，主题覆盖只计改口所在的句子。"""
    return is_explicit_change(text) and any(
        _CHANGE.search(sentence) and _lexical(terms, sentence.casefold()) >= required
        for sentence in re.split(r"[。！？；;!\n]", text)
    )


def _decision_terms(question: str, terms: set[str]) -> set[str]:
    """核对某个改法时，前面已有具体主题，后面的猜测值不能替旧依据加分。"""
    marker = _CHECK_VALUE.search(question) or _CHANGE.search(question)
    if marker:
        topic = question[:marker.start()].casefold().strip()
        if topic in terms or _lexical(terms, topic) >= 4:
            return {t for t in terms if t in topic}
    return terms


def _decision_minimum(terms: set[str], context: str, project: str) -> int:
    """仅在项目内、问题明确点出完整短主题时放宽门槛。"""
    if project and len(terms) == 1:
        topic = next(iter(terms))
        clean = context.casefold().strip(" ？?").strip()
        if clean == topic:
            return min(4, len(topic))
        for marker in (_CHECK_VALUE, _CHANGE):
            match = marker.search(clean)
            if match and clean[:match.start()].strip() == topic:
                return min(4, len(topic))
    return 4


def _decision_rows(conn: sqlite3.Connection, root: Path, terms: set[str], scope: str,
                   params: tuple[str, ...], minimum: int) -> list[sqlite3.Row]:
    """正文召回单独保留主动记录与正式更正，避免精确匹配旧值的候选挤占名额。"""
    topic_score = _lexical(terms, " ".join(terms))
    if topic_score < minimum:
        return []

    def relevance(bucket, rel, digest, body, anchor_id):
        if bucket == "inbox":
            if not is_explicit_note(root, rel, digest):
                return 0
        elif bucket == "episodic":
            path = root / rel
            try:
                if not path.is_relative_to(root / bucket) or not _decision_origin(path, rel, digest, bucket):
                    return 0
            except (OSError, RuntimeError, ValueError):
                return 0
        else:
            return 0
        # 保留同段主题命中要求，是否已决定则看完整正文，包括后续段落的限定语。
        score = max((_lexical(terms, line.casefold()) for line in body.splitlines()), default=0)
        if anchor_id:
            return topic_score
        return score + 0.5 * (bucket == "inbox" and _change_matches(body, terms, score))

    def anchor_match(body):
        # 只用同段正文中的完整主题。旧值本身（如“纸袋”）不能单独作为短主题。
        folded = body.casefold()
        if minimum < 4:
            return int(folded.startswith(next(iter(terms))))
        return int(any(all(t in line for t in terms) for line in folded.splitlines()))

    conn.create_function("decision_relevance", 5, relevance, deterministic=True)
    conn.create_function("anchor_match", 1, anchor_match, deterministic=True)
    expression = "body_seg : (" + build_fts_query(sorted(terms), "OR") + ")"
    anchor_query = "body_seg : (" + build_fts_query(sorted(terms), "AND") + ")"
    # 从全文命中的旧卡沿同项目反向链接找现行卡。只传旧卡号，范围、来源和有效期仍核验现行卡。
    return conn.execute(f"""
        WITH RECURSIVE replacements(id, project, depth, anchor_id) AS (
            SELECT d.id, d.project, 0, d.id FROM documents_fts JOIN documents d ON d.id = documents_fts.doc_id
            WHERE documents_fts MATCH ? AND d.status = 'superseded' AND anchor_match(d.body)
            UNION
            SELECT d.id, d.project, r.depth + 1, r.anchor_id FROM replacements r
            JOIN document_links l ON l.dst_id = r.id AND l.link_type = 'supersedes'
            JOIN documents d ON d.id = l.src_id AND d.project = r.project
            WHERE r.depth < 8 AND d.bucket = 'episodic' AND d.status IN ('active','superseded')
        ), candidates(id, anchor_id) AS (
            SELECT doc_id, NULL FROM documents_fts WHERE documents_fts MATCH ?
            UNION ALL SELECT id, anchor_id FROM replacements WHERE depth > 0
        ), decisions AS (
            SELECT {_HIT_COLUMNS}, c.anchor_id,
                   decision_relevance(d.bucket, d.rel_path, d.content_sha256, d.body, c.anchor_id) AS relevance
            FROM (SELECT id, max(anchor_id) AS anchor_id FROM candidates GROUP BY id) c
            JOIN documents AS d ON d.id = c.id {_STATS_JOIN}
            WHERE {scope} AND d.status = 'active' AND NOT memory_expired(d.valid_until)
              AND (d.bucket = 'inbox' OR (d.bucket = 'episodic' AND d.supersedes_json != '[]'))
        ), ranked AS (
            SELECT *, row_number() OVER (PARTITION BY bucket ORDER BY relevance DESC,
                updated_at DESC, file_mtime_ns DESC, id) AS position FROM decisions WHERE relevance >= ?
        ) SELECT * FROM ranked WHERE position <= 3
    """, (anchor_query, expression, *params, minimum)).fetchall()


def _version(hit: _LocatedHit) -> tuple[datetime, int]:
    # Markdown 时间只精确到秒，同秒写入用文件时间破同分。
    try:
        dt = datetime.fromisoformat(hit.updated_at)
        return (dt if dt.tzinfo else dt.replace(tzinfo=CHINA_TZ), hit.file_mtime_ns)
    except ValueError:
        return (datetime.min.replace(tzinfo=CHINA_TZ), 0)


def _correction_topic_anchor(conn: sqlite3.Connection, row: sqlite3.Row) -> str:
    """开场没有检索词，沿更正链取同项目旧正文定位主题。旧标题和旧值均不作为新结论。"""
    try:
        pending = list(json.loads(row["supersedes_json"]))
    except (TypeError, ValueError):
        return ""
    seen: set[str] = set()
    parts: list[str] = []
    while pending and len(seen) < 8:
        doc_id = pending.pop(0)
        if not isinstance(doc_id, str) or doc_id in seen:
            continue
        seen.add(doc_id)
        source = conn.execute(
            "SELECT body, project, supersedes_json FROM documents WHERE id = ? AND status = 'superseded'", (doc_id,)
        ).fetchone()
        if source is None or source["project"] != row["project"]:
            continue
        parts.append(source["body"])
        try:
            pending.extend(json.loads(source["supersedes_json"]))
        except (TypeError, ValueError):
            continue
    return "\n".join(parts)


def _decision_order(hits: list[_LocatedHit], terms: set[str], context: str = "") -> tuple[str | None, set[str]]:
    """只在同项目的具体正文线索间比较。返回优先改口及弱于现有正式依据的待核记录。"""
    if not hits or not any(h.bucket == "inbox" or h.manual_correction for h in hits):
        return None, set()
    peers = [h for h in hits if h.project == hits[0].project]
    minimum = _decision_minimum(terms, context, hits[0].project)
    coverage = {h.id: max(_lexical(terms, h.snippet.casefold()),
                          _lexical(terms, h.topic_anchor.casefold())) for h in peers}
    formal = [h for h in peers if h.bucket in ("core", "projects", "episodic")
              and not h.is_expired and coverage[h.id] >= minimum]
    current = max(formal, key=lambda h: (coverage[h.id], _version(h), h.manual_correction), default=None)
    # 共同长前缀不能压过更完整的主题（如同一展品的运输保险与运输包装）。
    weaker = {h.id for h in formal if h.manual_correction and h is not current}
    changes = []
    for hit in peers:
        if hit.bucket != "inbox":
            continue
        change = hit.source_kind and not hit.is_expired and _change_matches(
            hit.decision_text or hit.snippet, terms, coverage[hit.id],
        )
        if current:
            gap = coverage[hit.id] - coverage[current.id]
            if hit.is_expired or gap < 0 or (gap == 0 and (not change or _version(hit) < _version(current))):
                weaker.add(hit.id)
                continue
        if change and coverage[hit.id] >= minimum:
            changes.append(hit)
    if changes:
        return max(changes, key=lambda h: (coverage[h.id], _version(h))).id, weaker
    return (current.id if current and current.manual_correction else None), weaker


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


def project_sources(cfg: AppConfig, conn: sqlite3.Connection, project: str, *,
                    resolved: str | None = None) -> dict[str, tuple[str, ...]]:
    """保留原名命中，仅在普通项目过滤允许回退时兼容旧 slug。"""
    name = normalize_project_name(project)
    if not name:
        return {}
    names = {name, resolved if resolved is not None else resolve_project_filter(conn, name)}
    rows = conn.execute("""SELECT s.doc_id, s.entity_key FROM entity_links s WHERE s.kind='source_project'
        AND s.doc_id IN (SELECT e.doc_id FROM entity_links e INDEXED BY idx_entity_lookup
                         CROSS JOIN documents d ON d.id=e.doc_id
                         WHERE e.kind='source_project' AND e.entity_key IN (SELECT value FROM json_each(?))
                         AND d.project='' AND d.bucket='episodic' AND d.status='active')
        ORDER BY s.doc_id,s.entity_key""", (json.dumps(sorted(names)),))
    matches: dict[str, list[str]] = {}
    for key, source in rows:
        matches.setdefault(key, []).append(source)
    return {key: tuple(values) for key, values in matches.items()}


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
    snapshot: sqlite3.Connection | None = None,
    activation_snapshot: sqlite3.Connection | None = None,
    subject_pattern: re.Pattern[str] | None = None,
) -> list[SearchHit]:
    """同步索引后融合词法与可选的语义召回，并保留原业务排序。"""
    if snapshot is not None and activation_snapshot is not None:
        raise ValueError('普通检索和前瞻检索不能同时指定快照。')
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
    if activation_snapshot is not None:
        scope += " AND NOT memory_expired(d.valid_until)"
        if subject_pattern is not None:
            activation_snapshot.create_function(
                "activation_subject", 1, lambda body: int(bool(subject_pattern.search(body))), deterministic=True,
            )
            scope += " AND activation_subject(d.body)"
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
    existing = activation_snapshot if activation_snapshot is not None else snapshot
    requested = normalize_search_project(project) if exact_project else ''
    container = requested in CONTAINERS
    if activation_snapshot is not None and container:
        # 显式容器只核验本地活跃情景正文，旧卡可能没有渠道边。先排除原片再分配候选名额。
        scope += " AND d.bucket='episodic' AND d.status='active' AND d.tier<>'cold' AND d.project=? COLLATE NOCASE"
        params += (requested,)
        project = requested
    elif not only_archive and (activation_snapshot is not None or (requested and not container)):
        scope += f' AND {ORDINARY_SCOPE}'
    with (_search_snapshot(cfg) if existing is None else nullcontext(existing)) as conn:
        sources = {}
        if activation_snapshot is not None:
            # 项目时间线含已作废的历史标题与正文。先验现况，再分配各路候选名额。
            terms = {t.casefold() for t in tokens if len(t) >= 2}

            def matches_current(body: str) -> int:
                current = body.partition("\n")[0].removeprefix("> 当前现况：").casefold()
                return int(any(t in current for t in terms))

            conn.create_function("activation_current", 1, matches_current, deterministic=True)
            scope += " AND (d.bucket != 'projects' OR activation_current(d.body))"
        if project and exact_project and not (activation_snapshot is not None and container):
            project = resolve_project_filter(conn, requested, active_cards_only=(bucket == "projects"))
            if project:
                if not only_archive and bucket in ("", "episodic"):
                    sources = project_sources(cfg, conn, requested, resolved=project)
                extra_ids = list(sources)
                if not only_archive and bucket in ("", "projects"):
                    primary = resolve_project_alias(cfg, conn, requested)
                    if primary is not None:
                        extra_ids.append(primary["id"])
                scope += " AND (d.project = ? COLLATE NOCASE" if container else " AND (d.project = ?"
                params += (project,)
                if extra_ids:
                    scope += " OR d.id IN (SELECT value FROM json_each(?))"
                    params += (json.dumps(extra_ids),)
                if requested == 'wechat-work' and not only_archive and activation_snapshot is None:
                    scope += f' OR {ROUTED_SCOPE}'
                scope += ")"
        now = datetime.now(CHINA_TZ)
        conn.create_function("memory_expired", 1, lambda deadline: is_expired(deadline, now), deterministic=True)
        root = cfg.memory_repo.resolve()
        specific = _decision_terms(query, _specific_terms(tokens))
        decisions = []
        if not only_archive and bucket in ("", "inbox", "episodic"):
            minimum = _decision_minimum(specific, query, project if exact_project else "")
            decisions = _decision_rows(conn, root, specific, scope, params, minimum)
        corrections = {row["id"]: row["anchor_id"] for row in decisions if row["bucket"] == "episodic"}
        if activation_snapshot is not None:
            # 前瞻只从独立的正文召回路接纳入箱候选，原片与标题向量不能混入。
            scope += " AND d.bucket IN ('core','projects','episodic')"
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
        similarities: dict[str, float] = {}
        semantic = _semantic_rows(conn, cfg, query, vector_scope, vector_params, max(top_k * 6, 30),
                                  embedding_backend, similarities)
        if not long_query and not fts and not trigram:
            fallback = _short_query_rows(conn, query, scope, params, limit)

        for row in decisions:
            fts.setdefault(row["id"], row)
        ranked = _rank_rows(cfg, project, fts, trigram, fallback, semantic)
        lexical = set(fts) | {row["id"] for row in (*trigram, *fallback)}
        hits: list[_LocatedHit] = []
        size = max(0, cfg.search.snippet_max_chars)
        reserved = {row["id"] for row in decisions}
        # 普通搜索保留原片可查。若其排在前面，截断前额外比较最靠前的正式依据。
        if any(row["bucket"] == "inbox" or row["id"] in corrections for row, _ in ranked[:top_k]):
            formal = next((row for row, _ in ranked if row["bucket"] in ("core", "projects", "episodic")
                           and row["id"] not in corrections and not row["is_expired"]), None)
            if formal:
                reserved.add(formal["id"])
        for i, (row, score) in enumerate(ranked):
            if i >= top_k and row["id"] not in reserved:
                continue
            # 只补取最终候选和少量待核记录的正文，不加载整个向量候选集。
            body = conn.execute("SELECT body FROM documents WHERE id = ?", (row["id"],)).fetchone()[0]
            tags = json.loads(row["tags_json"])
            explicit = row["bucket"] == "inbox" and is_explicit_note(root, row["rel_path"], row["content_sha256"])
            topic_anchor = ""
            if anchor_id := corrections.get(row["id"]):
                topic_anchor = conn.execute("SELECT body FROM documents WHERE id = ?", (anchor_id,)).fetchone()[0]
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
                source_projects=sources.get(row["id"], ('wechat-work',) if requested == 'wechat-work'
                                            and row['project'].casefold() != project and row['bucket'] == 'episodic'
                                            and not only_archive else ()),
                similarity=similarities.get(row["id"]), file_mtime_ns=row["file_mtime_ns"],
                source_kind="explicit_note" if explicit else "", manual_correction=row["id"] in corrections,
                topic_anchor=topic_anchor, decision_text=body,
            ))
        # 未限定项目时，首条候选的项目名不能替查询开放短主题优先级。
        preferred, weaker = _decision_order(hits, specific, query if exact_project and project else "")
        if preferred or weaker:
            hits.sort(key=lambda h: (h.id != preferred, h.id in weaker))
        return hits[:top_k]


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
