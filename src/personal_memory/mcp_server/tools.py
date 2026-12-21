"""跨端记忆工具的业务逻辑与响应预算。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4
from typing import Any

from personal_memory.config import AppConfig
from personal_memory.harvest.base import infer_project_slug
from personal_memory.harvest.redactor import redact_text
from personal_memory.index import (
    count_pending_proposals,
    get_document_row,
    list_active_projects,
    list_core_documents,
    open_db,
    record_access,
    search_memories,
    sync_index,
    transaction,
    upsert_document,
)
from personal_memory.index import graph_query, search
from personal_memory.entity_meta import safe_label
from personal_memory.index.embeddings import refresh_after_write
from personal_memory.index.indexer import record_project_search_hits
from personal_memory.index.links import get_document_links
from personal_memory.index.search import (
    is_explicit_change, is_explicit_note, project_sources, resolve_project_alias, resolve_project_filter,
)
from personal_memory.models import (
    CHINA_TZ, PROJECT_SLUG_PREFIX_LEN, MemoryDocument, is_expired, normalize_project_name, now_iso, validate_valid_until,
)
from personal_memory.storage.markdown_io import (
    atomic_write_bytes, atomic_write_text, make_summary, parse_markdown_file, serialize_document, sha256_text, slugify_filename,
)
from personal_memory.storage.repo import (
    ProjectIdentityError,
    _check_identity_conflict,
    _project_body_without_status,
    _project_status,
    append_core_proposal,
    project_note_rel_path,
    reactivate_archived_doc,
    to_rel_posix,
    upsert_project_note,
    write_episodic_note,
    write_inbox_note,
)

_READ_MAX_CHARS = 6000
_READ_MAX_TOKENS = 6400
CORE_SUMMARY_MAX_CHARS = 800
_CORE_SUMMARY_MAX_CHARS = CORE_SUMMARY_MAX_CHARS
_DECISION_SUMMARY_MAX_CHARS = 140
_RECALL_HINT = "memory_read 默认只读归档。如需恢复到活跃库，请显式传入 restore=True。"
_SUMMARY_FIELDS = ("id", "rel_path", "title", "summary")
_CORE_ORDER = {
    f"core/{name}.md": rank
    for rank, name in enumerate(("profile", "preferences", "decision_style", "rules"))
}
_DECISION_FIELDS = ("id", "title", "salience", "updated_at", "summary")
_HIGHLIGHT_FIELDS = ("id", "title", "project", "updated_at")
_ASCII = re.compile(r"[\x00-\x7f]")
_ASTRAL = re.compile(r"[\U00010000-\U0010ffff]")
_SENTENCE_BREAK = re.compile(r"(?<=[。！？!?])|(?<=\.)\s+")
_NATURAL_BREAK = re.compile(r"(?<=[，、；：,;:])|\s+")
_REDACTION_MARKER = re.compile(r"\[REDACTED:([A-Z_]+)\]")
_PROPOSAL_TEXT_FIELDS = ("title", "reason", "suggested_markdown")


def estimate_text_units(text: str) -> int:
    """估算纯文本长度，非 BMP 字符额外预留余量。计费口径以对应模型为准。"""
    ascii_count = len(_ASCII.findall(text))
    return len(text) - ascii_count + (ascii_count + 2) // 3 + 2 * len(_ASTRAL.findall(text))


def _estimate_tokens(payload: dict[str, Any]) -> int:
    """按紧凑 JSON 估算并为消息封装留出余量。"""
    return estimate_text_units(json.dumps(payload, ensure_ascii=False, separators=(",", ":"))) + 8


def _require_budget(payload: dict[str, Any], limit: int) -> None:
    """预算过小时报告配置错误，避免返回超限的正常响应。"""
    if _estimate_tokens(payload) > limit:
        raise ValueError("响应预算过小，无法容纳必需的返回字段。")


def _clip_at_boundary(text: str, max_chars: int) -> str:
    """优先取附近的句末或自然边界；没有边界时才按字符截断。"""
    if len(text) <= max_chars:
        return text
    if max_chars <= 1:
        return "…"[:max(0, max_chars)]
    prefix = text[:max_chars - 1]
    if prefix[-1] not in "。！？!?.，、；：,;:" and not text[len(prefix)].isspace():
        for pattern in (_SENTENCE_BREAK, _NATURAL_BREAK):
            end = max((match.start() for match in pattern.finditer(prefix)), default=0)
            if end >= len(prefix) // 2 and end > 0:
                prefix = prefix[:end]
                break
    return prefix.rstrip() + "…"


def _clip_text(payload: dict[str, Any], item: dict, field: str, limit: int) -> bool:
    """在保留结构和转义开销的前提下截短一个文本字段。"""
    if _estimate_tokens(payload) <= limit:
        return True
    text = item[field]
    item[field] = ""
    if _estimate_tokens(payload) > limit:
        return False
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        # 查询回显始终是原查询的前缀；展示文本为省略号预留一个 token。
        item[field] = text[:mid] + ("…" if field != "query" else "")
        if _estimate_tokens(payload) <= limit:
            low = mid
        else:
            high = mid - 1
    if field == "query":
        item[field] = text[:low]
    else:
        item[field] = _clip_at_boundary(text, low + 1) if low else ""
    return True


def _append_with_budget(payload: dict[str, Any], key: str, item: dict, text_field: str, limit: int) -> bool:
    """追加条目并核对整份响应，尽量保留可定位的元数据。"""
    items = payload[key]
    items.append(item)
    if key == "hits":
        payload["total_returned"] = len(items)
    if _estimate_tokens(payload) <= limit:
        return True
    payload["budget_truncated"] = True
    if key == "hits" and item.get("matched_excerpt"):
        # 原文片段必须可逐字核对。预算不足时让出重复文本，保留定位锚点。
        item["matched_excerpt"] = ""
        if _estimate_tokens(payload) <= limit:
            return True
        text = item[text_field]
        item[text_field] = ""
        match = re.search(re.escape(payload["query"]), text, re.IGNORECASE)
        if match and match[0]:
            # 从完整短语向两侧扩展，按整包 JSON 预算选择可容纳的最大原文窗口。
            low, high = len(match[0]), len(text)
            best = ""
            while low <= high:
                size = (low + high) // 2
                start = max(0, min(len(text) - size, match.start() - (size - len(match[0])) // 2))
                item[text_field] = text[start:start + size]
                if _estimate_tokens(payload) <= limit:
                    best = item[text_field]
                    low = size + 1
                else:
                    high = size - 1
            item[text_field] = best
    if _clip_text(payload, item, text_field, limit):
        return True
    items.pop()
    if key == "hits":
        payload["total_returned"] = len(items)
    return False


def _append_context(payload, candidates, *, limit, extra_limit, cap, bootstrap=False, entities=None):
    """基线只读。按完整证据、同卡实体、参与导航的次序试装，标志也计入增量。"""
    ceiling = min(limit, _estimate_tokens(payload) + min(extra_limit, limit // 6))
    result = payload
    history = []
    seen = {r['id'] for section in ('hits', 'recent_project_decisions', 'recent_highlights')
            for r in payload.get(section, ())}
    if payload.get('current_project'):
        seen.add(payload['current_project']['id'])
    clipped = False

    def attempt(candidate):
        nonlocal result, clipped
        if _estimate_tokens(candidate) <= ceiling:
            history.append(result)
            result = candidate
            return True
        clipped = True
        return False

    labels = {}
    for navigation in (False, True):
        if navigation:
            for i, row in enumerate(result.get('related_context', ())):
                for key, value in labels.get(row['id'], {}).items():
                    items = list(result['related_context'])
                    items[i] = {**items[i], key: value}
                    attempt({**result, 'related_context': items})
        if navigation and entities:
            for i, hit in enumerate(result.get('hits', ())):
                if data := entities.get(hit['id']):
                    hits = list(result['hits'])
                    hits[i] = {**hit, 'entities': data}
                    attempt({**result, 'hits': hits})
        for item in candidates:
            if (item.get('use') == 'participant_only') != navigation or item['id'] in seen:
                continue
            previous = result.get('related_context', [])
            if len(previous) >= min(cap, 2):
                break
            if not navigation and item.get('snippet'):
                labels[item['id']] = {k: item[k] for k in ('people', 'conversation_name') if k in item}
                item = {k: v for k, v in item.items() if k not in labels[item['id']]}
            if attempt({**result, 'related_context': [*previous, item]}):
                seen.add(item['id'])
    if clipped:
        result = {**result, 'budget_truncated': True}
        if bootstrap:
            while True:
                marked = {**result, 'truncated_sections': [*result['truncated_sections'], 'related_context']}
                if _estimate_tokens(marked) <= ceiling:
                    result = marked
                    break
                if not history:
                    break
                result = {**history.pop(), 'budget_truncated': True}
    _require_budget(result, limit)
    return result


def _project_context(conn, name, now, query, cfg, *, target='', tier_filter='', mode='search'):
    if not name or name in search.CONTAINERS:
        return []
    try:
        rows = graph_query.project_context(conn, (name, target), now=now, terms=query,
                                           tier_filter=tier_filter, mode=mode)
        return [item.context(cfg.search.snippet_max_chars) for item in rows]
    except sqlite3.OperationalError:
        if not conn.in_transaction:
            raise
        return []


def _safe_text(value: str) -> str:
    """统一清洗可展示或可写入的文本。"""
    return redact_text(value)[0]


def _safe_project(value: str) -> str:
    """清洗项目名；出现脱敏占位符时同步生成安全文件名片段。"""
    project = normalize_project_name(_safe_text(value))
    if _REDACTION_MARKER.search(project):
        return slugify_filename(_REDACTION_MARKER.sub(r"redacted-\1", project), max_len=None)
    return project


def _safe_agent(value: str) -> str:
    """来源回退值同样经过脱敏，避免环境变量进入文件名或索引。"""
    return _safe_text(value.strip() or os.environ.get("PERSONAL_MEMORY_AGENT", "").strip() or "unknown")


_HISTORY_START = "\n## 更正前记录\n"
_HISTORY_END = "\n\n---"


def project_correction_excerpt(body: str, snippet: str, offset: int = 0) -> str:
    """列表只展示现况。直接命中旧段落时保留原文定位，并标明已更正。"""
    start = body.find(_HISTORY_START)
    if start < 0 or not body.startswith("> 当前现况："):
        return snippet
    if not offset:
        return _safe_text(body.partition("\n")[0])
    end = body.rfind(_HISTORY_END)
    if offset >= start and (end < start or offset < end):
        return "【更正前记录】" + snippet
    return snippet


def _safe_summary(row: sqlite3.Row) -> str:
    """先脱敏完整正文再生成摘要，并在摘要出口复检。"""
    body, hits = redact_text(row["body"])
    summary = _safe_text(make_summary(body) if hits else row["summary"])
    if "bucket" in row.keys() and row["bucket"] == "projects":
        return project_correction_excerpt(body, summary)
    return summary


def _summary(row: sqlite3.Row, *, core: bool = False) -> dict[str, Any]:
    """核心优先保留正文；项目卡沿用索引摘要。"""
    text = _clip_at_boundary(_safe_text(row["body"]), CORE_SUMMARY_MAX_CHARS) if core else _safe_summary(row)
    return {**{field: row[field] for field in _SUMMARY_FIELDS},
            "title": _safe_text(row["title"]), "summary": text}


def _project_impression(summary: str) -> str:
    """只保留首句，最长 60 字符；省略号也占一个字符。"""
    first = _SENTENCE_BREAK.split(summary.strip(), maxsplit=1)[0]
    # 存储层的项目现况引用不是正文印象的一部分。
    first = first.removeprefix("> 当前现况：")
    return _clip_at_boundary(first, 60)


def _normalize_label(value: str) -> str:
    """折叠全半角、大小写和空白，作为展示去重键。"""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _project_display_key(value: str) -> str:
    """兼容短项目的历史展示去重，长项目按完整标识区分。"""
    name = normalize_project_name(value)
    if not name or len(name) > PROJECT_SLUG_PREFIX_LEN:
        return name
    return slugify_filename(_normalize_label(name), max_len=None)


def _recent_highlights(
    cfg: AppConfig, conn: sqlite3.Connection, decision_ids: list[str], now: datetime,
) -> list[dict]:
    """仅选仍有效的近期要事，历史回溯不作为候补。"""
    cutoff = now - timedelta(days=14)
    exclude = ""
    if decision_ids:
        exclude = f"AND id NOT IN ({','.join('?' for _ in decision_ids)})"
    rows = conn.execute(
        f"""SELECT id, title, project, updated_at, rel_path FROM documents d
            WHERE bucket = 'episodic' AND status = 'active' AND {search.ORDINARY_SCOPE}
              AND julianday(updated_at) >= julianday(?) {exclude}
            ORDER BY (CASE WHEN salience >= 0.6 THEN 1 ELSE 0 END) DESC,
                     updated_at DESC, salience DESC, id ASC""",
        (cutoff.isoformat(), *decision_ids),
    )
    current: dict[tuple[str, str], dict] = {}
    for row in rows:
        # 来源信息由 Markdown 持有，无需迁移旧 SQLite 索引。
        try:
            doc, _ = parse_markdown_file(cfg.memory_repo / row["rel_path"], row["rel_path"], "episodic")
        except FileNotFoundError:
            continue
        if is_expired(doc.valid_until, now):
            continue
        if doc.extra_meta.get("source_kind") == "backfill" or doc.extra_meta.get("kind") == "backfill_chunk":
            continue
        event = doc.extra_meta.get("event_time")
        if isinstance(event, str) and event:
            try:
                if datetime.fromisoformat(event).astimezone(UTC) < cutoff:
                    continue
            except (ValueError, OverflowError, OSError):
                continue
        entry = {field: row[field] for field in _HIGHLIGHT_FIELDS}
        entry.update(project=_safe_text(row["project"]), title=_safe_text(row["title"]))
        key = _project_display_key(row["project"]), _normalize_label(entry["title"])
        current.setdefault(key, entry)
        if len(current) == 5:
            break
    return list(current.values())


def _note_clip(payload: dict, section: str) -> None:
    if section not in payload["truncated_sections"]:
        payload["truncated_sections"].append(section)


def _fit_bootstrap(payload: dict, limit: int) -> None:
    """先舍弃旁支，保留核心定位和项目内容，再在核心间均分剩余预算。"""
    if _estimate_tokens(payload) <= limit:
        return
    payload["budget_truncated"] = True

    def trim_list(key: str, field: str) -> None:
        items = payload[key]
        while items and _estimate_tokens(payload) > limit:
            _note_clip(payload, key)
            if _clip_text(payload, items[-1], field, limit):
                break
            items.pop()

    trim_list("active_projects", "summary")
    trim_list("recent_highlights", "title")
    if _estimate_tokens(payload) <= limit:
        return

    summaries = payload["core_summaries"]
    if summaries:
        _note_clip(payload, "core_summaries")
    kept = payload["core_summaries"] = [{**item, "summary": ""} for item in summaries]
    trim_list("recent_project_decisions", "summary")
    current = payload["current_project"]
    if current and _estimate_tokens(payload) > limit:
        _note_clip(payload, "current_project")
        if not _clip_text(payload, current, "summary", limit):
            payload["current_project"] = None
    while kept and _estimate_tokens(payload) > limit:
        kept.pop()
    _require_budget(payload, limit)
    for idx, (item, original) in enumerate(zip(kept, summaries)):
        used = _estimate_tokens(payload)
        share = (limit - used) // (len(kept) - idx)
        item["summary"] = original["summary"]
        _clip_text(payload, item, "summary", used + share)


def _opening_matches(conn: sqlite3.Connection, root: Path, pending: sqlite3.Row,
                     cards: list[sqlite3.Row]) -> Iterator[sqlite3.Row]:
    """从改口之前的正文取事项。短主题须在项目内明确点名，长主题须同段完整覆盖。"""
    subject = search._CHANGE.split(pending["body"], maxsplit=1)[0].strip().casefold()
    terms = search._specific_terms(search.tokenize_text(subject)) - {"以后", "今后", "统一", "一律"}
    minimum = search._decision_minimum(terms, subject, pending["project"])
    if search._lexical(terms, subject) < minimum:
        return

    def matches(text: str) -> bool:
        if minimum < 4:
            return text.casefold().startswith(subject)
        return any(all(t in line for t in terms) for line in text.casefold().splitlines())

    for card in cards:
        if matches(card["body"]):
            yield card
        elif card["supersedes_json"] != "[]":
            # 简短纠错可能省略事项名。旧正文只参与核对，不展示旧结论。
            rel = card["rel_path"]
            try:
                verified = search._decision_origin(root / rel, rel, card["content_sha256"], "episodic")
            except (OSError, RuntimeError, ValueError):
                continue
            if verified and matches(search._correction_topic_anchor(conn, card)):
                yield card


def _opening_decisions(cfg: AppConfig, rows: sqlite3.Cursor, now: datetime) -> list[sqlite3.Row]:
    """先核对全部近期正式卡，再截取三条。过时的主动记录不占待核名额。"""
    root = cfg.memory_repo.resolve()
    selected: list[sqlite3.Row] = []
    has_pending = False
    for row in rows:
        if not row["recent"] and len(selected) >= 3:
            break
        if is_expired(row["valid_until"], now):
            continue
        if row["bucket"] == "episodic":
            selected.append(row)
            continue
        if has_pending or not is_explicit_change(row["body"]) or not is_explicit_note(
            root, row["rel_path"], row["content_sha256"],
        ):
            continue
        matches = list(_opening_matches(rows.connection, root, row, selected))
        latest = max([row, *matches], key=lambda r: (r["stamp"], r["file_mtime_ns"], r["supersedes_json"] != "[]"))
        # 同事项按版本选新值。无关的近期纠错仍在普通决定之前。
        position = next((i for i, card in enumerate(selected)
                         if card["supersedes_json"] == "[]" or card in matches), len(selected))
        if latest is row:
            has_pending = True
        else:
            selected.remove(latest)
        selected.insert(position, latest)
        if has_pending and len(selected) >= 3:
            break
    return selected[:3]


def memory_bootstrap(
    cfg: AppConfig, cwd: str = "", project: str = "", include_projects: bool = True, project_only: bool = False,
) -> dict:
    """全量开场或在已有快照上只补当前项目卡和有效决定。"""
    explicit = normalize_project_name(project)
    project_name = explicit or infer_project_slug(cwd, cfg.workspace_root)
    payload = {
        "resolved_project": _safe_text(project_name),
        "project_match_source": "explicit" if explicit else "cwd" if project_name else "none",
        "truncated_sections": [],
        "core_summaries": [],
        "current_project": None,
        "recent_project_decisions": [],
        "recent_highlights": [],
        "active_projects": [],
        "pending_proposals_count": count_pending_proposals(cfg.memory_repo),
        "budget_truncated": False,
    }
    limit = cfg.search.bootstrap_max_tokens
    now = datetime.now(UTC)
    _require_budget(payload, limit)

    with search._search_snapshot(cfg) as conn:
        if not project_only:
            core = list_core_documents(conn)
            core.sort(key=lambda row: (_CORE_ORDER.get(row["rel_path"], len(_CORE_ORDER)), row["rel_path"]))
            payload["core_summaries"] = [_summary(row, core=True) for row in core]
            if any(len(_safe_text(row["body"])) > CORE_SUMMARY_MAX_CHARS for row in core):
                _note_clip(payload, "core_summaries")

        primary = resolve_project_alias(cfg, conn, project_name)
        card_project = primary["project"] if primary else resolve_project_filter(conn, project_name, active_cards_only=True)
        if include_projects and not project_only:
            projects = list_active_projects(conn)
        elif primary:
            projects = [primary]
        elif card_project:
            projects = conn.execute("""SELECT * FROM documents WHERE bucket = 'projects' AND status = 'active'
                                       AND project = ? ORDER BY updated_at DESC, salience DESC, id""",
                                    (card_project,)).fetchall()
        else:
            projects = []
        projects = [row for row in projects if not is_expired(row["valid_until"], now)]
        matches = [row for row in projects if card_project and row["project"] == card_project]
        current = primary or (matches[0] if matches else None)
        if not primary and len(matches) > 1:
            try:
                rel_path = project_note_rel_path(cfg.memory_repo, card_project)
            except (OSError, ValueError):
                pass  # 已按元数据精确匹配，路径不可用时保留索引顺序。
            else:
                current = next((row for row in matches if row["rel_path"] == rel_path), current)
        if current is not None:
            payload["current_project"] = {"project": _safe_text(current["project"]), **_summary(current)}

        if project_name:
            # 先取近期正式决定用于核对，待核候选按版本倒序，较早的正式卡按重要度补位。
            decision_project = resolve_project_filter(conn, project_name)
            payload["resolved_project"] = _safe_text(decision_project)
            sources = project_sources(cfg, conn, project_name, resolved=decision_project)
            decisions = conn.execute(
                f"""WITH scoped AS (
                       SELECT id, title, salience, updated_at, summary, body, valid_until, supersedes_json,
                              project, bucket, rel_path, content_sha256, file_mtime_ns, julianday(updated_at) AS stamp,
                              julianday(updated_at) >= julianday(?) AS recent FROM documents d
                       WHERE (project = ? OR id IN (SELECT value FROM json_each(?))) AND {search.ORDINARY_SCOPE}
                         AND bucket IN ('episodic','inbox') AND status = 'active'
                   ) SELECT * FROM scoped WHERE bucket = 'episodic' OR recent
                   ORDER BY recent DESC, (bucket = 'inbox'), (recent AND supersedes_json != '[]') DESC,
                            CASE WHEN recent AND (supersedes_json != '[]' OR bucket = 'inbox') THEN stamp END DESC,
                            CASE WHEN recent AND (supersedes_json != '[]' OR bucket = 'inbox') THEN file_mtime_ns END DESC,
                            salience DESC, updated_at DESC, id""",
                ((now - timedelta(days=14)).isoformat(), decision_project, json.dumps(list(sources))),
            )
            for row in _opening_decisions(cfg, decisions, now):
                entry = {field: row[field] for field in _DECISION_FIELDS}
                if row["bucket"] == "inbox":
                    entry["source_kind"] = "explicit_note"
                if row["id"] in sources:
                    entry["source_projects"] = [_safe_text(name) for name in sources[row["id"]]]
                summary = _safe_summary(row)
                entry.update(title=_safe_text(row["title"]),
                             summary=_clip_at_boundary(summary, _DECISION_SUMMARY_MAX_CHARS))
                if len(summary) > _DECISION_SUMMARY_MAX_CHARS:
                    _note_clip(payload, "recent_project_decisions")
                payload["recent_project_decisions"].append(entry)

        if not project_only:
            decision_ids = [entry["id"] for entry in payload["recent_project_decisions"]]
            payload["recent_highlights"] = _recent_highlights(cfg, conn, decision_ids, now)
        related = []
        if current and not primary and current['project'] == project_name:
            related = _project_context(conn, project_name, now, '', cfg, target=current['id'], mode='bootstrap')

    if include_projects and not project_only:
        seen = {_project_display_key(card_project)} if payload["current_project"] is not None else set()
        for row in projects:
            key = _project_display_key(row["project"])
            if not key or key in seen:
                continue
            if len(payload["active_projects"]) == 10:
                break
            seen.add(key)
            summary = _safe_summary(row)
            entry = {"id": row["id"], "project": _safe_text(row["project"]), "summary": _project_impression(summary)}
            payload["active_projects"].append(entry)
    _fit_bootstrap(payload, limit)
    return _append_context(payload, related, limit=limit, extra_limit=360, cap=2, bootstrap=True)


def search_response(
    cfg: AppConfig, query: str, top_k: int | None, *, project: str = "",
    tier_filter: str = "", only_archive: bool = False, exact_project: bool = False,
) -> dict:
    """在同一预算规则下生成活跃或归档检索响应。"""
    limit = cfg.search.search_max_tokens
    payload = {"query": "", "total_returned": 0, "hits": [], "budget_truncated": False}
    if only_archive:
        payload["hint"] = _RECALL_HINT
    _require_budget(payload, limit)
    payload["query"] = query
    if _estimate_tokens(payload) > limit:
        # 查询照原样交给索引，只截断响应中的回显，保留 JSON 转义开销。
        payload["budget_truncated"] = True
        echo_limit = max(limit // 3, _estimate_tokens({**payload, "query": ""}))
        _clip_text(payload, payload, "query", echo_limit)

    count = cfg.search.default_top_k if top_k is None else top_k
    name = search.normalize_search_project(project)
    topic = query.replace('\x00', ' ').strip()
    if count <= 0 or not topic:
        return payload
    with search._search_snapshot(cfg) as conn:
        hits = search_memories(cfg, query, top_k=count, project=name, tier_filter=tier_filter,
                               only_archive=only_archive, exact_project=exact_project, snapshot=conn)
        # 正文已由搜索在同一快照内取得，直接复用历史边界。
        histories = {hit.id: hit.decision_text for hit in hits
                     if hit.bucket == 'projects' and _HISTORY_START in hit.decision_text}
        related = []
        if not only_archive and exact_project and name:
            related = _project_context(conn, name, datetime.now(CHINA_TZ), topic, cfg, tier_filter=tier_filter)
    for hit in hits:
        entry = hit.to_dict()
        if "source_projects" in entry:
            entry["source_projects"] = [_safe_text(name) for name in entry["source_projects"]]
        snippet = hit.snippet
        if hit.id in histories:
            snippet = project_correction_excerpt(histories[hit.id], snippet, entry.get("match_offset", 0))
            if snippet.startswith("【更正前记录】"):
                entry["match_reason"] = "更正前记录"
        entry["snippet"] = snippet[:max(0, cfg.search.snippet_max_chars)]
        if not _append_with_budget(payload, "hits", entry, "snippet", limit):
            break
    payload = _append_context(payload, related, limit=limit, extra_limit=280, cap=count)
    record_project_search_hits(cfg, (row["id"] for row in payload["hits"] if row["bucket"] == "projects"))
    return payload


def memory_search(
    cfg: AppConfig, query: str, top_k: int | None = None, project: str = "", tier_filter: str = ""
) -> dict:
    """检索活跃核心、项目、情景和待处理收件箱的记忆摘要。"""
    return search_response(cfg, query, top_k, project=project, tier_filter=tier_filter, exact_project=True)


def memory_deep_recall(
    cfg: AppConfig, query: str, top_k: int | None = None, project: str | None = None,
) -> dict:
    """只检索冷层，项目筛选沿用活跃检索的精确匹配规则。"""
    return search_response(cfg, query, top_k, project=project or "", only_archive=True, exact_project=True)


def _index_file(conn: sqlite3.Connection, path: Path, rel_path: str, bucket: str) -> None:
    """将刚落盘的静态内容及其规范化哈希同步到双路索引。"""
    doc, digest = parse_markdown_file(path, rel_path, bucket)
    upsert_document(conn, doc, digest, path.stat().st_mtime_ns)


def _read_content(body: str, rel_path: str, offset: int) -> dict[str, Any]:
    """锚点向前找附近行首。续页从上页末尾开始，游标不计截断提示。"""
    start = min(offset, len(body))
    if start < len(body):
        newline = body.rfind("\n", max(0, start - 160), start)
        if newline >= 0:
            start = newline + 1
    end = len(body)
    notice = ""
    if end - start > _READ_MAX_CHARS:
        notice = f"\n\n[正文已截断。完整文件：{rel_path}]"
        if len(notice) >= _READ_MAX_CHARS:
            notice = "\n\n[正文已截断。完整文件见 rel_path。]"
        available = _READ_MAX_CHARS - len(notice)
        end = start + available
        # 不在开头的短标题处提前结束，避免把请求定位的命中句留到下一页。
        boundary = body.rfind("\n\n", start + available // 2, end)
        if boundary >= 0:
            end = boundary + 2
            notice = notice[2:]
        else:
            newline = body.rfind("\n", start + available // 2, end)
            if newline >= 0:
                end = newline + 1
    return {"content": body[start:end] + notice, "offset": start, "total_chars": len(body),
            "truncated": end < len(body), "next_offset": end if end < len(body) else None}


def _episode_evidence(doc: MemoryDocument) -> dict[str, Any]:
    """只返回卡片声明的定位号和标签。既不扫描原片，也不从正文推断谁说过什么。"""
    meta = doc.extra_meta
    kind = meta.get("evidence_kind")
    if kind not in ("user_quote", "summary", "temporary", "inference", "manual_correction"):
        kind = "unknown"
    sources = meta.get("source_ids")
    if sources is None:
        sources = [meta["source_id"]] if "source_id" in meta else []
    if not isinstance(sources, list) or kind == "manual_correction":
        sources = []

    # 不裁剪或改写身份字段，以免误指另一张卡。旧卡号与原片号分开。
    def safe_ids(values: list) -> list[str]:
        result = []
        for value in values:
            if (isinstance(value, str) and re.fullmatch(r"[\w-]{1,96}", value)
                    and safe_label(value, kind='id') and value not in result):
                result.append(value)
                if len(result) == 8:
                    break
        return result

    ids = safe_ids(sources)
    status = "declared_unverified" if ids else "unverifiable"
    return {
        "source_ids": ids, "source_ids_truncated": len(ids) < len(sources),
        "source_status": "manual_correction" if kind == "manual_correction" else status,
        "evidence_kind": kind, "supersedes": safe_ids(doc.supersedes),
    }


def _attach_read_entities(payload, conn, doc):
    baseline = _estimate_tokens(payload)
    if baseline >= _READ_MAX_TOKENS:
        return
    try:
        data = graph_query.read_entities(conn, doc, now=datetime.now(CHINA_TZ))
    except sqlite3.OperationalError:
        if not conn.in_transaction:
            raise
        return
    selected = {}
    for key, values in data.items():
        for value in values:
            trial = {**selected, key: [*selected.get(key, []), value]}
            if _estimate_tokens({**payload, 'entities': trial}) <= min(_READ_MAX_TOKENS, baseline + 240):
                selected = trial
    if selected:
        payload['entities'] = selected


def _attach_read_links(payload: dict, conn: sqlite3.Connection) -> None:
    """只用剩余预算附加链接，不改动原有正文或元数据。"""
    if _estimate_tokens(payload) >= _READ_MAX_TOKENS:
        return
    links = get_document_links(conn, payload["id"])
    payload["links"] = {group: [] for group in links}
    if _estimate_tokens(payload) > _READ_MAX_TOKENS:
        del payload["links"]
        return
    for group, rows in links.items():
        selected = payload["links"][group]
        for row in rows:
            selected.append({key: _safe_text(row[key]) for key in ("id", "rel_path", "title", "link_type")})
            if _estimate_tokens(payload) > _READ_MAX_TOKENS:
                selected.pop()
                break


@contextmanager
def _write_lock(repo: Path) -> Iterator[None]:
    """先取得跨进程锁再开 SQLite 事务。只重试抢锁，不重放写操作。"""
    from personal_memory.dream.lock import DreamLock, DreamLockError

    deadline = time.monotonic() + 0.5
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(DreamLock(repo, purpose="mcp"))
                break
            except DreamLockError as exc:
                if time.monotonic() >= deadline:
                    raise DreamLockError("记忆仓写入锁忙，本次未写入，请稍后重试。") from exc
                time.sleep(0.05)
        yield


def _snapshot_written(repo: Path, written: dict[str, bytes | None], message: str, result: dict) -> None:
    """只提交存储层冻结的字节。快照失败时保留已完成的操作并单独报告。"""
    from personal_memory.storage.git_ops import git_commit_paths

    result.update(git_commit_sha=None, git_status="skipped")
    if not (repo / ".git").exists():
        return
    try:
        sha = git_commit_paths(repo, written, message, expected_blobs=written)
        result.update(git_commit_sha=sha, git_status="committed" if sha else "unchanged")
    except Exception as exc:
        result.update(git_status="failed", git_error=type(exc).__name__)
        result["message"] = result.get("message", "") + "文件和索引已保存，Git 快照未能完成。"


def memory_read(cfg: AppConfig, id_or_path: str, offset: int = 0, restore: bool = False) -> dict:
    """默认只记录访问统计，显式恢复归档时才移动原件。"""
    if type(offset) is not int or offset < 0:
        raise ValueError("offset 必须是非负整数。")
    if type(restore) is not bool:
        raise ValueError("restore 必须是布尔值。")
    written: dict[str, bytes | None] = {}
    with (_write_lock(cfg.memory_repo) if restore else nullcontext()), ExitStack() as undo:
        result = _read_page(cfg, id_or_path, offset, written if restore else None, undo)
        # _read_page 返回时 SQLite 已提交，之后的 Git 失败不回滚记忆。
        undo.pop_all()
        if written:
            _snapshot_written(cfg.memory_repo, written, "MCP：恢复归档记忆", result)
        return result


def _undo_restore(archive: Path, before: bytes, active: Path, written: bytes) -> None:
    """仅撤销本次迁移。归档路径被占用或活跃卡被外部编辑时保留现场。"""
    def still_owned() -> bool:
        return active.resolve() == active and active.is_file() and active.read_bytes() == written

    if archive.resolve() != archive or archive.exists() or archive.is_symlink() or not still_owned():
        return
    # 先写同目录临时文件，再以不可覆盖的方式原子放回，避免检查后抢占原路径。
    temp = archive.with_name(f".restore-{uuid4().hex}.tmp")
    atomic_write_bytes(temp, before)
    try:
        try:
            if os.name == "nt":
                os.rename(temp, archive)  # Windows 目标已存在时会失败。
            else:
                os.link(temp, archive)
        except FileExistsError:
            return
    finally:
        temp.unlink(missing_ok=True)
    if still_owned() and archive.read_bytes() == before:
        active.unlink()


def _check_archive_conflict(repo: Path, conn: sqlite3.Connection, id_or_path: str) -> None:
    """索引按 ID 去重，按路径查不到时核对归档原件是否被另一份同 ID 卡遮蔽。"""
    rel = id_or_path.replace("\\", "/").removeprefix("./")
    if (not rel.startswith("archive/") or not rel.endswith(".md") or ":" in rel or "\x00" in rel
            or any(part in ("", ".", "..") for part in rel.split("/"))):
        return
    path = repo.resolve() / rel
    if path.resolve() != path or not path.is_file():
        return
    try:
        doc, _ = parse_markdown_file(path, rel, "archive")
    except FileNotFoundError:
        return
    indexed = conn.execute("SELECT rel_path FROM documents WHERE id = ?", (doc.id,)).fetchone()
    if indexed and indexed["rel_path"] != rel:
        layers = "归档中" if indexed["rel_path"].startswith("archive/") else "冷热两层"
        raise ProjectIdentityError(f"{layers}存在同 ID 原件冲突，已保留双方，请人工核对。")


def _read_page(cfg: AppConfig, id_or_path: str, offset: int, written: dict[str, bytes | None] | None,
               undo: ExitStack) -> dict:
    for _ in range(2):
        sync_index(cfg)
        with open_db(cfg) as conn, transaction(conn):
            row = get_document_row(conn, id_or_path)
            if row is None:
                _check_archive_conflict(cfg.memory_repo, conn, id_or_path)
                continue
            path = cfg.memory_repo / row["rel_path"]
            try:
                if path.stat().st_mtime_ns != row["file_mtime_ns"]:
                    continue
                # event_time 仅保存在 Markdown，避免混用不同版本的元数据和正文。
                doc, digest = parse_markdown_file(path, row["rel_path"], row["bucket"])
                if digest != row["content_sha256"]:
                    continue
            except FileNotFoundError:
                continue

            reactivated = written is not None and row["bucket"] == "archive"
            # 索引按 ID 去重。归档预览也要核对热库，显式迁移由存储层在落盘前核对。
            if row["bucket"] == "archive" and not reactivated:
                _check_identity_conflict(cfg.memory_repo.resolve(), doc.id, ("projects", "episodic", "daily"))
            elif written is not None and not reactivated:
                _check_identity_conflict(cfg.memory_repo.resolve(), doc.id, ("archive",))
            if reactivated:
                archived_before = path.read_bytes()
                if sha256_text(archived_before.decode("utf-8-sig")) != digest:
                    continue
                doc, new_path, old_rel = reactivate_archived_doc(cfg.memory_repo, doc, written_blobs=written)
                undo.callback(_undo_restore, cfg.memory_repo.resolve() / old_rel, archived_before,
                              new_path, written[doc.rel_path])
                # 按同一 ID 更新位置并替换双路全文行，避免级联删除既有访问统计。
                _index_file(conn, new_path, doc.rel_path, doc.bucket)
                row = get_document_row(conn, doc.id)

            hit_count = record_access(conn, row["id"], reactivated=reactivated)
            payload = {
                **{key: row[key] for key in ("id", "rel_path", "bucket", "title", "tier", "status", "project")},
                "tags": json.loads(row["tags_json"]),
                "hit_count": hit_count,
                "archived": row["bucket"] == "archive",
                "reactivated": reactivated,
                "valid_until": row["valid_until"] or "",
                "event_date": str(doc.extra_meta.get("event_time") or doc.created_at)[:10],
                "source": _safe_text(row["source_agent"]),
                "body_hash": hashlib.sha256(row["body"].encode("utf-8")).hexdigest()[:16],
                **_read_content(row["body"], row["rel_path"], offset),
            }
            if doc.bucket == "episodic" or (
                doc.bucket == "archive" and doc.extra_meta.get("archived_from_bucket") == "episodic"
            ):
                payload.update(_episode_evidence(doc))
                # 优先保留正文和前序号，按预算整项缩减原片号。
                while payload["source_ids"] and _estimate_tokens(payload) > _READ_MAX_TOKENS:
                    payload["source_ids"].pop()
                    payload["source_ids_truncated"] = True
                while payload["supersedes"] and _estimate_tokens(payload) > _READ_MAX_TOKENS:
                    payload["supersedes"].pop()
            # 旧读页按字符分页，链接和实体只使用该页剩余的响应预算。
            _attach_read_links(payload, conn)
            _attach_read_entities(payload, conn, doc)
            return payload
    raise FileNotFoundError(f"找不到记忆：{id_or_path}")


def memory_write(
    cfg: AppConfig, target: str, title: str, content: str, salience: float = 0.6,
    tags: list[str] | None = None, project: str = "", source_agent: str = "", valid_until: str | None = None,
    related_ids: list[str] | None = None,
) -> dict:
    """写入 Markdown 并立即更新索引，核心变更一律转换为待审提案。"""
    deadline = "" if valid_until is None else validate_valid_until(valid_until)
    if target not in ("inbox", "episodic", "project", "core"):
        raise ValueError(f"不支持的记忆写入 target：{target}。请选择 inbox、episodic、project 或 core。")
    title, content = _safe_text(title), _safe_text(content)
    project = _safe_project(project)
    tags = [_safe_text(tag) for tag in tags] if tags is not None else None
    source_agent = _safe_agent(source_agent)
    if related_ids is not None and (not isinstance(related_ids, list) or not all(isinstance(ref, str) for ref in related_ids)):
        raise ValueError("related_ids 必须是字符串数组。")
    related = list(dict.fromkeys(value for ref in related_ids or [] if (value := _safe_text(ref).strip())))
    repo = cfg.memory_repo
    if target == "inbox":
        # 独立 UUID 文件在 SQLite 事务外并行落盘。
        doc, path = write_inbox_note(repo, title, content, salience, tags, project, source_agent,
                                     valid_until=deadline, related_ids=related)
        with open_db(cfg) as conn, transaction(conn):
            _index_file(conn, path, doc.rel_path, doc.bucket)
    else:
        with _write_lock(repo), open_db(cfg) as conn, transaction(conn):
            if target == "core":
                path = append_core_proposal(repo, title, content, source_agent, tags, valid_until=deadline,
                                            related_ids=related)
                rel_path = to_rel_posix(repo, path)
                return {
                    "status": "queued_for_approval", "id": None, "rel_path": rel_path,
                    "proposal_path": rel_path, "message": "核心变更已写入待审批提案。",
                }
            if target == "project":
                doc, path = upsert_project_note(repo, project, title, content, salience, tags, source_agent,
                                                valid_until=valid_until, related_ids=related)
            else:
                doc, path = write_episodic_note(repo, title, content, salience, tags, project, source_agent,
                                                valid_until=deadline, related_ids=related)
            _index_file(conn, path, doc.rel_path, doc.bucket)

    return {"status": "ok", "id": doc.id, "rel_path": doc.rel_path, "message": "记忆已写入并建立索引。",
            **refresh_after_write(cfg, doc.id)}


def memory_correct(
    cfg: AppConfig, id_or_path: str, action: str, replacement_title: str = "",
    replacement_content: str = "", reason: str = "", source_agent: str = "",
    *, new_content: str | None = None, valid_until: str | None = None,
) -> dict:
    """更正或归档非核心记忆，同步替换索引但保留原 ID 的访问统计。"""
    if action not in ("supersede", "archive"):
        raise ValueError("更正动作必须为 supersede 或 archive。")
    if new_content is not None and replacement_content and new_content != replacement_content:
        raise ValueError("new_content 与 replacement_content 不一致。")
    if valid_until is not None:
        validate_valid_until(valid_until)
    content = _safe_text(new_content if new_content is not None else replacement_content).strip()
    with _write_lock(cfg.memory_repo):
        result = correct_locked(cfg, id_or_path, action, replacement_title, content, reason, source_agent, valid_until)
        result.update(refresh_correction_snapshot(cfg))
    if "replacement_id" in result:
        result.update(refresh_after_write(cfg, result["replacement_id"]))
    return result


class CorrectionError(ValueError):
    """可安全展示给调用方的更正冲突。"""


def _correction_title(explicit: str, content: str) -> str:
    """不复用旧结论。先脱敏，再取新正文首句，避免截断后漏出部分凭据。"""
    if title := " ".join(_safe_text(explicit).split()):
        return title
    summary = make_summary(_safe_text(content), max_chars=160)
    first = _SENTENCE_BREAK.split(summary, maxsplit=1)[0].strip()
    return _clip_at_boundary(_safe_text(first), 80) or "更正记录"


def correct_locked(
    cfg: AppConfig, id_or_path: str, action: str, replacement_title: str, content: str,
    reason: str, source_agent: str, valid_until: str | None, *,
    check_source: Callable[[MemoryDocument, bytes], None] | None = None,
    written_blobs: dict[str, bytes | None] | None = None,
) -> dict:
    """调用方持有 DreamLock。对同一份原件执行入口校验和更正，冻结实际写入的版本。"""
    repo = cfg.memory_repo.resolve()
    sync_index(cfg)
    written: dict[str, bytes | None] = {}
    original: tuple[Path, bytes] | None = None
    result: dict[str, Any] = {}
    try:
        with open_db(cfg) as conn, transaction(conn):
            row = get_document_row(conn, id_or_path)
            if row is None:
                raise FileNotFoundError("未找到要更正的记忆。")
            old_path = repo / row["rel_path"]
            if old_path.resolve() != old_path or to_rel_posix(repo, old_path) != row["rel_path"]:
                raise ValueError("更正路径无效。")
            if row["bucket"] == "core" or row["rel_path"].split("/")[0].casefold() == "core":
                raise CorrectionError("核心记忆不可直接更正或归档，请走提案审批。")
            doc, digest = parse_markdown_file(old_path, row["rel_path"], row["bucket"])
            before = old_path.read_bytes()
            if doc.id != row["id"] or digest != row["content_sha256"] or sha256_text(before.decode("utf-8-sig")) != digest:
                raise CorrectionError("记忆原件已变化，请刷新后再更正。")
            if check_source is not None:
                check_source(doc, before)
            original = old_path, before
            doc.updated_at = now_iso()
            doc.title, doc.body = _safe_text(doc.title), _safe_text(doc.body)
            doc.project = _safe_project(doc.project)
            doc.tags = [_safe_text(tag) for tag in doc.tags]
            doc.source_agent = _safe_text(doc.source_agent)
            if reason := _safe_text(reason or str(doc.extra_meta.get("correction_reason", ""))).strip():
                doc.extra_meta["correction_reason"] = reason

            deadline = doc.valid_until if valid_until is None else valid_until
            if action == "supersede" and content:
                title = _correction_title(replacement_title, content)
                # 只保留新结论中仍然出现的标签，项目身份和关联另存。
                tags = [tag for tag in doc.tags if tag in title or tag in content]
            if action == "supersede" and content and doc.bucket == "projects" and doc.status == "active":
                # 原地更新也适用于手工命名的卡，保留旧 ID、来源、合并指针和访问统计。
                history = f"### {doc.title}（{doc.source_agent}）\n\n{_project_body_without_status(doc.body).strip()}"
                doc.title, doc.source_agent = title, _safe_agent(source_agent)
                doc.tags = sorted(set(tags) | {"project"})
                heading = f"## 更正（{doc.updated_at[:16].replace('T', ' ')} · {doc.source_agent}）— {title}"
                doc.body = "\n\n".join(filter(None, (_project_status(content, title), heading, content,
                                                     "## 更正前记录", history))) + _HISTORY_END
                doc.valid_until = deadline
                if old_path.read_bytes() != before:
                    raise CorrectionError("记忆原件已变化，请刷新后再更正。")
                written[doc.rel_path] = atomic_write_text(old_path, serialize_document(doc))
                _index_file(conn, old_path, doc.rel_path, doc.bucket)
                if written_blobs is not None:
                    written_blobs.update(written)
                return {"status": doc.status, "id": doc.id, "rel_path": doc.rel_path,
                        "replacement_id": doc.id, "replacement_rel_path": doc.rel_path}

            # 在重建旧卡索引前冻结已解析的正文出边，不受读取接口每组 12 条的展示限制。
            related = []
            if action == "supersede" and content:
                links = conn.execute("""SELECT dst_id FROM document_links
                                        WHERE src_id = ? AND link_type = 'wikilink' ORDER BY dst_id""", (doc.id,))
                refs = [*doc.related_ids, *(link[0] for link in links)]
                related = list(dict.fromkeys(_safe_text(ref) for ref in refs if ref != doc.id))

            stem = _safe_project(old_path.stem)
            if action == "archive":
                if doc.bucket in ("projects", "daily", "episodic"):
                    doc.extra_meta["archived_from_bucket"] = doc.bucket
                    if stem == old_path.stem and _safe_text(doc.rel_path) == doc.rel_path:
                        doc.extra_meta["archived_from_path"] = doc.rel_path
                    else:
                        doc.extra_meta.pop("archived_from_path", None)
                doc.status, doc.tier, doc.bucket = "archived", "cold", "archive"
                target_dir = repo / "archive" / datetime.now(CHINA_TZ).strftime("%Y-%m")
            else:
                doc.status = "superseded"
                target_dir = old_path.parent
            target = target_dir / f"{stem}.md"
            if target != old_path and target.exists():
                target = target_dir / f"{stem}-{uuid4().hex[:8]}.md"
            doc.rel_path = to_rel_posix(repo, target)
            expected_root = "archive" if action == "archive" else row["rel_path"].split("/")[0]
            if not doc.rel_path.startswith(f"{expected_root}/"):
                raise ValueError("更正路径不能指向目标目录外部。")
            if old_path.read_bytes() != before:
                raise CorrectionError("记忆原件已变化，请刷新后再更正。")
            written[doc.rel_path] = atomic_write_text(target, serialize_document(doc))
            if target != old_path:
                old_path.unlink()
                written[row["rel_path"]] = None
            _index_file(conn, target, doc.rel_path, doc.bucket)

            if action == "supersede" and content:
                from personal_memory.storage.repo import write_episodic_note_with_bytes

                if to_rel_posix(repo, repo / "episodic") != "episodic":
                    raise ValueError("更正目标不在 episodic/ 内。")
                sources = doc.extra_meta.get("source_projects")
                metadata: dict[str, Any] = {"evidence_kind": "manual_correction"}
                if not doc.project and isinstance(sources, list) and all(isinstance(s, str) for s in sources):
                    metadata["source_projects"] = sorted({_safe_project(s) for s in sources if s.strip()})
                replacement, path, blob = write_episodic_note_with_bytes(
                    repo, title, content, salience=doc.salience,
                    tags=tags, project=doc.project, source_agent=_safe_agent(source_agent), supersedes=[doc.id],
                    valid_until=deadline, related_ids=related, extra_meta=metadata,
                )
                written[replacement.rel_path] = blob
                _index_file(conn, path, replacement.rel_path, replacement.bucket)
                result.update(replacement_id=replacement.id, replacement_rel_path=replacement.rel_path)
            result.update(status=doc.status, id=doc.id, rel_path=doc.rel_path)
    except BaseException:
        # 索引未提交时只撤销本次落盘的字节，保留期间出现的外部编辑。
        if original is not None:
            old_path, before = original
            old_rel = old_path.relative_to(repo).as_posix()
            if old_rel in written and old_path.resolve() == old_path:
                if written[old_rel] is None and not old_path.exists():
                    atomic_write_bytes(old_path, before)
                elif old_path.is_file() and old_path.read_bytes() == written[old_rel]:
                    atomic_write_bytes(old_path, before)
            for rel, blob in written.items():
                path = repo / rel
                if path != old_path and path.resolve() == path and path.is_file() and path.read_bytes() == blob:
                    path.unlink()
        raise
    if written_blobs is not None:
        written_blobs.update(written)
    return result


def memory_proposals(cfg: AppConfig, action: str, proposal_id: str = "", edited_content: str = "") -> dict:
    """列出待审提案，或执行用户已在当次对话明确授权的审批。"""
    from personal_memory.storage.repo import list_pending_proposals, resolve_core_proposal

    if action == "list":
        proposals = [
            {**entry, **{field: _safe_text(entry[field]) for field in _PROPOSAL_TEXT_FIELDS}}
            for entry in list_pending_proposals(cfg.memory_repo)
        ]
        return {"status": "ok", "proposals": proposals, "pending_count": len(proposals)}
    if action not in ("approve", "reject") or not proposal_id.strip():
        raise ValueError("审批必须指定 approve/reject 和具体提案 ID。")
    written: dict[str, bytes | None] = {}
    with _write_lock(cfg.memory_repo):
        with open_db(cfg) as conn, transaction(conn):
            result = resolve_core_proposal(cfg.memory_repo, proposal_id, action, _safe_text(edited_content), written_blobs=written)
        sync_index(cfg)
        _snapshot_written(cfg.memory_repo, written, f"MCP：{result['message']}", result)
        result.update(publish_status="skipped" if action == "reject" else "disabled", publish_errors=[])
        if action == "approve" and cfg.publish.enabled:
            _publish_snapshot(cfg, result)
            if result["publish_status"] == "failed":
                result["message"] += "审批已保存，开场快照未能全部同步。"
    return result


def refresh_correction_snapshot(cfg: AppConfig) -> dict[str, Any]:
    """更正已提交索引，仍持有写锁。只刷新已启用的目标，不把本机路径带入回执。"""
    if not cfg.publish.enabled:
        return {}
    result: dict[str, Any] = {"publish_errors": []}
    _publish_snapshot(cfg, result)
    if result["publish_status"] == "failed":
        result["publish_errors"] = ["开场快照同步失败。"] * len(result["publish_errors"])
        result["message"] = "更正已保存，开场快照未能全部同步，部分客户端可能仍显示旧内容。"
    elif result["publish_status"] == "skipped":
        result["message"] = "更正已保存，没有可同步的目标，开场快照未更新。"
    return result


def _publish_snapshot(cfg: AppConfig, result: dict) -> None:
    """区分目标缺失、内容已一致、部分失败和整体失败。"""
    try:
        from personal_memory.storage.publish import publish_memory_snapshot

        report = publish_memory_snapshot(cfg)
        errors = [_safe_text(str(error)) for error in report.get("errors", [])]
        if report.get("status") in ("failed", "error") and not errors:
            errors.append("发布失败，未返回错误详情。")
        for key in ("updated", "unchanged", "skipped"):
            result[f"publish_{key}"] = len(report.get(key, []))
        synced = result["publish_updated"] + result["publish_unchanged"]
        result["publish_status"] = "published" if synced else "skipped"
    except Exception as exc:
        errors = [f"{type(exc).__name__}: {_safe_text(str(exc))}"]
    if errors:
        result.update(publish_status="failed", publish_errors=errors)
