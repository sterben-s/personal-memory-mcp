"""跨端记忆工具的业务逻辑与响应预算。"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import unicodedata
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
from personal_memory.index.indexer import record_project_search_hits
from personal_memory.index.links import get_document_links
from personal_memory.index.search import resolve_project_filter
from personal_memory.models import CHINA_TZ, PROJECT_SLUG_PREFIX_LEN, is_expired, normalize_project_name, now_iso, validate_valid_until
from personal_memory.storage.markdown_io import atomic_write_text, make_summary, parse_markdown_file, serialize_document, slugify_filename
from personal_memory.storage.repo import (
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
_RECALL_HINT = "调用 memory_read 读取并唤醒。"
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


def _estimate_tokens(payload: dict[str, Any]) -> int:
    """按紧凑 JSON 估算：汉字等非 ASCII 字符按 1，ASCII 每 3 个按 1。"""
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    ascii_count = len(_ASCII.findall(text))
    # 非 BMP 字符（如表情）和消息封装留出额外余量；这是估算，不绑定特定分词器。
    return len(text) - ascii_count + (ascii_count + 2) // 3 + 2 * len(_ASTRAL.findall(text)) + 8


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
    if _clip_text(payload, item, text_field, limit):
        return True
    items.pop()
    if key == "hits":
        payload["total_returned"] = len(items)
    return False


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


def _safe_summary(row: sqlite3.Row) -> str:
    """先脱敏完整正文再生成摘要，并在摘要出口复检。"""
    body, hits = redact_text(row["body"])
    return _safe_text(make_summary(body) if hits else row["summary"])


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
        f"""SELECT id, title, project, updated_at, rel_path FROM documents
            WHERE bucket = 'episodic' AND status = 'active'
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


def _fit_core_summaries(payload: dict, limit: int) -> bool:
    """优先保留完整核心摘要。核心单独超限时，先保留定位信息，再分配摘要空间。"""
    summaries = payload["core_summaries"]
    if _estimate_tokens(payload) <= limit:
        return True

    payload["budget_truncated"] = True
    kept = payload["core_summaries"] = []
    for item in summaries:
        kept.append({**item, "summary": ""})
        if _estimate_tokens(payload) > limit:
            kept.pop()
            break
    for idx, (item, original) in enumerate(zip(kept, summaries)):
        used = _estimate_tokens(payload)
        share = (limit - used) // (len(kept) - idx)
        item["summary"] = original["summary"]
        _clip_text(payload, item, "summary", used + share)
    return False


def memory_bootstrap(
    cfg: AppConfig, cwd: str = "", project: str = "", include_projects: bool = True
) -> dict:
    """优先返回核心摘要，再补充项目决策、近期要事和其他项目印象。"""
    sync_index(cfg)
    project_name = normalize_project_name(project) or infer_project_slug(cwd, cfg.workspace_root)
    payload = {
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

    with open_db(cfg) as conn, transaction(conn, immediate=False):
        core = list_core_documents(conn)
        core.sort(key=lambda row: (_CORE_ORDER.get(row["rel_path"], len(_CORE_ORDER)), row["rel_path"]))
        payload["core_summaries"] = [_summary(row, core=True) for row in core]
        if not _fit_core_summaries(payload, limit):
            return payload

        card_project = resolve_project_filter(conn, project_name, active_cards_only=True)
        projects = list_active_projects(conn) if include_projects or card_project else []
        matches = [row for row in projects if card_project and row["project"] == card_project]
        current = matches[0] if matches else None
        if len(matches) > 1:
            try:
                rel_path = project_note_rel_path(cfg.memory_repo, card_project)
            except (OSError, ValueError):
                pass  # 已按元数据精确匹配，路径不可用时保留索引顺序。
            else:
                current = next((row for row in matches if row["rel_path"] == rel_path), current)
        if current is not None:
            entry = {"project": _safe_text(current["project"]), **_summary(current)}
            payload["current_project"] = entry
            if _estimate_tokens(payload) > limit:
                payload["budget_truncated"] = True
                if not _clip_text(payload, entry, "summary", limit):
                    payload["current_project"] = None

        if payload["current_project"] is not None:
            decisions = conn.execute(
                """SELECT id, title, salience, updated_at, summary, body, valid_until FROM documents
                   WHERE project = ? AND bucket = 'episodic' AND status = 'active'
                   ORDER BY salience DESC, updated_at DESC, id""",
                (resolve_project_filter(conn, project_name),),
            )
            for row in decisions:
                if len(payload["recent_project_decisions"]) == 3:
                    break
                if is_expired(row["valid_until"], now):
                    continue
                entry = {field: row[field] for field in _DECISION_FIELDS}
                entry.update(title=_safe_text(row["title"]),
                             summary=_clip_at_boundary(_safe_summary(row), _DECISION_SUMMARY_MAX_CHARS))
                if not _append_with_budget(payload, "recent_project_decisions", entry, "summary", limit):
                    break

        decision_ids = [entry["id"] for entry in payload["recent_project_decisions"]]
        for entry in _recent_highlights(cfg, conn, decision_ids, now):
            if not _append_with_budget(payload, "recent_highlights", entry, "title", limit):
                break

    if include_projects:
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
            if not _append_with_budget(payload, "active_projects", entry, "summary", limit):
                break
    return payload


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

    hits = search_memories(
        cfg, query, top_k=cfg.search.default_top_k if top_k is None else top_k,
        project=normalize_project_name(project), tier_filter=tier_filter,
        only_archive=only_archive, exact_project=exact_project,
    )
    for hit in hits:
        entry = hit.to_dict()
        entry["snippet"] = hit.snippet[:max(0, cfg.search.snippet_max_chars)]
        if not _append_with_budget(payload, "hits", entry, "snippet", limit):
            break
    record_project_search_hits(cfg, (row["id"] for row in payload["hits"] if row["bucket"] == "projects"))
    return payload


def memory_search(
    cfg: AppConfig, query: str, top_k: int | None = None, project: str = "", tier_filter: str = ""
) -> dict:
    """检索活跃核心、项目、情景和待处理收件箱的记忆摘要。"""
    return search_response(cfg, query, top_k, project=project, tier_filter=tier_filter, exact_project=True)


def memory_deep_recall(cfg: AppConfig, query: str, top_k: int | None = None) -> dict:
    """只检索冷层摘要，提示使用读取工具唤醒。"""
    return search_response(cfg, query, top_k, only_archive=True)


def _index_file(conn: sqlite3.Connection, path: Path, rel_path: str, bucket: str) -> None:
    """将刚落盘的静态内容及其规范化哈希同步到双路索引。"""
    doc, digest = parse_markdown_file(path, rel_path, bucket)
    upsert_document(conn, doc, digest, path.stat().st_mtime_ns)


def _read_content(body: str, rel_path: str) -> str:
    """优先保留完整段落，连同截断提示一起限制在 6000 字符。"""
    if len(body) <= _READ_MAX_CHARS:
        return body
    notice = f"\n\n[正文已截断。完整文件：{rel_path}]"
    if len(notice) >= _READ_MAX_CHARS:
        notice = "\n\n[正文已截断。完整文件见 rel_path。]"
    available = _READ_MAX_CHARS - len(notice)
    end = available
    for boundary in re.finditer(r"\n[ \t]*\n", body[:available]):
        end = boundary.start()
    return body[:end].rstrip() + notice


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
            selected.append({key: row[key] for key in ("id", "rel_path", "title", "link_type")})
            if _estimate_tokens(payload) > _READ_MAX_TOKENS:
                selected.pop()
                break


def memory_read(cfg: AppConfig, id_or_path: str) -> dict:
    """按 ID 或相对路径读取记忆，并在同一事务记录访问和冷层唤醒。"""
    for _ in range(2):
        sync_index(cfg)
        with open_db(cfg) as conn, transaction(conn):
            row = get_document_row(conn, id_or_path)
            if row is None:
                continue
            path = cfg.memory_repo / row["rel_path"]
            try:
                if path.stat().st_mtime_ns != row["file_mtime_ns"]:
                    continue
            except FileNotFoundError:
                continue

            reactivated = row["bucket"] == "archive"
            if reactivated:
                doc, _ = parse_markdown_file(path, row["rel_path"], "archive")
                doc, new_path, _ = reactivate_archived_doc(cfg.memory_repo, doc)
                # 按同一 ID 更新位置并替换双路全文行，避免级联删除既有访问统计。
                _index_file(conn, new_path, doc.rel_path, doc.bucket)
                row = get_document_row(conn, doc.id)

            hit_count = record_access(conn, row["id"], reactivated=reactivated)
            payload = {
                **{key: row[key] for key in ("id", "rel_path", "bucket", "title", "tier", "status", "project")},
                "tags": json.loads(row["tags_json"]),
                "hit_count": hit_count,
                "reactivated": reactivated,
                "content": _read_content(row["body"], row["rel_path"]),
            }
            _attach_read_links(payload, conn)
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
    if target == "core":
        from personal_memory.dream.lock import DreamLock

        with DreamLock(repo, purpose="harvest"), open_db(cfg) as conn, transaction(conn):
            path = append_core_proposal(repo, title, content, source_agent, tags, valid_until=deadline, related_ids=related)
        rel_path = to_rel_posix(repo, path)
        return {
            "status": "queued_for_approval", "id": None, "rel_path": rel_path,
            "proposal_path": rel_path, "message": "核心变更已写入待审批提案。",
        }

    if target == "project":
        with open_db(cfg) as conn, transaction(conn):
            doc, path = upsert_project_note(
                repo, project.strip(), title, content, salience, tags, source_agent, valid_until=valid_until,
                related_ids=related,
            )
            _index_file(conn, path, doc.rel_path, doc.bucket)
    else:
        writer = write_inbox_note if target == "inbox" else write_episodic_note
        doc, path = writer(repo, title, content, salience, tags, project, source_agent, valid_until=deadline,
                           related_ids=related)
        with open_db(cfg) as conn, transaction(conn):
            _index_file(conn, path, doc.rel_path, doc.bucket)

    return {"status": "ok", "id": doc.id, "rel_path": doc.rel_path, "message": "记忆已写入并建立索引。"}


def memory_correct(
    cfg: AppConfig, id_or_path: str, action: str, replacement_title: str = "",
    replacement_content: str = "", reason: str = "", source_agent: str = "",
) -> dict:
    """更正或归档非核心记忆，同步替换索引但保留原 ID 的访问统计。"""
    if action not in ("supersede", "archive"):
        raise ValueError("更正动作必须为 supersede 或 archive。")
    repo = cfg.memory_repo
    sync_index(cfg)
    created: list[Path] = []
    original: tuple[Path, str] | None = None
    old_changed = False
    result: dict[str, Any] = {}
    try:
        with open_db(cfg) as conn, transaction(conn):
            row = get_document_row(conn, id_or_path)
            if row is None:
                raise FileNotFoundError("未找到要更正的记忆。")
            old_path = repo / row["rel_path"]
            if row["bucket"] == "core" or to_rel_posix(repo, old_path).split("/")[0].casefold() == "core":
                raise ValueError("核心记忆不可直接更正或归档，请走提案审批。")
            doc, _ = parse_markdown_file(old_path, row["rel_path"], row["bucket"])
            original = old_path, old_path.read_bytes().decode("utf-8-sig")
            doc.updated_at = now_iso()
            doc.title, doc.body = _safe_text(doc.title), _safe_text(doc.body)
            doc.project = _safe_project(doc.project)
            doc.tags = [_safe_text(tag) for tag in doc.tags]
            doc.source_agent = _safe_text(doc.source_agent)
            if reason := _safe_text(reason or str(doc.extra_meta.get("correction_reason", ""))).strip():
                doc.extra_meta["correction_reason"] = reason

            stem = _safe_project(old_path.stem)
            if action == "archive":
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
            atomic_write_text(target, serialize_document(doc))
            if target != old_path:
                created.append(target)
                old_path.unlink()
            old_changed = True
            _index_file(conn, target, doc.rel_path, doc.bucket)

            content = _safe_text(replacement_content).strip()
            if action == "supersede" and content:
                if to_rel_posix(repo, repo / "episodic") != "episodic":
                    raise ValueError("更正目标不在 episodic/ 内。")
                replacement, path = write_episodic_note(
                    repo, _safe_text(replacement_title or doc.title), content, salience=doc.salience,
                    tags=doc.tags, project=doc.project, source_agent=_safe_agent(source_agent), supersedes=[doc.id],
                )
                created.append(path)
                _index_file(conn, path, replacement.rel_path, replacement.bucket)
                result.update(replacement_id=replacement.id, replacement_rel_path=replacement.rel_path)
            result.update(status=doc.status, id=doc.id, rel_path=doc.rel_path)
    except BaseException:
        # 文件先落盘、索引后提交；同轮出错时撤销尚未提交的文件更改。
        if old_changed and original is not None:
            atomic_write_text(*original)
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise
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
    from subprocess import CalledProcessError

    from personal_memory.dream.lock import DreamLock
    from personal_memory.storage.git_ops import git_commit_paths

    written: dict[str, bytes | None] = {}
    with DreamLock(cfg.memory_repo, purpose="harvest"):
        with open_db(cfg) as conn, transaction(conn):
            result = resolve_core_proposal(cfg.memory_repo, proposal_id, action, _safe_text(edited_content), written_blobs=written)
        sync_index(cfg)
        if result["mode"] == "rewrite" and (cfg.memory_repo / ".git").exists():
            try:
                git_commit_paths(cfg.memory_repo, written, f"MCP：{result['message']}", expected_blobs=written)
            except (OSError, RuntimeError, ValueError, CalledProcessError):
                result["message"] += "Git 快照未能完成，文件和索引已保存。"
        if result["mode"] == "rewrite" and action == "approve" and cfg.publish.enabled:
            try:
                from personal_memory.storage.publish import publish_memory_snapshot

                if publish_memory_snapshot(cfg)["errors"]:
                    result["message"] += "部分开场快照未能同步。"
            except Exception:
                result["message"] += "开场快照未能同步。"
    return result
