"""夜间做梦的四阶段编排、晨报和审计记录。"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from bisect import bisect_right
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from itertools import chain, groupby
from contextlib import ExitStack, closing
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

from personal_memory.config import AppConfig
from personal_memory.dream.decay import _available_path, _decay, _local_time, _repo_path, run_decay
from personal_memory.dream.llm_client import (
    DeepSeekClient, LLMClient, LLMClientError, TokenBudgetExceeded, estimate_prompt_tokens, llm_error_summary,
)
from personal_memory.dream.lock import DreamLock, DreamLockError
from personal_memory.dream.prompts import (
    DreamOutputError, DreamSchemaError, _fragment_time, _occurrence_time,
    bind_evidence, build_system_prompt, build_user_prompt, parse_dream_output, redact_user_prompt, withdrawn_sessions,
)
from personal_memory.dream.routing import (
    EpisodeBinding, RouteCatalog, RouteContext, RouteError, batch_channel, build_catalog, channel, check_project_updates,
    recheck_routes, route_bytes, select_routes,
)
from personal_memory.entity_meta import is_wechat_context, safe_people
from personal_memory.wechat_privacy import clean_wechat_text
from personal_memory.harvest.base import is_opaque_claude_project
from personal_memory.harvest.redactor import redact_text
from personal_memory.index import delete_document, open_db, sync_index, transaction, upsert_document
from personal_memory.index.embeddings import sync_embeddings_best_effort
from personal_memory.models import CHINA_TZ, MemoryDocument, is_expired, now_iso
from personal_memory.storage.git_ops import GitSnapshotConflictError, git_commit_paths, git_worktree_status
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file, serialize_document, sha256_text
from personal_memory.storage.repo import (
    ProjectIdentityError,
    _check_identity_conflict,
    _create_exclusive,
    _resolve_project_note,
    _write_project_update,
    append_core_proposal_with_bytes,
    infer_bucket,
    iter_indexable_files,
    upsert_daily_digest_with_bytes,
    write_episodic_note_with_bytes,
)

__all__ = ["run_dream"]

HarvestFn = Callable[..., Mapping[str, Any]]
_Fragment = tuple[MemoryDocument, str]
_Groups = dict[str, list[_Fragment]]
_MIN_COMPLETION_TOKENS = 128
_MAX_BATCH_TOKENS = 120_000
_MAX_BATCH_FRAGMENTS = 6
_UNSCOPED_MAX_BATCH_TOKENS = 60_000
_UNSCOPED_MAX_BATCH_FRAGMENTS = 6
_WECHAT_MAX_BATCH_FRAGMENTS = 4


def _batch_token_limit(project: str, remaining: int) -> int:
    return min(remaining, _MAX_BATCH_TOKENS if project else _UNSCOPED_MAX_BATCH_TOKENS)


class _DirtyDreamPath(RuntimeError):
    """做梦输出将覆盖未提交的已有改动。"""


class _UnreadableFragment(RuntimeError):
    """入批后复查时原片已不可读，撤销整个批次。"""


@dataclass(frozen=True, slots=True)
class _Batch:
    """同一项目内可独立落盘的源碎片和模型输入。"""

    project: str
    fragments: tuple[_Fragment, ...]
    prompt: str
    system_prompt: str
    input_tokens: int
    backfill: bool
    routes: RouteContext | None = None


def _is_backfill(doc: MemoryDocument) -> bool:
    return doc.rel_path.startswith("inbox/backfill/") or doc.extra_meta.get("kind") == "backfill_chunk"


def _report_bad_fragment(report: dict[str, Any], rel: str, error: BaseException | None = None,
                         *, fragments: tuple[_Fragment, ...] = ()) -> None:
    pending = rel.startswith("inbox/pending/")
    if error is None:
        cause = "的 YAML 元数据损坏"
    else:
        cause = "编码不是有效 UTF-8" if isinstance(error, UnicodeDecodeError) else "读取失败"
        if pending:
            report["unreadable_pending"] += 1
    path = clean_wechat_text(rel)
    reason = f"收件箱原片{cause}，已保留，待人工处理。"
    _mark_partial(report, f"{path}：{reason}")
    report["failed_batches"].append({
        "queue": "pending" if pending else "backfill", "reason": reason, "code": "unreadable", "sent": bool(fragments),
        "sources": [clean_wechat_text(doc.rel_path) for doc, _ in fragments] or [path],
    })


def _load_inputs(
    cfg: AppConfig, report: dict[str, Any], *, include_backfill: bool,
    previous: dict[tuple[str, str], MemoryDocument], now: datetime, harvest_preview: Any = None,
) -> tuple[_Groups, _Groups, dict[str, dict[str, MemoryDocument]], dict[str, str], RouteCatalog]:
    """读取即时与历史队列，并单独收集不允许替代的已确认核心正文。"""
    groups: _Groups = defaultdict(list)
    history: _Groups = defaultdict(list)
    active: dict[str, dict[str, MemoryDocument]] = defaultdict(dict)
    confirmed_core: dict[str, str] = {}
    project_cards: set[str] = set()
    originals: list[_Fragment] = []
    inbox: list[tuple[MemoryDocument, str]] = []
    workspace_name = cfg.workspace_root.name.casefold()
    repo = cfg.memory_repo.resolve()
    historical_files = (
        (path, path.relative_to(repo).as_posix(), "inbox")
        for path in sorted(_repo_path(repo, "inbox/backfill").glob("*.md"))
        if path.is_file() and not path.name.startswith(".")
    ) if include_backfill or report['targeted_retry'] else ()
    for path, rel_path, bucket in chain(iter_indexable_files(repo), historical_files):
        if bucket == "archive" or path.is_symlink() or rel_path.split("/", 1)[0] != bucket:
            continue
        if bucket == "core" and path.parent != repo / "core":
            continue
        try:
            doc, digest = parse_markdown_file(path, rel_path, bucket)
        except (UnicodeDecodeError, OSError) as exc:
            if bucket != "inbox":
                if isinstance(exc, FileNotFoundError):
                    continue
                raise
            _report_bad_fragment(report, rel_path, exc)
            continue
        if doc.extra_meta.get("frontmatter_error"):
            if bucket == "inbox":
                _report_bad_fragment(report, rel_path)
            continue
        if bucket == 'projects':
            originals.append((doc, digest))
            if doc.project:
                project_cards.add(doc.project)
        if doc.status != "active":
            if bucket == "episodic" and doc.status == "superseded":
                previous[(doc.project, doc.id)] = doc
            continue
        if bucket == "core":
            confirmed_core[path.name] = doc.body
        elif bucket == "inbox":
            inbox.append((doc, digest))
        elif bucket in ("projects", "episodic"):
            active[doc.project][doc.id] = doc

    for doc, digest in inbox:
        project = doc.project
        # 旧自动收割没有 cwd。合法卡片的同名归属可以确认项目身份。
        from_path = doc.extra_meta.get("project_from_path") is True
        legacy_opaque = (
            not from_path
            and doc.extra_meta.get("kind") in ("harvest_chunk", "backfill_chunk")
            and is_opaque_claude_project(project, doc.source_agent)
        )
        if not from_path and (legacy_opaque or project.casefold() == workspace_name) and project not in project_cards:
            project = ""
        if _is_backfill(doc):
            if include_backfill:
                history[project].append((doc, digest))
        else:
            groups[project].append((doc, digest))
    wechat = cfg.harvest.wechat
    excluded = {wechat.work_project.strip(), wechat.personal_project.strip()}
    excluded.update(name for name in project_cards if name.casefold() == workspace_name)
    _add_preview_chunks(groups, harvest_preview, history if include_backfill else None)
    work = chain(groups.get('wechat-work', ()), history.get('wechat-work', ()))
    enabled = any(doc.source_agent == 'wechat' and doc.extra_meta.get('wechat_scope') == 'work_aggregate'
                  for doc, _ in work)
    catalog = build_catalog(originals if enabled else (), now=now, excluded=excluded, repo=repo)
    # 尚未过滤暂停、日期、指定摘要或拆批。撤回只保留本地会话键，不借用其他原片作为依据。
    # 定向重试不调度历史片，但同会话撤回仍须核查，包括旧版放在 pending 的回溯片。
    context = inbox if report['targeted_retry'] else chain.from_iterable(chain(groups.values(), history.values()))
    withdrawn = withdrawn_sessions([doc for doc, _ in context])
    return groups, history, active, confirmed_core, replace(catalog, withdrawn_sessions=withdrawn)


def _snapshot(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _restore(path: Path, original: bytes | None) -> None:
    """回滚本批次已经落盘的文件，恢复原始字节。"""
    if original is None:
        path.unlink(missing_ok=True)
        return
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temp = Path(file.name)
        try:
            file.write(original)
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            file.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _restore_owned(path: Path, original: bytes | None, blobs: Mapping[str, bytes | None], rel: str) -> None:
    """回滚时保留已经由外部编辑替换的版本。"""
    if rel not in blobs or _snapshot(path) == blobs[rel]:
        _restore(path, original)


def _restore_cold_project(repo: Path, source: Path, archived: bytes, card: MemoryDocument,
                          blobs: Mapping[str, bytes | None], report: dict[str, Any]) -> None:
    """按一次迁移回滚，先保住原件，再撤销本批仍拥有的热卡。"""
    target = _repo_path(repo, card.rel_path)
    rel = redact_text(card.rel_path)[0]
    conflict = f"回滚时发现同 ID 活跃项目卡，已保留外部修改并跳过冷卡恢复，请人工核对 {rel}。"
    if _snapshot(target) != blobs[card.rel_path]:
        try:
            _check_identity_conflict(repo, card.id, ("projects",))
        except ProjectIdentityError:
            _mark_partial(report, conflict)
            return
    try:
        _create_exclusive(source, archived)
    except ProjectIdentityError:
        _mark_partial(report, f"回滚时归档路径已被占用，已保留现有文件，请人工核对 {rel}。")
        return
    _restore_owned(target, None, blobs, card.rel_path)
    # 冷卡刷盘期间热卡也可能被外部接管，只撤回刚恢复且字节未变的副本。
    if target.is_file():
        current, _ = parse_markdown_file(target, card.rel_path, "projects")
        if current.id == card.id:
            if _snapshot(source) == archived:
                source.unlink()
            _mark_partial(report, conflict)


def _apply_batch(
    cfg: AppConfig,
    project: str,
    fragments: tuple[_Fragment, ...],
    active_by_project: dict[str, dict[str, MemoryDocument]],
    previous: dict[tuple[str, str], MemoryDocument],
    response: dict[str, Any],
    now: datetime,
    dirty_before: dict[str, str],
    expected_blobs: dict[str, bytes | None],
    visible_ids: set[str],
    report: dict[str, Any],
    *, bindings: tuple[EpisodeBinding, ...], routes: RouteContext | None,
) -> tuple[dict[str, list[str]], list[MemoryDocument]]:
    """完成整批写入后冻结快照版本，普通写入异常时恢复已改文件。"""
    repo = cfg.memory_repo.resolve()
    active = active_by_project.get(project, {})
    written_cards: list[MemoryDocument] = []
    created: list[str] = []
    daily: list[str] = []
    updated: list[str] = []
    superseded: list[str] = []
    proposals: list[str] = []
    consumed: list[str] = []
    updated_ids: set[str] = set()
    blobs: dict[str, bytes | None] = {}
    source_blobs: dict[str, bytes] = {}
    timestamp = now.isoformat(timespec="seconds")
    backfill = _is_backfill(fragments[0][0])
    events = [_fragment_time(note) for note, _ in fragments]
    if backfill and any(event is None for event in events):
        raise DreamSchemaError("历史碎片缺少可用的发生时间。")
    first_event = min((event for event in events if event is not None), default=None)
    # 只看具体产物引用的时间，不能用同批另一条新片给旧决定刷新日期。
    event_by_id = {doc.id: event for (doc, _), event in zip(fragments, events, strict=True)}

    def source_time(item: dict) -> datetime | None:
        refs = [event_by_id[ref] for ref in item["source_ids"]]
        if any(t is None for t in refs):
            return None
        return min(refs)

    def newer_correction(doc: MemoryDocument, when: datetime | None) -> bool:
        manual = (doc.extra_meta.get("evidence_kind") == "manual_correction"
                  or (doc.bucket == "projects" and "\n## 更正前记录\n" in doc.body))
        changed = _occurrence_time(doc.updated_at) or _occurrence_time(doc.created_at)
        return manual and (changed is None or when is None or when <= changed)

    def repeats_corrected_version(item: dict, target_project: str, when: datetime | None) -> bool:
        """漏报替代 ID 时，按同项目已更正的旧卡原文核对，不推断无关事项。"""
        texts = [item["content"], item["title"]]
        texts.extend(note.body for note, _ in fragments if note.id in item["source_ids"])
        # 原片可能没有项目名。依本条最终归属查更正，其他项目不能压掉同名事实。
        for corrected in active_by_project.get(target_project, {}).values():
            if (corrected.bucket != "episodic" or corrected.project != target_project
                    or not newer_correction(corrected, when)):
                continue
            if corrected.id in item["supersedes_ids"]:
                return True
            # 使用装载时已读的 Markdown 版本。分支汇合或循环引用只访问一次。
            pending = list(corrected.supersedes)
            seen = {corrected.id}
            while pending:
                ref = pending.pop()
                if ref in seen:
                    continue
                seen.add(ref)
                ancestor = previous.get((target_project, ref))
                if ancestor is None:
                    continue
                pending.extend(ancestor.supersedes)
                if ref in item["supersedes_ids"]:
                    return True
                old = ancestor.body.strip().rstrip("。！？.!?")
                if old and any(old == text.strip().rstrip("。！？.!?") or (len(old) >= 4 and old in text)
                               for text in texts):
                    return True
                if (item["title"] == ancestor.title and len(item["title"]) >= 4
                        and item["title"] != corrected.title):
                    return True
        return False

    # 回溯同批仍沿用保守的最早日期。
    historical_at = first_event.isoformat() if backfill and first_event is not None else None
    with ExitStack() as undo:
        with open_db(cfg) as conn, transaction(conn):
            for note, digest in fragments:
                state = dirty_before.get(note.rel_path)
                queued = backfill or note.extra_meta.get("kind") in ("explicit_note", "harvest_chunk")
                if state and not (state == "??" and queued):
                    raise _DirtyDreamPath
                path = _repo_path(repo, note.rel_path)
                try:
                    source = path.read_bytes()
                    if sha256_text(source.decode("utf-8-sig")) != digest:
                        raise _DirtyDreamPath
                except (UnicodeDecodeError, OSError) as exc:
                    raise _UnreadableFragment(note.rel_path) from exc
                source_blobs[note.rel_path] = source

            # 原片摘要已复核，先校验全部项目更新，避免在后续条目被拒前写入日报或主卡。
            try:
                check_project_updates(response['project_updates'], {doc.id: doc for doc, _ in fragments}, project)
            except RouteError as exc:
                raise DreamSchemaError(str(exc), exc.code) from None
            try:
                recheck_routes(repo, bindings, routes, now=now, protected=dirty_before, expected_blobs=expected_blobs)
            except (ValueError, OSError) as exc:
                raise _DirtyDreamPath from exc

            if summary := response["daily_summary"]:
                day = (first_event or now).date().isoformat()
                rel = f"daily/{day}.md"
                if rel in dirty_before:
                    raise _DirtyDreamPath
                path = _repo_path(repo, rel)
                before = _snapshot(path)
                if rel in expected_blobs and expected_blobs[rel] != before:
                    raise _DirtyDreamPath
                _, _, written = upsert_daily_digest_with_bytes(
                    repo, day, clean_wechat_text(project), summary, source_ids=response["summary_source_ids"],
                    wechat_context=any(doc.source_agent == 'wechat' for doc, _ in fragments),
                )
                blobs[rel] = written
                undo.callback(_restore_owned, path, before, blobs, rel)
                daily.append(rel)

            for item in response["project_updates"]:
                target_project = project or item["project"]
                resolved = _resolve_project_note(repo, target_project)
                rel, cold = resolved.rel_path, resolved.archive_path
                if rel in dirty_before or cold in dirty_before:
                    raise _DirtyDreamPath
                path = _repo_path(repo, rel)
                before = _snapshot(path)
                if before != blobs.get(rel, expected_blobs.get(rel, before)):
                    raise _DirtyDreamPath
                if cold:
                    source = _repo_path(repo, cold)
                    archived = _snapshot(source)
                    if archived is None or sha256_text(archived.decode("utf-8-sig")) != resolved.digest:
                        raise _DirtyDreamPath
                project_history = historical_at
                when = source_time(item)
                if resolved.source is not None and newer_correction(resolved.source, when):
                    if when is None:
                        raise DreamSchemaError("缺少时间依据，不能覆盖人工更正的项目卡。")
                    project_history = when.isoformat()
                    report["protected_corrections"] += 1
                note, _, written = _write_project_update(
                    repo, resolved, target_project, item["title"], item["content"], salience=item["salience"],
                    tags=item["tags"], source_agent="dream", timestamp=timestamp, historical_at=project_history,
                    source_ids=item["source_ids"],
                )
                if cold:
                    blobs[cold] = None
                    undo.callback(_restore_cold_project, repo, source, archived, note, blobs, report)
                elif note.rel_path not in blobs:
                    undo.callback(_restore_owned, path, before, blobs, note.rel_path)
                blobs[note.rel_path] = written
                updated.append(note.rel_path)
                updated_ids.add(note.id)
                written_cards.append(note)

            _repo_path(repo, "episodic")
            related_candidates = {ref for item in response["episodic_items"] for ref in item.get("related_ids", [])}
            valid_related = set()
            for ref in related_candidates & visible_ids & active.keys():
                old = active[ref]
                try:
                    current, _ = parse_markdown_file(_repo_path(repo, old.rel_path), old.rel_path, old.bucket)
                except FileNotFoundError:
                    continue
                if (current.id == ref and current.project == old.project == project and current.status == 'active'
                        and not is_expired(current.valid_until, now) and not current.extra_meta.get('frontmatter_error')
                        and not (current.bucket == 'episodic' and is_wechat_context(current))):
                    valid_related.add(ref)
            replacements: dict[str, tuple[MemoryDocument, str]] = {}
            for item, binding in zip(response['episodic_items'], bindings, strict=True):
                target_project = binding.target_project
                ids = []
                when = source_time(item)
                if repeats_corrected_version(item, target_project, when):
                    # 原片照常归入 processed，不另造会与新决定并列检索的旧结论。
                    report["protected_corrections"] += 1
                    continue
                for doc_id in item["supersedes_ids"]:
                    old = active.get(doc_id)
                    if (target_project != project or doc_id not in visible_ids or doc_id in updated_ids
                            or old is None or old.bucket != "episodic"):
                        continue
                    try:
                        current, digest = parse_markdown_file(_repo_path(repo, old.rel_path), old.rel_path, old.bucket)
                    except FileNotFoundError:
                        continue
                    if (current.id != doc_id or not current.project == old.project == target_project
                            or current.status != 'active' or is_expired(current.valid_until, now)
                            or is_wechat_context(current) or current.extra_meta.get('frontmatter_error')):
                        continue
                    if newer_correction(current, when):
                        raise _DirtyDreamPath
                    if backfill and first_event is not None:
                        previous_time = _occurrence_time(current.updated_at) or _occurrence_time(current.created_at)
                        if previous_time is None or previous_time >= first_event:
                            continue
                    if current.rel_path in dirty_before:
                        raise _DirtyDreamPath
                    replacements[doc_id] = (current, digest)
                    ids.append(doc_id)
                extra_meta = {"source_ids": item["source_ids"], "evidence_kind": item["evidence_kind"]}
                if backfill:
                    extra_meta['source_kind'] = 'backfill'
                    if not binding.extra_meta:
                        extra_meta['event_time'] = historical_at
                extra_meta.update({k: list(v) if isinstance(v, tuple) else v for k, v in binding.extra_meta.items()})
                related = list(binding.related_ids) if binding.routed else [
                    ref for ref in binding.related_ids if target_project == project and ref in valid_related]
                note, path, written = write_episodic_note_with_bytes(
                    repo, item["title"], item["content"], project=target_project, source_agent="dream",
                    salience=item["salience"], tags=item["tags"], supersedes=ids,
                    timestamp=historical_at or timestamp, valid_until=item["valid_until"],
                    related_ids=related,
                    extra_meta=extra_meta,
                )
                undo.callback(_restore_owned, path, None, blobs, note.rel_path)
                blobs[note.rel_path] = written
                created.append(note.rel_path)
                written_cards.append(note)

            if response["core_proposals"]:
                # 存储层使用实际日期命名，预留跨午夜时的回滚快照。
                today = datetime.now(CHINA_TZ).date()
                originals = {}
                for offset in (0, 1):
                    day = today + timedelta(days=offset)
                    rel = f"proposals/{day}-core-proposal.md"
                    if rel in dirty_before:
                        raise _DirtyDreamPath
                    path = _repo_path(repo, rel)
                    originals[path] = _snapshot(path)
                touched = set()
                for item in response["core_proposals"]:
                    for path in touched:
                        if _snapshot(path) != blobs[path.relative_to(repo).as_posix()]:
                            raise _DirtyDreamPath
                    path, written = append_core_proposal_with_bytes(
                        repo, item["title"], item["suggested_markdown"], source_agent="dream",
                        target_file=item["target_file"], reason=item["reason"],
                    )
                    rel = path.relative_to(repo).as_posix()
                    if path not in touched:
                        undo.callback(_restore_owned, path, originals[path], blobs, rel)
                        touched.add(path)
                    blobs[rel] = written
                    proposals.append(rel)

            for doc, digest in replacements.values():
                path = _repo_path(repo, doc.rel_path)
                before = _snapshot(path)
                if before is None or sha256_text(before.decode("utf-8-sig")) != digest:
                    raise _DirtyDreamPath
                doc.status = "superseded"
                doc.updated_at = now.isoformat(timespec="seconds")
                blobs[doc.rel_path] = atomic_write_text(path, serialize_document(doc))
                undo.callback(_restore_owned, path, before, blobs, doc.rel_path)
                superseded.append(doc.rel_path)

            protected_destinations = {repo / rel for rel in dirty_before if rel.startswith("inbox/processed/")}
            for note, _ in fragments:
                path = _repo_path(repo, note.rel_path)
                dest = _available_path(_repo_path(repo, f"inbox/processed/{now:%Y-%m}/{path.name}"),
                                       protected_destinations)
                frozen_source = source_blobs[note.rel_path]
                if _snapshot(path) != frozen_source:
                    raise _DirtyDreamPath
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(path, dest)
                undo.callback(os.replace, dest, path)
                rel = dest.relative_to(repo).as_posix()
                blobs[note.rel_path] = None
                blobs[rel] = frozen_source
                consumed.append(rel)
        undo.pop_all()

    expected_blobs.update(blobs)
    return {"created": created, "daily": daily, "updated": updated, "superseded": superseded,
            "proposals": proposals, "processed": consumed, "changed_paths": list(blobs)}, written_cards


def _record_run(cfg: AppConfig, report: dict[str, Any], *, finished_at: str | None = None) -> None:
    """落盘运行审计，仅保存状态、计数、路径与安全错误摘要。"""
    with open_db(cfg) as conn:
        conn.execute(
            """
            INSERT INTO dream_runs (
                run_id, started_at, finished_at, status, harvested_count, inbox_consumed,
                docs_created, docs_updated, docs_archived, proposals_count, tokens_used,
                git_commit_sha, report_path, error_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                finished_at = excluded.finished_at, status = excluded.status,
                harvested_count = excluded.harvested_count, inbox_consumed = excluded.inbox_consumed,
                docs_created = excluded.docs_created, docs_updated = excluded.docs_updated,
                docs_archived = excluded.docs_archived, proposals_count = excluded.proposals_count,
                tokens_used = excluded.tokens_used, git_commit_sha = excluded.git_commit_sha,
                report_path = excluded.report_path, error_message = excluded.error_message
            """,
            (
                report["run_id"], report["started_at"], finished_at, report["status"], report["harvested_count"],
                len(report["processed"]), len(report["created"]), len(report["updated"]), len(report["archived"]),
                len(report["proposals"]), report["tokens_used"], report["git_commit_sha"], report["report_path"],
                report["error_message"],
            ),
        )


def _write_report(cfg: AppConfig, report: dict[str, Any], day: str) -> None:
    """将本次操作与待审批入口写入晨报。"""
    path = _repo_path(cfg.memory_repo, f"logs/{day}-dream-report.md")
    try:
        previous = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        previous = ""
    # 同一轮若因快照冲突重写报告，只替换本轮，不能重复追加或覆盖早先的轮次。
    if "_report_prefix" not in report:
        report["_report_prefix"] = previous
    previous = report["_report_prefix"]
    heading = (f"## 续跑记录（{report['report_time']} · {report['queue_source']}）"
               if previous else f"# {day} 做梦晨报")
    lines = [
        heading, "", f"- 状态：{report['status']}", f"- 收割数：{report['harvested_count']}",
        f"- 消化数：{len(report['processed'])}", f"- Token 用量：{report['tokens_used']}",
        f"- 即时队列消化：{len(report['processed']) - report['backfill_consumed']}",
        f"- 历史回溯消化：{report['backfill_consumed']}",
        f"- 保护较新人工更正的次数：{report['protected_corrections']}",
        f"- 预先暂停未发送：{report['held_count']} 片",
        f"- 本轮实际尝试：{report['attempted_batches']} 批 / {report['attempted_fragments']} 片",
        f"- 本轮校验退回：{report['rejected_batches']} 批 / {report['rejected_fragments']} 片",
        f"- 前轮异常后按小批安排的旧原片：{report['retry_candidates']}",
        f"- 待审提案数：{len(report['proposals'])}", "- [待审提案目录](../proposals/)",
    ]
    if report["error_message"]:
        lines.append(f"- 进度说明：{report['error_message']}")
    categories = {
        "预先暂停未发送的原片": [f"{i['queue']} · {i['source']} · {i['attempts']} 次 · {i['code']}"
                            for i in report['held_fragments']],
        "本轮尝试明细": [f"{i['queue']} · {i['fragments']} 片 · {i['tokens_used']} token · {i['code']}"
                       for i in report['attempts']],
        "保留原片的批次": [f"{item['queue']} · {'已尝试' if item.get('sent') else '未发送'} · "
                           f"{item.get('code', 'unreadable')} · {'、'.join(item['sources'])}：{item['reason']}"
                           for item in report["failed_batches"]],
        "新增情景记忆": report["created"], "每日日志": list(dict.fromkeys(report["daily"])),
        "更新项目背景": report["updated"], "替代旧记忆": report["superseded"],
        "冷层沉降": [f"{item['rel_path']} → {item['archive_path']}" for item in report["archived"]],
        "沉降失败": [f"{item['rel_path']}：{item['reason']}" for item in report["decay_failures"]],
        "待审核心提案": [f"[{rel}](../{rel})" for rel in dict.fromkeys(report["proposals"])],
    }
    level = "###" if previous else "##"
    for title, items in categories.items():
        lines.extend(("", f"{level} {title}（{len(items)}）", ""))
        lines.extend(f"- {item}" for item in items or ["无"])
    prefix = previous.rstrip("\n") + "\n\n---\n\n" if previous else ""
    atomic_write_text(path, prefix + "\n".join(lines))
    report["report_path"] = path.relative_to(cfg.memory_repo.resolve()).as_posix()


def _harvest(cfg: AppConfig, harvest_fn: HarvestFn | None, *, dry_run: bool) -> Mapping[str, Any]:
    """延迟加载可选收割入口；具体收割实现负责自身的数据访问范围。"""
    if harvest_fn is None:
        try:
            from personal_memory.harvest import run_harvest
        except ImportError:
            raise RuntimeError("收割入口尚未就绪。") from None
        harvest_fn = run_harvest
    result = harvest_fn(cfg, dry_run=dry_run)
    if not isinstance(result, Mapping) or result.get("status") == "locked":
        raise RuntimeError("收割阶段未完成。")
    errors = result.get("errors", [])
    if not isinstance(errors, list) or (result.get("status") == "failed" and not errors):
        raise RuntimeError("收割阶段未完成。")
    count = result.get("harvested_count", 0)
    if type(count) is not int or count < 0:
        raise RuntimeError("收割数量无效。")
    return result


def _add_preview_chunks(groups: _Groups, chunks: Any, history: _Groups | None) -> None:
    """将收割预览的内存片段加入项目分组，无需创建假 Markdown 文件。"""
    if not isinstance(chunks, (list, tuple)):
        return
    for index, item in enumerate(chunks, 1):
        if not isinstance(item, Mapping):
            continue
        body = item.get("text", item.get("content"))
        if not isinstance(body, str) or not body.strip():
            continue
        project = item.get("project", "")
        title = item.get("title", "会话收割片段")
        source_agent = item.get("source_agent", "manual")
        doc = MemoryDocument(
            id=f"preview-harvest-{index}", rel_path="", bucket="inbox", body=body,
            title=title if isinstance(title, str) else "会话收割片段",
            project=project if isinstance(project, str) else "",
            source_agent=source_agent if isinstance(source_agent, str) else "manual",
        )
        doc.extra_meta = {key: item[key] for key in ('event_time', 'kind', 'session_id', 'event_time_estimated',
                                                    'wechat_scope', 'conversation_name') if key in item}
        if doc.source_agent == 'wechat':
            doc.extra_meta['people'] = list(safe_people(item.get('people')))
            doc.body = clean_wechat_text(doc.body)
        destination = history if _is_backfill(doc) else groups
        if destination is not None:
            destination.setdefault(doc.project, []).append((doc, ""))


def _candidate(doc: MemoryDocument) -> dict[str, str]:
    return {"id": doc.id, "title": doc.title, "updated_at": doc.updated_at}


def _make_batch(
    project: str, fragments: tuple[_Fragment, ...], known: list[dict[str, str]], core: Mapping[str, str],
    *, catalog: RouteCatalog | None = None, limit: int | None = None,
) -> _Batch:
    docs = [doc for doc, _ in fragments]
    baseline = redact_user_prompt(build_user_prompt(project, docs, known, confirmed_core=core))
    budget = _batch_token_limit(project, limit if limit is not None else _MAX_BATCH_TOKENS)
    routes = select_routes(catalog, docs, project=project)
    scope = batch_channel(project, docs)
    system = build_system_prompt(scope, named=bool(project))
    prompt = baseline
    while routes.visible:
        rows = routes.rows
        trial = redact_user_prompt(build_user_prompt(project, docs, known, confirmed_core=core, known_projects=rows))
        actual = json.loads(trial).get('known_projects', [])
        if actual != rows:
            routes = routes.subset(row['ref'] for row in rows if row in actual)
            continue
        routed_system = build_system_prompt(scope, route_ref=rows[0]['ref'])
        cost = estimate_prompt_tokens(routed_system, trial)
        if cost - estimate_prompt_tokens(system, baseline) <= 2048 and cost + _MIN_COMPLETION_TOKENS <= budget:
            system, prompt = routed_system, trial
            break
        routes = routes.subset(list(routes.visible)[:-1])
    return _Batch(project, fragments, prompt, system, estimate_prompt_tokens(system, prompt), _is_backfill(docs[0]), routes)


def _project_batches(
    project: str, fragments: list[_Fragment], known: list[dict[str, str]], limit: int, core: Mapping[str, str],
    *, catalog: RouteCatalog | None = None,
) -> Iterator[_Batch]:
    """即时队列按发生日聚合，历史队列按发生时间顺序合批。"""
    limit = _batch_token_limit(project, limit)
    max_fragments = _MAX_BATCH_FRAGMENTS if project else _UNSCOPED_MAX_BATCH_FRAGMENTS
    current = None
    current_key = None
    earliest = datetime.min.replace(tzinfo=CHINA_TZ)
    for fragment in sorted(fragments, key=lambda item: _fragment_time(item[0]) or earliest):
        doc = fragment[0]
        occurred = _fragment_time(doc)
        scope = channel(project, doc)
        key = (occurred.date() if occurred else None, scope)
        cap = _WECHAT_MAX_BATCH_FRAGMENTS if scope else max_fragments
        if current and (key != current_key or len(current.fragments) >= cap):
            yield current
            current = None
        current_key = key
        candidate = _make_batch(project, (*current.fragments, fragment) if current else (fragment,), known, core, catalog=catalog, limit=limit)
        if current and candidate.input_tokens + _MIN_COMPLETION_TOKENS > limit:
            yield current
            candidate = _make_batch(project, (fragment,), known, core, catalog=catalog, limit=limit)
        if candidate.input_tokens + _MIN_COMPLETION_TOKENS > limit:
            yield candidate
            current = None
        else:
            current = candidate
    if current:
        yield current


def _last_served_project(cfg: AppConfig) -> str | None:
    """旧数据库自动补建单行调度状态。"""
    with open_db(cfg) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS dream_schedule (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                last_project TEXT NOT NULL
            )
        """)
        row = conn.execute("SELECT last_project FROM dream_schedule WHERE singleton = 1").fetchone()
        return row[0] if row is not None else None


def _save_served_project(cfg: AppConfig, project: str) -> None:
    with open_db(cfg) as conn:
        conn.execute("""
            INSERT INTO dream_schedule (singleton, last_project) VALUES (1, ?)
            ON CONFLICT(singleton) DO UPDATE SET last_project = excluded.last_project
        """, (project,))


def _prepare_history_batches(
    history: _Groups, known: dict[str, list[dict[str, str]]], limit: int, core: Mapping[str, str],
    *, max_days: int | None = None, catalog: RouteCatalog | None = None, counts: dict[str, int] | None = None,
) -> Iterator[_Batch]:
    """历史回溯按发生日期从近到远倒序消化；同天内按项目分批、不跨天混批。"""
    by_day: dict[Any, _Groups] = defaultdict(lambda: defaultdict(list))
    for project, fragments in history.items():
        for fragment in fragments:
            occurred = _fragment_time(fragment[0])
            day_key = occurred.date() if occurred is not None else datetime.min.date()
            by_day[day_key][project].append(fragment)
    ordered_days = sorted(by_day, reverse=True)
    if max_days is not None and max_days > 0:
        ordered_days = ordered_days[:max_days]
    for day_key in ordered_days:
        day_groups = by_day[day_key]
        for project in sorted(day_groups):
            yield from _pending_batches(project, day_groups[project], known.get(project, []), limit, core,
                                        [], counts or {}, catalog=catalog)


def _retry_state(cfg: AppConfig, dry_run: bool, reasons: dict[str, str]) -> tuple[list[datetime], dict[str, int]]:
    """新审计按原件内容指纹记失败次数。没有逐片记录的旧版运行只用于保守拆批。"""
    if not cfg.db_path.is_file():
        return [], {}
    uri = cfg.db_path.resolve().as_uri() + "?mode=ro"
    if dry_run:
        wal = cfg.db_path.with_name(cfg.db_path.name + "-wal")
        if wal.exists() and wal.stat().st_size > 32:
            # 预览不得打开活跃 WAL，衰减预览会报告相同的未检查点状态。
            return [], {}
        uri += "&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "dream_fragment_failures" in tables:
            counts = {}
            for digest, attempts, code in conn.execute('SELECT digest, attempts, reason FROM dream_fragment_failures'):
                counts[digest] = attempts
                reasons[digest] = code
            return [], counts
        if "dream_runs" not in tables:
            return [], {}
        columns = {row[1] for row in conn.execute("PRAGMA table_info(dream_runs)")}
        daily_only = "AND COALESCE(task_type, 'dream') = 'dream'" if "task_type" in columns else ""
        rows = conn.execute(f"""
            SELECT finished_at, status, error_message FROM dream_runs
            WHERE finished_at IS NOT NULL {daily_only} ORDER BY rowid DESC LIMIT 2
        """).fetchall()
    windows = []
    for finished, status, message in rows:
        if status not in ("partial", "failed") or not any(
            word in (message or "") for word in ("模型输出未通过校验", "未返回完整的 JSON", "未返回有效的 token", "无法确认用量")
        ):
            break
        timestamp = _occurrence_time(finished)
        if timestamp is not None:
            windows.append(timestamp)
    return windows, {}


def _remember_failure(cfg: AppConfig, batch: _Batch, reason: str) -> None:
    """只记实际发给模型且未能处理的原片，不把预算不足、写冲突记成模型失败。"""
    with open_db(cfg) as conn, transaction(conn):
        conn.execute("""CREATE TABLE IF NOT EXISTS dream_fragment_failures (
            digest TEXT PRIMARY KEY, attempts INTEGER NOT NULL, reason TEXT NOT NULL)""")
        conn.executemany("""INSERT INTO dream_fragment_failures VALUES (?, 1, ?)
            ON CONFLICT(digest) DO UPDATE SET attempts=attempts+1, reason=excluded.reason""",
            [(digest, reason) for _, digest in batch.fragments])


def _remove_holds(groups: _Groups, counts: dict[str, int], reasons: dict[str, str], report: dict[str, Any]) -> None:
    for project in list(groups):
        ready = []
        for doc, digest in groups[project]:
            if counts.get(digest, 0) < 3:
                ready.append((doc, digest))
                continue
            _mark_partial(report, '连续失败至少三次的原片已暂停自动重试，保留原件待核。')
            report['held_count'] += 1
            report['held_fragments'].append(dict(queue='backfill' if _is_backfill(doc) else 'pending',
                                                 code=reasons[digest], attempts=counts[digest], sent=False,
                                                 source=clean_wechat_text(doc.rel_path)))
        if ready:
            groups[project] = ready
        else:
            del groups[project]


def _retry_limit(fragment: _Fragment, windows: list[datetime], counts: dict[str, int]) -> int:
    doc, digest = fragment
    created = _occurrence_time(doc.created_at)
    attempts = counts.get(digest, 0)
    if windows and created is not None:
        attempts = sum(created <= cutoff for cutoff in windows)
    return (0, 3, 1)[min(attempts, 2)]


def _pending_batches(
    project: str, fragments: list[_Fragment], known: list[dict[str, str]], limit: int,
    core: Mapping[str, str], windows: list[datetime], counts: dict[str, int], *, catalog: RouteCatalog | None = None,
) -> Iterator[_Batch]:
    """前轮异常后，按年龄保守分批，不将一次出错的旧原片和新片打包。"""
    if not windows and not counts:
        yield from _project_batches(project, fragments, known, limit, core, catalog=catalog)
        return
    ordered = sorted(fragments, key=lambda f: _fragment_time(f[0]) or datetime.min.replace(tzinfo=CHINA_TZ))
    for size, group in groupby(ordered, key=lambda f: _retry_limit(f, windows, counts)):
        for batch in _project_batches(project, list(group), known, limit, core, catalog=catalog):
            if not size or len(batch.fragments) <= size:
                yield batch
            else:
                for offset in range(0, len(batch.fragments), size):
                    yield _make_batch(project, batch.fragments[offset:offset + size], known, core, catalog=catalog, limit=limit)


def _prepare_batches(
    groups: _Groups, known: dict[str, list[dict[str, str]]], limit: int, core: Mapping[str, str],
    *, after: str | None = None, windows: list[datetime] | None = None, counts: dict[str, int] | None = None,
    catalog: RouteCatalog | None = None,
) -> Iterator[_Batch]:
    """从上轮最后获服务的项目之后开始，再于本轮项目间轮转。"""
    order = sorted(groups)
    start = bisect_right(order, after) if after is not None else 0
    projects = deque(_pending_batches(project, groups[project], known.get(project, []), limit, core,
                                       windows or [], counts or {}, catalog=catalog)
                     for project in order[start:] + order[:start])
    while projects:
        project_batches = projects.popleft()
        batch = next(project_batches, None)
        if batch is not None:
            yield batch
            projects.append(project_batches)


def _mark_partial(report: dict[str, Any], message: str) -> None:
    """合并不同类型的受控失败，保留先前的诊断。"""
    report["status"] = "dry_run_partial" if report["status"].startswith("dry_run") else "partial"
    if message not in report["issues"]:
        report["issues"].append(message)
    report["error_message"] = " ".join(report["issues"])


def _protected_worktree(
    cfg: AppConfig, before: dict[str, str], expected_blobs: dict[str, bytes | None],
) -> dict[str, str]:
    """保留原有草稿，也保护本轮已写路径上的后续人工编辑。"""
    if not (cfg.memory_repo / ".git").exists():
        return before
    current = git_worktree_status(cfg.memory_repo)
    protected = before | {path: state for path, state in current.items() if path not in expected_blobs}
    for path, blob in expected_blobs.items():
        if _snapshot(_repo_path(cfg.memory_repo, path)) != blob:
            protected[path] = " M"
    return protected


def _preview_batch(batch: _Batch, limit: int) -> dict[str, Any]:
    """仅从逐字段脱敏后的实际模型输入构造摘要。"""
    prompt = json.loads(batch.prompt)
    return {
        "project": prompt["project"], "fragment_count": len(batch.fragments),
        "queue": "backfill" if batch.backfill else "pending",
        "estimated_prompt_tokens": batch.input_tokens,
        "known_projects_count": len(prompt.get('known_projects', [])),
        "known_projects_bytes": route_bytes(prompt.get('known_projects', [])),
        "fits_budget": batch.input_tokens + _MIN_COMPLETION_TOKENS <= _batch_token_limit(batch.project, limit),
        "prompt_summary": {
            "active_memories": prompt["active_memories"],
            "user_utterances": prompt["user_utterances"],
            "fragments": [dict(item, content=item["content"][:180]) for item in prompt["fragments"]],
        },
    }


def _extract(
    cfg: AppConfig, client: LLMClient, report: dict[str, Any], now: datetime,
    batches: Iterator[_Batch], active: dict[str, dict[str, MemoryDocument]],
    known: dict[str, list[dict[str, str]]], dirty_before: dict[str, str],
    expected_blobs: dict[str, bytes | None], core: Mapping[str, str], backfill_created: set[str],
    previous: dict[tuple[str, str], MemoryDocument],
) -> None:
    """生成器先穷尽即时批次，再用剩余额度处理历史，失败原片留在原队列。"""
    def retain(batch: _Batch, reason: str, code: str, *, sent: bool = True) -> None:
        _mark_partial(report, reason)
        if sent:
            attempt['code'] = code
        report['failed_batches'].append({
            'queue': 'backfill' if batch.backfill else 'pending', 'reason': reason, 'code': code,
            'sent': sent, 'tokens_used': client.tokens_used - before_request if sent else 0,
            'sources': [clean_wechat_text(doc.rel_path) for doc, _ in batch.fragments],
        })

    reset = getattr(client, "reset_budget", None)
    if callable(reset):
        reset()
    start_used = client.tokens_used
    limit = cfg.dream.max_tokens_per_run
    budget_message = "Token 预算不足，无法处理的批次保留在待处理收件箱。"
    last_served = None
    model_failed = False
    service_json_failures = 0
    try:
        for batch in batches:
            if limit - (client.tokens_used - start_used) <= _MIN_COMPLETION_TOKENS:
                _mark_partial(report, budget_message)
                break
            pending = deque([batch.fragments])
            while pending:
                # 二分后的后半批必须等前半批成功更新目录后再生成提示词。
                fragments = pending.popleft()
                remaining = _batch_token_limit(batch.project, limit - (client.tokens_used - start_used))
                current = batch
                if fragments is not batch.fragments or batch.input_tokens + _MIN_COMPLETION_TOKENS > remaining:
                    current = _make_batch(batch.project, fragments, known[batch.project], core,
                                          catalog=batch.routes.catalog if batch.routes else None, limit=remaining)
                if current.input_tokens + _MIN_COMPLETION_TOKENS > remaining:
                    if len(current.fragments) == 1:
                        retain(current, budget_message, 'budget', sent=False)
                        continue
                    middle = len(current.fragments) // 2
                    pending.appendleft(fragments[middle:])
                    pending.appendleft(fragments[:middle])
                    continue
                before_request = client.tokens_used
                attempt = dict(queue='backfill' if current.backfill else 'pending', fragments=len(fragments),
                               code='interrupted', sent=True)
                report['attempts'].append(attempt)
                report['attempted_batches'] += 1
                report['attempted_fragments'] += len(fragments)
                try:
                    try:
                        raw = client.complete(current.system_prompt, current.prompt)
                    except DreamOutputError:
                        raise DreamSchemaError("客户端未返回有效响应。") from None
                    if not current.backfill:
                        last_served = current.project
                    if client.tokens_used - start_used > limit:
                        raise TokenBudgetExceeded("累计 token 用量超出预算。")
                    context = json.loads(current.prompt)
                    # 提示词中的项目名已脱敏，只能用本地原始归属做校验与落盘。
                    response = parse_dream_output(raw, scoped_project=current.project,
                                                  batch_ids=[doc.id for doc, _ in current.fragments], routes=current.routes)
                    bindings = bind_evidence(response, [doc for doc, _ in current.fragments], routes=current.routes)
                    protected = _protected_worktree(cfg, dirty_before, expected_blobs)
                    changes, written_cards = _apply_batch(
                        cfg, current.project, current.fragments, active, previous,
                        response, now, protected, expected_blobs, {item["id"] for item in context["active_memories"]}, report,
                        bindings=bindings, routes=current.routes,
                    )
                except TokenBudgetExceeded:
                    service_json_failures = 0
                    retain(current, budget_message, 'budget')
                except LLMClientError as exc:
                    model_failed = True
                    summary = llm_error_summary(exc)
                    code = next((key for text, key in (('无法确认用量', 'usage_unknown'),
                                                        ('未返回完整的 JSON', 'service_json'),
                                                        ('未返回有效的 token', 'service_usage'))
                                 if text in summary), 'service_error')
                    if code == 'service_json':
                        service_json_failures += 1
                        _remember_failure(cfg, current, code)
                        retain(current, f'{summary}未消化的源碎片已保留。', code)
                        if service_json_failures >= 3:
                            return
                        continue
                    service_json_failures = 0
                    if code != 'service_error':
                        _remember_failure(cfg, current, code)
                    retain(current, f'{summary}未消化的源碎片已保留。', code)
                    return
                except DreamOutputError as exc:
                    service_json_failures = 0
                    model_failed = True
                    report['rejected_batches'] += 1
                    report['rejected_fragments'] += len(fragments)
                    _remember_failure(cfg, current, exc.code)
                    retain(current, f'模型输出未通过校验，源碎片已保留。{exc}', exc.code)
                except _UnreadableFragment as exc:
                    service_json_failures = 0
                    attempt['code'] = 'unreadable'
                    _report_bad_fragment(report, str(exc), exc.__cause__, fragments=current.fragments)
                except ProjectIdentityError as exc:
                    service_json_failures = 0
                    retain(current, f'{exc}已保留源碎片。', 'project_identity')
                except _DirtyDreamPath:
                    service_json_failures = 0
                    retain(current, '目标或来源含已有未提交改动，已保留源碎片。', 'write_conflict')
                else:
                    service_json_failures = 0
                    attempt['code'] = 'success'
                    # 分批生成器持有目录列表的引用，成功落盘后才原位更新对应项目。
                    replaced = {ref for doc in written_cards if doc.bucket == "episodic" for ref in doc.supersedes}
                    if replaced:
                        catalog = known[current.project]
                        catalog[:] = [row for row in catalog if row["id"] not in replaced]
                        for ref in replaced:
                            active[current.project].pop(ref, None)
                    for doc in written_cards:
                        docs = active.setdefault(doc.project, {})
                        catalog = known.setdefault(doc.project, [])
                        if doc.id in docs:
                            catalog[:] = [row for row in catalog if row["id"] != doc.id]
                            del docs[doc.id]
                        if doc.status == "active":
                            docs[doc.id] = doc
                            if doc.bucket != 'episodic' or not is_wechat_context(doc):
                                catalog.append(_candidate(doc))
                    for field, paths in changes.items():
                        report[field].extend(paths)
                    report["discarded_count"] += response["discarded_count"]
                    if current.backfill:
                        report["backfill_consumed"] += len(changes["processed"])
                        backfill_created.update(changes["created"])
                finally:
                    attempt['tokens_used'] = client.tokens_used - before_request
                    # 响应丢失但已花掉预算也算一次即时队列的服务机会。
                    if not current.backfill and client.tokens_used > before_request:
                        last_served = current.project
    finally:
        report["tokens_used"] = client.tokens_used - start_used
        if model_failed and not report["processed"]:
            report["status"] = "failed"
        if last_served is not None and not report['targeted_retry']:
            _save_served_project(cfg, last_served)


def _sync_dream_changes(cfg: AppConfig, blobs: Mapping[str, bytes | None]) -> dict[str, int]:
    """定向重试或原片不可读时只同步本轮已落盘的改动，避免全扫或误删。"""
    upserted = deleted = 0
    with open_db(cfg) as conn, transaction(conn):
        for rel, expected in blobs.items():
            bucket = infer_bucket(rel)
            if not bucket:
                continue
            path = _repo_path(cfg.memory_repo, rel)
            if _snapshot(path) != expected:
                continue
            if expected is None:
                # 冷热迁移由新位置按原 ID 更新，不能先删旧位置导致访问统计级联丢失。
                if bucket == "inbox":
                    row = conn.execute("SELECT id FROM documents WHERE rel_path = ?", (rel,)).fetchone()
                    if row:
                        delete_document(conn, row[0])
                        deleted += 1
                continue
            mtime = path.stat().st_mtime_ns
            doc, digest = parse_markdown_file(path, rel, bucket)
            if digest == sha256_text(expected.decode("utf-8-sig")):
                upsert_document(conn, doc, digest, mtime)
                upserted += 1
        total = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    return {"upserted": upserted, "deleted": deleted, "total": total}


def _continue_dream(
    cfg: AppConfig, report: dict[str, Any], now: datetime, *, dry_run: bool,
    skip_harvest: bool, skip_llm: bool, llm_client: LLMClient | None, harvest_fn: HarvestFn | None,
    dirty_before: dict[str, str], expected_blobs: dict[str, bytes | None], include_backfill: bool,
    backfill_days: int | None = None, selected: set[str] | None = None,
) -> None:
    """在既定锁域中完成收割、提炼和衰减；预览时仅计算。"""
    harvest_preview: Any = None
    if not skip_harvest and cfg.harvest.enabled:
        try:
            harvested = _harvest(cfg, harvest_fn, dry_run=dry_run)
            report["harvested_count"] = harvested.get("harvested_count", 0)
            if dry_run:
                harvest_preview = harvested.get("preview_chunks")
            if errors := harvested.get("errors"):
                message = f"收割阶段有 {len(errors)} 个来源文件读取失败，已保留成功读取的内容。"
                if dry_run:
                    report.update(status="dry_run_partial", error_message=message)
                else:
                    _mark_partial(report, message)
        except Exception:
            report["error_message"] = "收割阶段未完成，请检查入口或使用 --skip-harvest。"
            report["status"] = "dry_run_partial" if dry_run else "failed"
            if not dry_run:
                return

    backfill_created: set[str] = set()
    if not skip_llm and (dry_run or cfg.dream.enabled):
        previous: dict[tuple[str, str], MemoryDocument] = {}
        groups, history, active, core, catalog = _load_inputs(
            cfg, report, include_backfill=include_backfill, previous=previous, now=now, harvest_preview=harvest_preview)
        known = {project: [_candidate(doc) for doc in active.get(project, {}).values()
                           if doc.bucket != 'episodic' or not is_wechat_context(doc)]
                 for project in groups.keys() | history.keys()}
        limit = cfg.dream.max_tokens_per_run
        reasons: dict[str, str] = {}
        windows, counts = _retry_state(cfg, dry_run, reasons) if groups or history else ([], {})
        if selected is not None:
            matches = {}
            for project, rows in groups.items():
                for doc, digest in rows:
                    if digest in selected and doc.rel_path.startswith('inbox/pending/'):
                        matches.setdefault(digest, (project, (doc, digest)))
            if not matches:
                return
            report['retry_candidates'] = len(matches)
            batches = (_make_batch(project, (fragment,), known[project], core, catalog=catalog, limit=limit)
                       for project, fragment in matches.values())
        else:
            after = _last_served_project(cfg) if groups and not dry_run else None
            if not report['retry_held']:
                _remove_holds(groups, counts, reasons, report)
            _remove_holds(history, counts, reasons, report)
            report['retry_candidates'] = sum(
                bool(_retry_limit(fragment, windows, counts)) for rows in groups.values() for fragment in rows
            )
            batches = chain(_prepare_batches(groups, known, limit, core, after=after, windows=windows,
                                             counts=counts, catalog=catalog),
                            _prepare_history_batches(history, known, limit, core, max_days=backfill_days,
                                                     counts=counts, catalog=catalog))
        if dry_run:
            report["preview"] = [_preview_batch(batch, limit) for batch in batches]
        elif groups or history:
            _extract(cfg, llm_client if llm_client is not None else DeepSeekClient(cfg),
                     report, now, batches, active, known, dirty_before, expected_blobs, core, backfill_created, previous)
            if report["status"] == "failed":
                return
    if selected is not None:
        return
    try:
        protected = {} if dry_run else _protected_worktree(cfg, dirty_before, expected_blobs)
        deferred = backfill_created.union(report["daily"])
        if report["unreadable_pending"] and not dry_run:
            # run_decay 的全仓预同步会重读坏片。沿用原有衰减逻辑，只处理已入索引且路径匹配的原件。
            _mark_partial(report, "有即时原片无法读取，本轮仅同步做梦改动，未入索引的记忆暂缓沉降。")
            with open_db(cfg) as conn, transaction(conn):
                archived = _decay(cfg, now, conn, report["decay_failures"], protected.keys(), expected_blobs, deferred)
        else:
            archived = run_decay(cfg, dry_run=dry_run, now=now, failures=report["decay_failures"],
                                 protected_paths=protected.keys(), expected_blobs=expected_blobs, deferred_paths=deferred)
    except sqlite3.OperationalError:
        if not dry_run:
            raise
        message = "衰减预览无法读取索引，请在空闲时重试。"
        if report["status"] == "dry_run_partial":
            report["error_message"] += message
        else:
            report.update(status="failed", error_message=message)
    else:
        if dry_run:
            report["archived"] = [
                {key: redact_text(value)[0] if isinstance(value, str) else value for key, value in item.items()}
                for item in archived
            ]
            report["decay_failures"] = [
                {key: redact_text(value)[0] for key, value in item.items()} for item in report["decay_failures"]
            ]
        else:
            report["archived"] = archived
            for item in archived:
                report["changed_paths"].extend((item["rel_path"], item["archive_path"]))
        if report["decay_failures"]:
            detail = "详见预览。" if dry_run else "详见晨报。"
            _mark_partial(report, f"{len(report['decay_failures'])} 篇记忆沉降失败或跳过，{detail}")


def run_dream(
    cfg: AppConfig, *, dry_run: bool = False, skip_harvest: bool = False, skip_llm: bool = False,
    llm_client: LLMClient | None = None, harvest_fn: HarvestFn | None = None, now: datetime | None = None,
    include_backfill: bool = True, backfill_days: int | None = None, wait_lock_seconds: float = 0.0,
    retry_held: bool = False, retry_hashes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """指定摘要时仅重试匹配的即时原片，每个摘要至多一批一片；空集合不会放开队列。"""
    selected = None if retry_hashes is None else {digest.strip().lower() for digest in retry_hashes}
    if selected is not None:
        skip_harvest, include_backfill, retry_held = True, False, False
    if wait_lock_seconds < 0:
        raise ValueError("锁等待时间不能为负数。")
    if backfill_days is not None and backfill_days < 0:
        raise ValueError("历史回溯天数不能为负数。")
    if cfg.dream.backfill_days_per_run < 0:
        raise ValueError("配置项 backfill_days_per_run 不能为负数。")
    effective_backfill_days: int | None = (
        backfill_days if backfill_days is not None else cfg.dream.backfill_days_per_run
    )
    effective_include_backfill = include_backfill
    current = _local_time(now)
    report: dict[str, Any] = {
        "run_id": uuid4().hex, "started_at": now_iso(), "status": "dry_run" if dry_run else "running",
        "harvested_count": 0, "tokens_used": 0, "discarded_count": 0, "inbox_consumed": 0,
        "created": [], "daily": [], "updated": [], "superseded": [], "proposals": [], "processed": [], "archived": [],
        "preview": [], "index": None, "git_commit_sha": None, "report_path": None, "error_message": None,
        "issues": [], "decay_failures": [], "changed_paths": [], "failed_batches": [], "backfill_consumed": 0,
        "unreadable_pending": 0, "retry_candidates": 0, "protected_corrections": 0,
        "retry_held": retry_held, "held_count": 0, "held_fragments": [], "targeted_retry": selected is not None,
        "attempted_batches": 0, "attempted_fragments": 0, "rejected_batches": 0, "rejected_fragments": 0,
        "attempts": [],
        "report_time": current.strftime("%H:%M:%S"),
        "queue_source": "即时队列与历史回溯" if effective_include_backfill else "即时队列",
    }
    expected_blobs: dict[str, bytes | None] = {}
    lock = DreamLock(cfg.memory_repo)
    with ExitStack() as stack:
        try:
            if dry_run:
                if lock.is_locked():
                    raise DreamLockError("已有收割或做梦进程持锁。")
            else:
                deadline = time.monotonic() + wait_lock_seconds
                while True:
                    try:
                        stack.enter_context(lock)
                        break
                    except DreamLockError:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise
                        time.sleep(min(0.5, remaining))
        except DreamLockError:
            report.update(status="locked", error_message="已有收割或做梦进程持锁。")
            return report

        if not dry_run:
            try:
                _record_run(cfg, report)
            except Exception:
                report.update(status="failed", error_message="无法初始化做梦审计记录。")
                return report
        git_repo = (cfg.memory_repo / ".git").exists()
        try:
            dirty_before = git_worktree_status(cfg.memory_repo) if git_repo and not dry_run else {}
            _continue_dream(cfg, report, current, dry_run=dry_run, skip_harvest=skip_harvest,
                            skip_llm=skip_llm, llm_client=llm_client, harvest_fn=harvest_fn,
                            dirty_before=dirty_before, expected_blobs=expected_blobs,
                            include_backfill=effective_include_backfill,
                            backfill_days=effective_backfill_days, selected=selected)
        except (DreamOutputError, LLMClientError) as exc:
            # 外部注入的客户端可能携带任意异常文本，审计仅保存安全摘要。
            message = "模型输出未通过校验。" if isinstance(exc, DreamOutputError) else llm_error_summary(exc)
            report.update(status="failed", error_message=message)
        except Exception:
            report.update(status="failed", error_message=" ".join(["读取、提炼或衰减阶段失败。", *report["issues"]]))

        report["inbox_consumed"] = len(report["processed"])
        if dry_run:
            return report
        changes_only = selected is not None or report['unreadable_pending']
        try:
            if changes_only:
                report["index"] = _sync_dream_changes(cfg, expected_blobs)
            else:
                report["index"] = sync_index(cfg, full_verify=True)
        except Exception:
            message = "做梦改动索引同步失败。" if changes_only else "全量索引校验失败。"
            report.update(status="failed", error_message=message)
        if report["status"] == "running":
            report["status"] = "success"

        day = current.date().isoformat()
        try:
            _write_report(cfg, report, day)
        except OSError:
            report.update(status="failed", error_message="晨报无法落盘。")
        if report["status"] in ("success", "partial") and git_repo:
            message = (f"dream({day}): +{len(report['created'])} episodic, ~{len(report['updated'])} proj, "
                       f"-{len(report['archived'])} archived, {len(report['proposals'])} proposals")
            try:
                report["changed_paths"] = sorted(expected_blobs)
                report["git_commit_sha"] = git_commit_paths(
                    cfg.memory_repo, report["changed_paths"], message, expected_blobs=expected_blobs,
                )
            except GitSnapshotConflictError as exc:
                paths = "、".join(redact_text(path)[0] for path in exc.paths)
                _mark_partial(report, f"Git 快照跳过，检测到落盘后的内容冲突：{paths}。")
                _write_report(cfg, report, day)
            except Exception:
                report.update(status="failed", error_message="Git 快照失败，数据仓改动已保留。")
                _write_report(cfg, report, day)
        if selected is None and report["status"] in ("success", "partial") and cfg.publish.enabled:
            try:
                from personal_memory.storage.publish import publish_memory_snapshot

                report["published"] = publish_memory_snapshot(cfg)
            except Exception:
                report["published"] = {"status": "error", "errors": ["规则快照同步失败，数据仓已保留。"]}
        report.pop("_report_prefix", None)
        if selected is None and report["status"] in ("success", "partial"):
            sync_embeddings_best_effort(cfg)
        _record_run(cfg, report, finished_at=now_iso())
        return report
