"""夜间做梦的四阶段编排、晨报和审计记录。"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from bisect import bisect_right
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Mapping
from itertools import chain
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

from personal_memory.config import AppConfig
from personal_memory.dream.decay import _available_path, _local_time, _repo_path, run_decay
from personal_memory.dream.llm_client import (
    DeepSeekClient, LLMClient, LLMClientError, TokenBudgetExceeded, estimate_prompt_tokens, llm_error_summary,
)
from personal_memory.dream.lock import DreamLock, DreamLockError
from personal_memory.dream.prompts import (
    SYSTEM_PROMPT, DreamOutputError, DreamSchemaError, _fragment_time, _occurrence_time,
    build_user_prompt, parse_dream_output,
)
from personal_memory.harvest.base import is_opaque_claude_project
from personal_memory.harvest.redactor import redact_text
from personal_memory.index import open_db, sync_index, transaction
from personal_memory.index.embeddings import sync_embeddings_best_effort
from personal_memory.models import CHINA_TZ, MemoryDocument, now_iso
from personal_memory.storage.git_ops import GitSnapshotConflictError, git_commit_paths, git_worktree_status
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file, serialize_document, sha256_text
from personal_memory.storage.repo import (
    append_core_proposal_with_bytes,
    iter_indexable_files,
    project_note_rel_path,
    upsert_daily_digest_with_bytes,
    upsert_project_note_with_bytes,
    write_episodic_note_with_bytes,
)

__all__ = ["run_dream"]

HarvestFn = Callable[..., Mapping[str, Any]]
_Fragment = tuple[MemoryDocument, str]
_Groups = dict[str, list[_Fragment]]
_MIN_COMPLETION_TOKENS = 128
_MAX_BATCH_TOKENS = 120_000
_MAX_BATCH_FRAGMENTS = 16
_UNSCOPED_MAX_BATCH_TOKENS = 60_000
_UNSCOPED_MAX_BATCH_FRAGMENTS = 6


def _batch_token_limit(project: str, remaining: int) -> int:
    return min(remaining, _MAX_BATCH_TOKENS if project else _UNSCOPED_MAX_BATCH_TOKENS)


class _DirtyDreamPath(RuntimeError):
    """做梦输出将覆盖未提交的已有改动。"""


@dataclass(frozen=True, slots=True)
class _Batch:
    """同一项目内可独立落盘的源碎片和模型输入。"""

    project: str
    fragments: tuple[_Fragment, ...]
    prompt: str
    input_tokens: int
    backfill: bool


def _is_backfill(doc: MemoryDocument) -> bool:
    return doc.rel_path.startswith("inbox/backfill/") or doc.extra_meta.get("kind") == "backfill_chunk"


def _load_inputs(
    cfg: AppConfig, *, include_backfill: bool,
) -> tuple[_Groups, _Groups, dict[str, dict[str, MemoryDocument]], dict[str, str]]:
    """读取即时与历史队列，并单独收集不允许替代的已确认核心正文。"""
    groups: _Groups = defaultdict(list)
    history: _Groups = defaultdict(list)
    active: dict[str, dict[str, MemoryDocument]] = defaultdict(dict)
    confirmed_core: dict[str, str] = {}
    project_cards: set[str] = set()
    inbox: list[tuple[MemoryDocument, str]] = []
    workspace_name = cfg.workspace_root.name.casefold()
    repo = cfg.memory_repo.resolve()
    historical_files = (
        (path, path.relative_to(repo).as_posix(), "inbox")
        for path in sorted(_repo_path(repo, "inbox/backfill").glob("*.md"))
        if path.is_file() and not path.name.startswith(".")
    ) if include_backfill else ()
    for path, rel_path, bucket in chain(iter_indexable_files(repo), historical_files):
        if bucket == "archive" or path.is_symlink() or rel_path.split("/", 1)[0] != bucket:
            continue
        if bucket == "core" and path.parent != repo / "core":
            continue
        try:
            doc, digest = parse_markdown_file(path, rel_path, bucket)
        except FileNotFoundError:
            continue
        if doc.extra_meta.get("frontmatter_error"):
            continue
        if bucket == "projects" and doc.project:
            project_cards.add(doc.project)
        if doc.status != "active":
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
    return groups, history, active, confirmed_core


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


def _apply_batch(
    cfg: AppConfig,
    project: str,
    fragments: tuple[_Fragment, ...],
    active: dict[str, MemoryDocument],
    response: dict[str, Any],
    now: datetime,
    dirty_before: dict[str, str],
    expected_blobs: dict[str, bytes | None],
    related_whitelist: set[str],
) -> dict[str, list[str]]:
    """完成整批写入后冻结快照版本，普通写入异常时恢复已改文件。"""
    repo = cfg.memory_repo.resolve()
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
    # 模型输出未绑定单条证据，不能用同批无关的新片段为旧结论刷新日期。
    historical_at = first_event.isoformat() if backfill and first_event is not None else None
    with ExitStack() as undo:
        with open_db(cfg) as conn, transaction(conn):
            for note, digest in fragments:
                state = dirty_before.get(note.rel_path)
                queued = backfill or note.extra_meta.get("kind") in ("explicit_note", "harvest_chunk")
                if state and not (state == "??" and queued):
                    raise _DirtyDreamPath
                path = _repo_path(repo, note.rel_path)
                source = path.read_bytes()
                if sha256_text(source.decode("utf-8-sig")) != digest:
                    raise OSError("待消化碎片已变更。")
                source_blobs[note.rel_path] = source

            if summary := response["daily_summary"]:
                day = (first_event or now).date().isoformat()
                rel = f"daily/{day}.md"
                if rel in dirty_before:
                    raise _DirtyDreamPath
                path = _repo_path(repo, rel)
                before = _snapshot(path)
                if rel in expected_blobs and expected_blobs[rel] != before:
                    raise _DirtyDreamPath
                _, _, written = upsert_daily_digest_with_bytes(repo, day, project, summary)
                blobs[rel] = written
                undo.callback(_restore_owned, path, before, blobs, rel)
                daily.append(rel)

            for item in response["project_updates"]:
                target_project = project or item["project"]
                rel = project_note_rel_path(repo, target_project)
                if rel in dirty_before:
                    raise _DirtyDreamPath
                path = _repo_path(repo, rel)
                before = _snapshot(path)
                if before != blobs.get(rel, expected_blobs.get(rel, before)):
                    raise _DirtyDreamPath
                if before is not None:
                    previous, _ = parse_markdown_file(path, rel, "projects")
                    if previous.extra_meta.get("frontmatter_error"):
                        raise OSError("现有项目背景卡的元数据需要先修复。")
                note, _, written = upsert_project_note_with_bytes(
                    repo, target_project, item["title"], item["content"], salience=item["salience"],
                    tags=item["tags"], source_agent="dream", timestamp=timestamp, historical_at=historical_at,
                )
                if note.rel_path not in blobs:
                    undo.callback(_restore_owned, path, before, blobs, note.rel_path)
                blobs[note.rel_path] = written
                updated.append(note.rel_path)
                updated_ids.add(note.id)

            _repo_path(repo, "episodic")
            related_candidates = {ref for item in response["episodic_items"] for ref in item.get("related_ids", [])}
            valid_related = set()
            for ref in related_candidates & related_whitelist & active.keys():
                old = active[ref]
                try:
                    current, _ = parse_markdown_file(_repo_path(repo, old.rel_path), old.rel_path, old.bucket)
                except FileNotFoundError:
                    continue
                if current.id == ref and not current.extra_meta.get("frontmatter_error"):
                    valid_related.add(ref)
            replaced_ids: dict[str, None] = {}
            for item in response["episodic_items"]:
                target_project = project or item["project"]
                ids = []
                for doc_id in item["supersedes_ids"]:
                    # 按仓库中的同项目活跃条目校验，提示词中的候选列表可能已裁剪。
                    if target_project != project or doc_id not in active or doc_id in updated_ids:
                        continue
                    if backfill and first_event is not None:
                        # 未知是哪一片支持替代时，不能用同批的较新片段替较老证据背书。
                        previous = active[doc_id]
                        current, _ = parse_markdown_file(_repo_path(repo, previous.rel_path), previous.rel_path, previous.bucket)
                        previous_time = _occurrence_time(current.updated_at) or _occurrence_time(current.created_at)
                        if previous_time is None or previous_time >= first_event:
                            continue
                    ids.append(doc_id)
                note, path, written = write_episodic_note_with_bytes(
                    repo, item["title"], item["content"], project=target_project, source_agent="dream",
                    salience=item["salience"], tags=item["tags"], supersedes=ids,
                    timestamp=historical_at or timestamp, valid_until=item["valid_until"],
                    related_ids=[ref for ref in item.get("related_ids", []) if ref in valid_related],
                    extra_meta={"source_kind": "backfill", "event_time": historical_at} if backfill else None,
                )
                undo.callback(_restore_owned, path, None, blobs, note.rel_path)
                blobs[note.rel_path] = written
                created.append(note.rel_path)
                replaced_ids.update(dict.fromkeys(ids))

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

            for doc_id in replaced_ids:
                old = active[doc_id]
                if old.rel_path in dirty_before:
                    raise _DirtyDreamPath
                path = _repo_path(repo, old.rel_path)
                before = _snapshot(path)
                if before is None:
                    continue
                doc, _ = parse_markdown_file(path, old.rel_path, old.bucket)
                if doc.id != doc_id or doc.project != project or doc.status != "active" or doc.extra_meta.get("frontmatter_error"):
                    continue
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
            "proposals": proposals, "processed": consumed, "changed_paths": list(blobs)}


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
        f"- 待审提案数：{len(report['proposals'])}", "- [待审提案目录](../proposals/)",
    ]
    if report["error_message"]:
        lines.append(f"- 进度说明：{report['error_message']}")
    categories = {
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
        doc = MemoryDocument(
            id=f"preview-harvest-{index}", rel_path="", bucket="inbox", body=body,
            title=title if isinstance(title, str) else "会话收割片段",
            project=project if isinstance(project, str) else "",
        )
        doc.extra_meta = {key: item[key] for key in ("event_time", "kind") if key in item}
        destination = history if _is_backfill(doc) else groups
        if destination is not None:
            destination.setdefault(doc.project, []).append((doc, ""))


def _make_batch(
    project: str, fragments: tuple[_Fragment, ...], known: list[dict[str, str]], core: Mapping[str, str],
) -> _Batch:
    prompt = build_user_prompt(project, [doc for doc, _ in fragments], known, confirmed_core=core)
    return _Batch(project, fragments, prompt, estimate_prompt_tokens(SYSTEM_PROMPT, prompt), _is_backfill(fragments[0][0]))


def _project_batches(
    project: str, fragments: list[_Fragment], known: list[dict[str, str]], limit: int, core: Mapping[str, str],
) -> Iterator[_Batch]:
    """即时队列按发生日聚合，历史队列按发生时间顺序合批。"""
    limit = _batch_token_limit(project, limit)
    max_fragments = _MAX_BATCH_FRAGMENTS if project else _UNSCOPED_MAX_BATCH_FRAGMENTS
    current = None
    current_day = None
    earliest = datetime.min.replace(tzinfo=CHINA_TZ)
    for fragment in sorted(fragments, key=lambda item: _fragment_time(item[0]) or earliest):
        occurred = _fragment_time(fragment[0])
        day = occurred.date() if occurred is not None and not _is_backfill(fragment[0]) else None
        if current and (day != current_day or len(current.fragments) >= max_fragments):
            yield current
            current = None
        current_day = day
        candidate = _make_batch(project, (*current.fragments, fragment) if current else (fragment,), known, core)
        if current and candidate.input_tokens + _MIN_COMPLETION_TOKENS > limit:
            yield current
            candidate = _make_batch(project, (fragment,), known, core)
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
    *, max_days: int | None = None,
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
            yield from _project_batches(project, day_groups[project], known.get(project, []), limit, core)


def _prepare_batches(
    groups: _Groups, known: dict[str, list[dict[str, str]]], limit: int, core: Mapping[str, str],
    *, after: str | None = None,
) -> Iterator[_Batch]:
    """从上轮最后获服务的项目之后开始，再于本轮项目间轮转。"""
    order = sorted(groups)
    start = bisect_right(order, after) if after is not None else 0
    projects = deque(_project_batches(project, groups[project], known.get(project, []), limit, core)
                     for project in order[start:] + order[:start])
    while projects:
        project_batches = projects.popleft()
        batch = next(project_batches, None)
        if batch is not None:
            yield batch
            projects.append(project_batches)


def _mark_partial(report: dict[str, Any], message: str) -> None:
    """合并不同类型的受控失败，保留先前的诊断。"""
    report["status"] = "partial"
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
    expected_blobs: dict[str, bytes | None], core: Mapping[str, str], pending_count: int,
    backfill_created: set[str],
) -> None:
    """逐批消化，历史队列不抢占尚未处理完的即时队列。"""
    reset = getattr(client, "reset_budget", None)
    if callable(reset):
        reset()
    start_used = client.tokens_used
    limit = cfg.dream.max_tokens_per_run
    budget_message = "Token 预算不足，无法处理的批次保留在待处理收件箱。"
    last_served = None
    model_failed = False
    try:
        for batch in batches:
            if batch.backfill and len(report["processed"]) < pending_count:
                break
            pending = deque([batch])
            while pending:
                current = pending.popleft()
                remaining = _batch_token_limit(current.project, limit - (client.tokens_used - start_used))
                if current.input_tokens + _MIN_COMPLETION_TOKENS > remaining:
                    if len(current.fragments) == 1:
                        _mark_partial(report, budget_message)
                        continue
                    middle = len(current.fragments) // 2
                    catalog = known.get(current.project, [])
                    pending.extendleft(reversed((
                        _make_batch(current.project, current.fragments[:middle], catalog, core),
                        _make_batch(current.project, current.fragments[middle:], catalog, core),
                    )))
                    continue
                before_request = client.tokens_used
                try:
                    try:
                        raw = client.complete(SYSTEM_PROMPT, current.prompt)
                    except DreamOutputError:
                        raise DreamSchemaError("客户端未返回有效响应。") from None
                    if not current.backfill:
                        last_served = current.project
                    if client.tokens_used - start_used > limit:
                        raise TokenBudgetExceeded("累计 token 用量超出预算。")
                    context = json.loads(current.prompt)
                    # 提示词中的项目名已脱敏，只能用本地原始归属做校验与落盘。
                    response = parse_dream_output(raw, scoped_project=current.project)
                    protected = _protected_worktree(cfg, dirty_before, expected_blobs)
                    changes = _apply_batch(cfg, current.project, current.fragments, active.get(current.project, {}),
                                           response, now, protected, expected_blobs,
                                           {item["id"] for item in context["active_memories"]})
                except TokenBudgetExceeded:
                    _mark_partial(report, budget_message)
                except LLMClientError as exc:
                    model_failed = True
                    _mark_partial(report, f"{llm_error_summary(exc)}未消化的源碎片已保留。")
                    return
                except DreamOutputError as exc:
                    model_failed = True
                    _mark_partial(report, f"模型输出未通过校验，源碎片已保留。{exc}")
                except _DirtyDreamPath:
                    _mark_partial(report, "目标或来源含已有未提交改动，已保留源碎片。")
                else:
                    for field, paths in changes.items():
                        report[field].extend(paths)
                    report["discarded_count"] += response["discarded_count"]
                    if current.backfill:
                        backfill_created.update(changes["created"])
                finally:
                    # 响应丢失但已花掉预算也算一次即时队列的服务机会。
                    if not current.backfill and client.tokens_used > before_request:
                        last_served = current.project
    finally:
        report["tokens_used"] = client.tokens_used - start_used
        if model_failed and not report["processed"]:
            report["status"] = "failed"
        if last_served is not None:
            _save_served_project(cfg, last_served)


def _continue_dream(
    cfg: AppConfig, report: dict[str, Any], now: datetime, *, dry_run: bool,
    skip_harvest: bool, skip_llm: bool, llm_client: LLMClient | None, harvest_fn: HarvestFn | None,
    dirty_before: dict[str, str], expected_blobs: dict[str, bytes | None], include_backfill: bool,
    backfill_days: int | None = None,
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
        groups, history, active, core = _load_inputs(cfg, include_backfill=include_backfill)
        if dry_run:
            _add_preview_chunks(groups, harvest_preview, history if include_backfill else None)
        known = {project: [{"id": doc.id, "title": doc.title, "updated_at": doc.updated_at} for doc in docs.values()]
                 for project, docs in active.items()}
        limit = cfg.dream.max_tokens_per_run
        after = _last_served_project(cfg) if groups and not dry_run else None
        batches = chain(_prepare_batches(groups, known, limit, core, after=after),
                        _prepare_history_batches(history, known, limit, core, max_days=backfill_days))
        if dry_run:
            report["preview"] = [_preview_batch(batch, limit) for batch in batches]
        elif groups or history:
            _extract(cfg, llm_client if llm_client is not None else DeepSeekClient(cfg),
                     report, now, batches, active, known, dirty_before, expected_blobs, core,
                     sum(map(len, groups.values())), backfill_created)
            if report["status"] == "failed":
                return
    try:
        protected = {} if dry_run else _protected_worktree(cfg, dirty_before, expected_blobs)
        archived = run_decay(cfg, dry_run=dry_run, now=now, failures=report["decay_failures"],
                             protected_paths=protected.keys(), expected_blobs=expected_blobs,
                             deferred_paths=backfill_created.union(report["daily"]))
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
        else:
            report["archived"] = archived
            for item in archived:
                report["changed_paths"].extend((item["rel_path"], item["archive_path"]))
            if report["decay_failures"]:
                _mark_partial(report, f"{len(report['decay_failures'])} 篇记忆沉降失败，详见晨报。")


def run_dream(
    cfg: AppConfig, *, dry_run: bool = False, skip_harvest: bool = False, skip_llm: bool = False,
    llm_client: LLMClient | None = None, harvest_fn: HarvestFn | None = None, now: datetime | None = None,
    include_backfill: bool = True, backfill_days: int | None = None, wait_lock_seconds: float = 0.0,
) -> dict[str, Any]:
    """运行四阶段做梦，返回状态、预览或落盘清单及审计指针。"""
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
        "issues": [], "decay_failures": [], "changed_paths": [],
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
                            backfill_days=effective_backfill_days)
        except (DreamOutputError, LLMClientError) as exc:
            # 外部注入的客户端可能携带任意异常文本，审计仅保存安全摘要。
            message = "模型输出未通过校验。" if isinstance(exc, DreamOutputError) else llm_error_summary(exc)
            report.update(status="failed", error_message=message)
        except Exception:
            report.update(status="failed", error_message="读取、提炼或衰减阶段失败。")

        report["inbox_consumed"] = len(report["processed"])
        if dry_run:
            return report
        try:
            report["index"] = sync_index(cfg, full_verify=True)
        except Exception:
            report.update(status="failed", error_message="全量索引校验失败。")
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
        if report["status"] in ("success", "partial") and cfg.publish.enabled:
            try:
                from personal_memory.storage.publish import publish_memory_snapshot

                report["published"] = publish_memory_snapshot(cfg)
            except Exception:
                report["published"] = {"status": "error", "errors": ["规则快照同步失败，数据仓已保留。"]}
        report.pop("_report_prefix", None)
        if report["status"] in ("success", "partial"):
            sync_embeddings_best_effort(cfg)
        _record_run(cfg, report, finished_at=now_iso())
        return report
