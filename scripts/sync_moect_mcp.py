"""通过 Moect 本地 Stdio MCP 增量同步白名单微信会话。"""

from __future__ import annotations

import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True

import argparse
import asyncio
import json
import logging
import os
import stat
from collections.abc import AsyncIterator, Iterator
from contextlib import ExitStack, contextmanager, redirect_stderr, suppress
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from io import StringIO
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

from personal_memory.config import AppConfig, load_config, validate_wechat_config
from personal_memory.entity_meta import safe_label
from personal_memory.harvest.base import run_harvest
from personal_memory.harvest.wechat import WeChatSource
from personal_memory.harvest.wechat_sync_status import read_wechat_sync_health
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file
from personal_memory.storage.repo import _archive_bucket, iter_markdown_stats


PAGE_SIZE = 50


class SyncError(RuntimeError):
    """可安全输出的固定错误提示。"""


def _names(values: list[str]) -> set[str]:
    return {value.strip().casefold() for value in values if value.strip()}


def _time(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(UTC)


def _check_path(path: Path, *, directory: bool, missing_ok: bool = False) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        if missing_ok:
            return False
        raise SyncError("微信导出目录不存在。") from None
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if (not expected(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or (not directory and info.st_nlink != 1)):
        raise SyncError("导出路径类型无效或包含链接。")
    return True


def _sync_dir(export_dir: Path | None) -> Path:
    if export_dir is None:
        raise SyncError("请配置微信导出目录。")
    root = Path(os.path.abspath(export_dir))
    for path in (*reversed(root.parents), root):
        _check_path(path, directory=True)
    folder = root / "moect-mcp-sync"
    _check_path(folder, directory=True, missing_ok=True)
    return folder


@contextmanager
def _sync_lock(folder: Path) -> Iterator[None]:
    """防止任务和手动启动同时修改同一导出目录。"""
    folder.mkdir(exist_ok=True)
    _check_path(folder, directory=True)
    path = folder / ".sync.lock"
    _check_path(path, directory=False, missing_ok=True)
    with path.open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SyncError("无法取得微信同步锁。") from None
        # 进程退出或文件关闭时由操作系统释放锁。
        yield


def _read_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not _check_path(path, directory=False, missing_ok=True):
        return default
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SyncError("微信同步文件格式无效。")
    return data


def _write_json(path: Path, data: dict[str, Any]) -> None:
    _check_path(path, directory=False, missing_ok=True)
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, separators=(",", ":")))


class AuthRequired(SyncError):
    """仅由明确的授权错误触发，空列表不表示未授权。"""


def _requires_auth(error: object) -> bool:
    text = str(error).casefold()
    return any(marker in text for marker in (
        "未授权", "需要授权", "请先授权", "授权已过期", "授权失效", "auth_required", "unauthorized",
        "not authorized", "authorization required", "authentication required", "permission denied",
    ))


async def _call(session: ClientSession, tool: str, health: dict[str, Any], **arguments: Any) -> dict[str, Any]:
    result = await session.call_tool(tool, arguments=arguments)
    data = result.structured_content
    if result.is_error:
        if _requires_auth(data) or any(_requires_auth(item.text) for item in result.content
                                       if isinstance(item, types.TextContent)):
            raise AuthRequired("请在 Moect 中确认 MCP 授权。")
        raise SyncError("Moect MCP 工具调用失败。")
    if data is None:
        for item in result.content:
            if isinstance(item, types.TextContent):
                data = json.loads(item.text)
                break
    if not isinstance(data, dict):
        raise SyncError("Moect MCP 响应格式无效。")
    if data.get("authorized") is False or any(_requires_auth(data.get(k)) for k in ("error", "code", "status")):
        raise AuthRequired("请在 Moect 中确认 MCP 授权。")
    snapshot = data.get("snapshot_refreshed_at") or data.get("source_snapshot_refreshed_at")
    if snapshot:
        try:
            health["source_snapshot_refreshed_at"] = _time(snapshot).isoformat()
        except (TypeError, ValueError, OverflowError, OSError):
            pass  # 非法的可选时间不能阻断已授权的同步。
    return data


async def _conversations(
    session: ClientSession, whitelist: set[str], health: dict[str, Any],
) -> AsyncIterator[dict[str, Any]]:
    offset = 0
    seen = set()
    while True:
        page = await _call(session, "list_conversations", health, query="", offset=offset, limit=PAGE_SIZE)
        for chat in page["conversations"]:
            session_id = chat["session_id"]
            if session_id and session_id not in seen and _names([session_id, chat["name"]]) & whitelist:
                seen.add(session_id)
                yield chat
        next_offset = page["next_offset"]
        if next_offset is None:
            return
        if type(next_offset) is not int or next_offset <= offset:
            raise SyncError("Moect MCP 会话分页游标无效。")
        offset = next_offset


async def _messages(
    session: ClientSession, session_id: str, start: datetime, existing_ids: set[str], self_names: set[str],
    health: dict[str, Any],
) -> tuple[list[dict[str, Any]], datetime | None]:
    arguments = dict(session_id=session_id, start=start.isoformat(), limit=PAGE_SIZE)
    seen_cursors = set()
    latest_seen = None
    new = []
    while True:
        page = await _call(session, "read_messages", health, **arguments)
        if page["session_id"] != session_id:
            raise SyncError("Moect MCP 返回了其他会话的消息。")
        for row in page["messages"]:
            timestamp = _time(row["time"])
            latest_seen = max(latest_seen, timestamp) if latest_seen else timestamp
            message_id = row["message_id"]
            if row["kind"] != "text" or timestamp < start or message_id in existing_ids:
                continue
            if not isinstance(message_id, str) or not message_id:
                raise SyncError("Moect MCP 消息标识无效。")
            existing_ids.add(message_id)
            new.append(dict(
                msg_id=message_id, is_sender=row["sender"].strip().casefold() in self_names,
                sender=row["sender"], type=1, type_name="文本", content=row["text"], datetime=row["time"],
            ))
        cursor = page["next_cursor"]
        if cursor is None:
            new.sort(key=lambda row: _time(row["datetime"]))
            return new, latest_seen
        if not isinstance(cursor, str) or not cursor or cursor in seen_cursors:
            raise SyncError("Moect MCP 消息分页游标无效。")
        seen_cursors.add(cursor)
        arguments["cursor"] = cursor


async def _pull(
    executable: Path, folder: Path, args: argparse.Namespace, cfg: AppConfig, whitelist: set[str],
    state: dict[str, Any], summary: dict[str, Any], health: dict[str, Any],
) -> None:
    source_latest = None
    state_path = folder / ".sync_state.json"
    since = _time(args.since) if args.since else datetime.now(UTC) - timedelta(days=1)
    self_names = _names(cfg.harvest.wechat.self_names)
    sessions = state["sessions"]
    changed = False
    server = StdioServerParameters(command=str(executable), cwd=executable.parent)
    with open(os.devnull, "w", encoding="utf-8") as errlog:
        async with stdio_client(server, errlog=errlog) as (read, write):
            async with ClientSession(read, write, read_timeout_seconds=60) as session:
                await session.initialize()
                health["last_connected_at"] = datetime.now(UTC).isoformat()
                async for chat in _conversations(session, whitelist, health):
                    summary["scanned"] += 1
                    session_id = chat["session_id"]
                    previous = sessions.get(session_id)
                    # 游标只前进。即使会话列表时间没变，也要查同秒迟到的消息。
                    watermark = _time(previous["last_synced_at"]) if previous else since
                    initial = previous.get("initial_since") if previous else since.isoformat()
                    start = watermark - timedelta(seconds=5) if previous else since
                    if initial:
                        start = max(start, _time(initial))
                    synced_ids = set(previous["last_message_ids"]) if previous else set()
                    new, seen = await _messages(session, session_id, start, synced_ids, self_names, health)
                    latest = max(watermark, seen) if seen else watermark
                    listed = _time(chat["last_message_at"]) if chat.get("last_message_at") else None
                    source_latest = max((t for t in (source_latest, listed, seen) if t), default=None)
                    checkpoint_changed = not previous or latest > watermark or bool(new)
                    if new:
                        digest = sha256(session_id.encode("utf-8")).hexdigest()
                        path = folder / f"session-{digest}.json"
                        export = _read_json(path, {"messages": []})
                        if "chat_info" in export and export["chat_info"]["talker_id"] != session_id:
                            raise SyncError("导出文件的会话标识不匹配。")
                        # 中断后导出文件可能领先游标，计数和落盘都按快照里的 ID 去重。
                        saved_ids = {row["msg_id"] for row in export["messages"]}
                        new = [row for row in new if row["msg_id"] not in saved_ids]
                        if new and not args.dry_run:
                            if not state["harvest_pending"]:
                                state["harvest_pending"] = True
                                _write_json(state_path, state)
                            _write_json(path, dict(
                                chat_info=dict(talker_id=session_id, nick_name=chat["name"], type=chat["category"]),
                                messages=export["messages"] + new,
                            ))
                            health["last_new_message_at"] = datetime.now(UTC).isoformat()
                        summary["updated"] += int(bool(new))
                        summary["new_messages"] += len(new)
                    if not args.dry_run and checkpoint_changed:
                        sessions[session_id] = dict(last_synced_at=latest.isoformat(), initial_since=initial,
                                                    last_message_ids=sorted(synced_ids))
                        changed = True
    if changed:
        _write_json(state_path, state)
    if summary["scanned"]:
        stamp = source_latest.isoformat() if source_latest else ""
        if (not summary["new_messages"] and stamp == health["source_latest_message_at"]
                and health["status"] in ("ok", "no_new")):
            health["consecutive_unchanged_scans"] += 1
        else:
            health["consecutive_unchanged_scans"] = 0
        health["source_latest_message_at"] = stamp


def _known_projects(repo: Path, targets: set[str]) -> set[str]:
    root = repo.resolve()
    known = set()
    # Markdown 解析器会在 YAML 损坏时输出相对路径，同步预检只允许固定诊断。
    with redirect_stderr(StringIO()):
        for bucket in ("projects", "archive"):
            for path, _ in iter_markdown_stats(root / bucket, reject_links=True):
                doc, _ = parse_markdown_file(path, path.relative_to(root).as_posix(), bucket)
                if (doc.project in targets and "project" not in doc._invalid_entity_fields
                        and safe_label(doc.project, kind="project")
                        and (bucket == "projects" or _archive_bucket(doc) == "projects")):
                    known.add(doc.project)
                    if known == targets:
                        return known
    return known


def _preflight(cfg: AppConfig, args: argparse.Namespace) -> Path:
    wechat = cfg.harvest.wechat
    issues = validate_wechat_config(wechat)
    if not issues and wechat.contact_projects:
        targets = {project.strip() for project in wechat.contact_projects.values()}
        issues = validate_wechat_config(wechat, known_projects=_known_projects(cfg.memory_repo, targets))
    errors = [f"{issue['code']} {issue['message']}" for issue in issues if issue["severity"] == "error"]
    if errors:
        raise SyncError("微信白名单配置校验失败。" + " ".join(dict.fromkeys(errors)))
    if not args.moect_mcp:
        raise SyncError("请提供 --moect-mcp 或设置 MOECT_MCP_EXE。")
    executable = Path(args.moect_mcp).expanduser().absolute()
    if not executable.is_file():
        raise SyncError("找不到 Moect MCP 可执行文件。")
    if args.since:
        try:
            _time(args.since)
        except (ValueError, OverflowError, OSError):
            raise SyncError("--since 必须为有效的 ISO 时间。") from None
    return executable


def _start_health(cfg: AppConfig) -> dict[str, Any]:
    health = read_wechat_sync_health(cfg, include_launcher=False)
    del health["state"], health["hint"]
    health.update(last_attempt_at=datetime.now(UTC).isoformat(), source_snapshot_refreshed_at="", last_error_code="")
    return health


def _sync(args: argparse.Namespace, summary: dict[str, Any]) -> None:
    cfg = load_config(args.config, args.repo)
    wechat = cfg.harvest.wechat
    whitelist = _names(wechat.work_contacts) | _names(wechat.personal_contacts)
    if not wechat.enabled or not whitelist:
        summary["status"] = "skipped"
        return
    folder = _sync_dir(wechat.export_dir)
    state_path = folder / ".sync_state.json"
    with ExitStack() as stack:
        try:
            # 首次预检通过后才能建立锁和同步状态，预检失败只记录体检结果。
            executable = None if folder.exists() else _preflight(cfg, args)
            if not args.dry_run:
                stack.enter_context(_sync_lock(folder))
        except Exception:
            if not args.dry_run:
                # 无法安全写入时仍保留原始预检或取锁错误。
                with suppress(OSError, SyncError):
                    health_path = _sync_dir(wechat.export_dir) / ".sync_health.json"
                    health = _start_health(cfg)
                    health.update(status="config_error", last_error_code="config_error", consecutive_unchanged_scans=0)
                    _write_json(health_path, health)
            raise
        health = _start_health(cfg)
        status = "config_error"
        state = None
        try:
            executable = executable or _preflight(cfg, args)
            loaded = _read_json(state_path, {"sessions": {}, "harvest_pending": False})
            if not isinstance(loaded.get("sessions"), dict) or type(loaded.get("harvest_pending")) is not bool:
                raise SyncError("微信同步状态格式无效。")
            state = loaded
            status = "connect_error"
            try:
                asyncio.run(_pull(executable, folder, args, cfg, whitelist, state, summary, health))
            except* AuthRequired:
                # Stdio 客户端可能将工具错误封装在任务组中。
                status = "auth_required"
                raise SyncError("请在 Moect 中确认 MCP 授权。") from None
            status = "ok" if summary["new_messages"] else "no_new"
            if not summary["scanned"]:
                status = "no_whitelist_match"
            if state["harvest_pending"] and not (args.dry_run or args.no_harvest):
                health["last_error_code"] = "harvest_failed"
                report = run_harvest(cfg, sources=[WeChatSource()], backfill_days=14)
                summary["harvested"] = report.get("written", 0)
                if report["status"] != "success" or report.get("errors"):
                    raise SyncError("微信收割未完成，待下次重试。")
                _write_json(state_path, dict(state, harvest_pending=False))
                state["harvest_pending"] = False
                health.update(last_harvest_at=datetime.now(UTC).isoformat(), last_error_code="")
        finally:
            if not args.dry_run:
                if status not in ("ok", "no_new"):
                    health.update(last_error_code=status, consecutive_unchanged_scans=0)
                if state is not None:
                    health["pending_harvest"] = state["harvest_pending"]
                _write_json(folder / ".sync_health.json", dict(health, status=status))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moect-mcp", default=os.environ.get("MOECT_MCP_EXE"), help="Moect MCP 可执行文件路径")
    parser.add_argument("--config", help="个人记忆配置文件路径")
    parser.add_argument("--repo", help="记忆数据仓路径")
    parser.add_argument("--since", help="首次增量起点，默认最近一天。使用 ISO 时间")
    parser.add_argument("--dry-run", action="store_true", help="仅查看新增数量")
    parser.add_argument("--no-harvest", action="store_true", help="仅同步到导出目录")
    parser.add_argument("--json", action="store_true", help="输出 JSON 摘要")
    args = parser.parse_args(argv)
    summary = dict(status="dry_run" if args.dry_run else "success", scanned=0, updated=0, new_messages=0, harvested=0)
    previous_log_level = logging.root.manager.disable
    try:
        # SDK 的诊断日志可能包含无效响应的原文，命令行仅输出固定提示和计数。
        logging.disable(logging.CRITICAL)
        _sync(args, summary)
    except SyncError as exc:
        summary.update(status="error", error=str(exc))
    except KeyboardInterrupt:
        summary.update(status="error", error="微信同步已中断。")
    except Exception:
        summary.update(status="error", error="微信同步失败，请检查配置、Moect MCP 和本地文件。")
    finally:
        logging.disable(previous_log_level)
    if args.json:
        print(json.dumps(summary, separators=(",", ":")))
    else:
        status = {"success": "完成", "skipped": "跳过", "dry_run": "预演", "error": "失败"}[summary["status"]]
        print(f"微信同步{status}，扫描白名单会话 {summary['scanned']} 个，更新 {summary['updated']} 个，"
              f"新增消息 {summary['new_messages']} 条，入箱 {summary['harvested']} 条。{summary.get('error', '')}")
    return int(summary["status"] == "error")


if __name__ == "__main__":
    raise SystemExit(main())
