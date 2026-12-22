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
from contextlib import contextmanager, nullcontext, redirect_stderr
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


async def _call(session: ClientSession, tool: str, **arguments: Any) -> dict[str, Any]:
    result = await session.call_tool(tool, arguments=arguments)
    if result.is_error:
        raise SyncError("Moect MCP 工具调用失败。")
    data = result.structured_content
    if data is None:
        for item in result.content:
            if isinstance(item, types.TextContent):
                data = json.loads(item.text)
                break
    if not isinstance(data, dict):
        raise SyncError("Moect MCP 响应格式无效。")
    return data


async def _conversations(session: ClientSession, whitelist: set[str]) -> AsyncIterator[dict[str, Any]]:
    offset = 0
    seen = set()
    while True:
        page = await _call(session, "list_conversations", query="", offset=offset, limit=PAGE_SIZE)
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
) -> tuple[list[dict[str, Any]], datetime]:
    arguments = dict(session_id=session_id, start=start.isoformat(), limit=PAGE_SIZE)
    seen_cursors = set()
    latest_seen = start
    new = []
    while True:
        page = await _call(session, "read_messages", **arguments)
        if page["session_id"] != session_id:
            raise SyncError("Moect MCP 返回了其他会话的消息。")
        for row in page["messages"]:
            timestamp = _time(row["time"])
            latest_seen = max(latest_seen, timestamp)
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
    state: dict[str, Any], summary: dict[str, Any],
) -> None:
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
                async for chat in _conversations(session, whitelist):
                    summary["scanned"] += 1
                    session_id = chat["session_id"]
                    previous = sessions.get(session_id)
                    start = _time(previous["last_synced_at"]) if previous else since
                    if previous and _time(chat["last_message_at"]) <= start:
                        continue
                    synced_ids = set(previous["last_message_ids"]) if previous else set()
                    new, latest = await _messages(session, session_id, start, synced_ids, self_names)
                    if new:
                        summary["updated"] += 1
                        summary["new_messages"] += len(new)
                        if not args.dry_run:
                            digest = sha256(session_id.encode("utf-8")).hexdigest()
                            path = folder / f"session-{digest}.json"
                            export = _read_json(path, {"messages": []})
                            if "chat_info" in export and export["chat_info"]["talker_id"] != session_id:
                                raise SyncError("导出文件的会话标识不匹配。")
                            # 先记待收割，再写导出。中断后按快照里的消息 ID 去重并补收割。
                            if not args.no_harvest and not state["harvest_pending"]:
                                state["harvest_pending"] = True
                                _write_json(state_path, state)
                            saved_ids = {row["msg_id"] for row in export["messages"]}
                            _write_json(path, dict(
                                chat_info=dict(talker_id=session_id, nick_name=chat["name"], type=chat["category"]),
                                messages=export["messages"] + [row for row in new if row["msg_id"] not in saved_ids],
                            ))
                    if not args.dry_run and (not previous or latest > start or new):
                        sessions[session_id] = dict(last_synced_at=latest.isoformat(), last_message_ids=sorted(synced_ids))
                        changed = True
    if changed:
        _write_json(state_path, state)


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


def _sync(args: argparse.Namespace, summary: dict[str, Any]) -> None:
    cfg = load_config(args.config, args.repo)
    wechat = cfg.harvest.wechat
    issues = validate_wechat_config(wechat)
    if not issues and wechat.contact_projects:
        targets = {project.strip() for project in wechat.contact_projects.values()}
        issues = validate_wechat_config(wechat, known_projects=_known_projects(cfg.memory_repo, targets))
    errors = [f"{issue['code']} {issue['message']}" for issue in issues if issue["severity"] == "error"]
    if errors:
        raise SyncError("微信白名单配置校验失败。" + " ".join(dict.fromkeys(errors)))
    whitelist = _names(wechat.work_contacts) | _names(wechat.personal_contacts)
    if not wechat.enabled or not whitelist:
        summary["status"] = "skipped"
        return
    folder = _sync_dir(wechat.export_dir)
    executable = Path(args.moect_mcp).expanduser().absolute()
    if not executable.is_file():
        raise SyncError("找不到 Moect MCP 可执行文件。")
    state_path = folder / ".sync_state.json"
    with nullcontext() if args.dry_run else _sync_lock(folder):
        state = _read_json(state_path, {"sessions": {}, "harvest_pending": False})
        if not isinstance(state["sessions"], dict) or type(state["harvest_pending"]) is not bool:
            raise SyncError("微信同步状态格式无效。")
        asyncio.run(_pull(executable, folder, args, cfg, whitelist, state, summary))
        if state["harvest_pending"] and not (args.dry_run or args.no_harvest):
            report = run_harvest(cfg, sources=[WeChatSource()], backfill_days=14)
            summary["harvested"] = report.get("written", 0)
            if report["status"] != "success" or report.get("errors"):
                raise SyncError("微信收割未完成，待下次重试。")
            state["harvest_pending"] = False
            _write_json(state_path, state)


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
        if not args.moect_mcp:
            raise SyncError("请提供 --moect-mcp 或设置 MOECT_MCP_EXE。")
        if args.since:
            try:
                _time(args.since)
            except (ValueError, OverflowError, OSError):
                raise SyncError("--since 必须为有效的 ISO 时间。") from None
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
