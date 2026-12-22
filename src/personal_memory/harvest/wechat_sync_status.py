"""只读评估 Moect 同步状态，仅读取固定字段，不接触会话导出。"""

from __future__ import annotations

import json
import os
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from personal_memory.config import AppConfig


_TIME_FIELDS = (
    "last_attempt_at", "last_connected_at", "source_latest_message_at", "source_snapshot_refreshed_at",
    "last_new_message_at", "last_harvest_at",
)
_FAILURES = {
    "auth_required": ("auth_required", "请在 Moect 中确认 MCP 授权。"),
    "no_whitelist_match": ("no_whitelist_match", "未匹配到白名单会话，请核对名单与授权范围。"),
    "connect_error": ("error", "无法连接 Moect MCP 或读取会话，请检查本地服务。"),
    "config_error": ("error", "微信同步配置或本地文件异常，请检查同步设置。"),
}
_LAUNCH_ERRORS = {
    2: "launcher_invalid_args",
    3: "launcher_missing_files",
    4: "launcher_start_failed",
}
_READ_ERRORS = (OSError, ValueError, TypeError, OverflowError, RecursionError)


def _read_json_record(path: Path) -> dict[str, Any]:
    for parent in reversed(path.parents):
        info = parent.lstat()
        if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 8192
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError
    with path.open("rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            raise ValueError
        data = json.loads(stream.read(8193).decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError
    return data


def _read_record(path: Path) -> dict[str, Any]:
    data = _read_json_record(path)
    if data.get("status") not in ("ok", "no_new", *_FAILURES):
        raise ValueError
    # 重新序列化时间，拒绝把来源文件中的任意文本带进体检或下次同步。
    timestamps = {}
    for key in _TIME_FIELDS:
        value = data.get(key, "")
        timestamps[key] = datetime.fromisoformat(value).astimezone(UTC).isoformat() if value else ""
    pending = data.get("pending_harvest", False)
    count = data.get("consecutive_unchanged_scans", 0)
    if type(pending) is not bool or type(count) is not int or count < 0:
        raise ValueError
    code = data.get("last_error_code", "")
    return dict(timestamps, status=data["status"], pending_harvest=pending, consecutive_unchanged_scans=count,
                last_error_code=code if code in (*_FAILURES, "harvest_failed") else "")


def _read_launcher_failure() -> tuple[datetime, str] | None:
    root = os.environ.get("LOCALAPPDATA")
    if not root or not Path(root).is_absolute():
        return None
    try:
        record = _read_json_record(Path(root) / "PersonalMemory" / "wechat-sync-launch.json")
        code = record.get("exit_code")
        if type(code) is int and code in _LAUNCH_ERRORS:
            # VBS 写本机时间且不附时区，按本机时区解释后和同步记录比较。
            attempt = datetime.fromisoformat(record.get("last_attempt_at", "")).astimezone(UTC)
            return attempt, _LAUNCH_ERRORS[code]
    except _READ_ERRORS:
        pass
    return None


def read_wechat_sync_health(
    cfg: AppConfig, *, stale_hours: float = 24.0, now: datetime | None = None, include_launcher: bool = True,
) -> dict[str, Any]:
    """按同步及启动器记录评估状态。缺少水位时间时保持静默。"""
    wechat = cfg.harvest.wechat
    health = dict.fromkeys(_TIME_FIELDS, "")
    health.update(status="", last_error_code="", pending_harvest=False, consecutive_unchanged_scans=0)
    if not wechat.enabled:
        return dict(health, state="disabled", hint="")
    state, hint = "ok", ""
    try:
        if not wechat.export_dir:
            raise ValueError
        root = Path(os.path.abspath(wechat.export_dir))
        health.update(_read_record(root / "moect-mcp-sync" / ".sync_health.json"))
    except FileNotFoundError:
        state = "never_run"
    except _READ_ERRORS:
        state, hint = "error", "无法读取微信同步状态，请检查导出目录与状态文件。"
    launch = _read_launcher_failure() if include_launcher else None
    if launch:
        attempt, code = launch
        last_attempt = health["last_attempt_at"]
        if not last_attempt or attempt > datetime.fromisoformat(last_attempt):
            return dict(health, state="error", status="config_error", last_error_code=code,
                        last_attempt_at=attempt.isoformat(), hint="微信同步启动失败，请检查计划任务与本地环境。")
    if health["status"] in _FAILURES:
        state, hint = _FAILURES[health["status"]]
    elif health["pending_harvest"]:
        state, hint = "pending_harvest", "微信消息已导出，等待收割。"
    elif health["consecutive_unchanged_scans"] >= 2 and health["status"] == "no_new":
        reference = health["source_latest_message_at"] or health["last_new_message_at"]
        current = (now or datetime.now(UTC)).astimezone(UTC)
        if reference and (current - datetime.fromisoformat(reference)).total_seconds() > stale_hours * 3600:
            state = "stale_hint"
            hint = (f"连续多次扫描水位未变，距最新消息已超过 {stale_hours:g} 小时。"
                    "可能近期没有新消息，也可在 Moect 右上角手动点一次刷新。")
    return dict(health, state=state, hint=hint)
