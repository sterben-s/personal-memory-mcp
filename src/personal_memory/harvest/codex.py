"""Codex rollout 主消息解析器。"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from personal_memory.config import AppConfig
from personal_memory.harvest.base import HarvestBatch, HarvestCursor, HarvestTurn, read_jsonl
from personal_memory.harvest.claude_code import text_blocks

_UUID_SUFFIX = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$", re.IGNORECASE)
_MACHINE_SOURCES = {"subagent", "thread_spawn", "guardian_review", "exec", "automation", "scheduled_task"}
_MAIN_SOURCES = {"user", "cli", "vscode", "desktop", "app_server"}
_INJECTED_PREFIX = re.compile(
    r"(?:# AGENTS\.md instructions(?: for [^\r\n]+)?\s+<INSTRUCTIONS>.*?</INSTRUCTIONS>"
    r"|<(?P<tag>environment_context|subagent_notification|turn_aborted|permissions instructions|"
    r"collaboration_mode|context_summary|compaction_summary|INSTRUCTIONS)>.*?</(?P=tag)>)",
    re.DOTALL,
)
_SUMMARY_PREFIX = "Another language model started to solve this problem and produced a summary of its thinking process."
_AUTOMATION_HEADER = re.compile(r"Automation: [^\r\n]+\r?\nAutomation ID: \S+\r?\nAutomation memory: ")


def _has_agent_marker(fields: dict[str, Any]) -> bool:
    agent = fields.get("agent")
    return isinstance(agent, dict) and any(agent.get(key) for key in ("parent_thread_id", "role", "nickname"))


def _classify_meta(meta: dict[str, Any]) -> str:
    """优先检查子代理和任务标记，桌面端与 CLI 都可能承载这些会话。"""
    main = False
    for source in (meta.get("source"), meta.get("thread_source")):
        if isinstance(source, dict):
            if _has_agent_marker(source) or any(source.get(k) not in (None, False, "") for k in _MACHINE_SOURCES):
                return "machine"
        if isinstance(source, str):
            if source in _MACHINE_SOURCES:
                return "machine"
            main |= source in _MAIN_SOURCES
    if any(meta.get(key) for key in ("agent_role", "agent_nickname", "automation_id", "subagent")):
        return "machine"
    if meta.get("parent_thread_id") and meta.get("agent_path"):
        return "machine"
    automation = meta.get("automation")
    if _has_agent_marker(meta) or (isinstance(automation, dict) and automation.get("id")):
        return "machine"
    return "main" if main else "unknown"


def _metadata(path: Path, end: int) -> Iterable[dict[str, Any]]:
    """只解码可能含来源或目录的已读行。后续会话头也可能声明子代理。"""
    if end <= 0:
        return
    with path.open("rb") as stream:
        while stream.tell() < end:
            line = stream.readline(end - stream.tell())
            if not line.endswith(b"\n"):
                return
            if not any(key in line for key in (b'"session_meta"', b'"turn_context"', b'"thread_settings_applied"')):
                continue
            try:
                record = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if isinstance(record, dict):
                yield record


def classify_codex_session(path: Path) -> str:
    """只按 rollout 头部元数据分类，独立于入箱游标，不用对话猜测来源。"""
    result = "unknown"
    try:
        for record in _metadata(path, path.stat().st_size):
            meta = record.get("payload")
            if record.get("type") == "session_meta" and isinstance(meta, dict):
                source = _classify_meta(meta)
                if source == "machine":
                    return source
                if source == "main":
                    result = source
    except OSError:
        return "unknown"
    return result


def _user_text(content: object) -> str:
    """逐块剥离 Codex 原生前缀，保留同条消息中的人类输入及正文引用。"""
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        text = text_blocks([block], "input_text")
        while match := _INJECTED_PREFIX.match(text):
            text = text[match.end():].lstrip()
        while text.endswith("</subagent_notification>"):
            before, separator, _ = text.rpartition("\n<subagent_notification>")
            if not separator:
                break
            text = before.rstrip()
        if text and not text.startswith(_SUMMARY_PREFIX) and not _AUTOMATION_HEADER.match(text):
            parts.append(text)
    return "\n".join(parts)


class CodexSource:
    """仅采集未压缩 rollout 的用户消息与助手最终回答。"""

    source_agent = "codex"

    def iter_paths(self, cfg: AppConfig) -> Iterable[Path]:
        """匹配 JSONL，压缩历史留给单独的导入流程。"""
        return (path for path in cfg.harvest.codex_dir.rglob("*.jsonl") if path.is_file())

    def read_increment(self, path: Path, cursor: HarvestCursor) -> HarvestBatch:
        """从 session_meta 恢复身份并跳过重复事件流。"""
        turns: list[HarvestTurn] = []
        session_id = cwd = fallback_cwd = ""
        machine = False

        def consume(record: dict[str, Any], *, metadata_only: bool = False) -> None:
            nonlocal session_id, cwd, fallback_cwd, machine
            event = record.get("type")
            payload = record.get("payload")
            if not isinstance(payload, dict):
                return
            if event == "session_meta":
                if _classify_meta(payload) == "machine":
                    machine = True
                    turns.clear()
                for key in ("id", "session_id"):
                    if not session_id and isinstance(value := payload.get(key), str):
                        session_id = value.strip()
                if not cwd and isinstance(value := payload.get("cwd"), str):
                    cwd = value.strip()
                return
            if event == "turn_context" or (event == "event_msg" and payload.get("type") == "thread_settings_applied"):
                if not fallback_cwd and isinstance(value := payload.get("cwd"), str):
                    fallback_cwd = value.strip()
            if machine or metadata_only or event != "response_item" or payload.get("type") != "message":
                return
            role = payload.get("role")
            if role == "user":
                text = _user_text(payload.get("content"))
            elif role == "assistant" and payload.get("phase") == "final_answer":
                text = text_blocks(payload.get("content"), "output_text")
            else:
                return
            if text:
                event_id = payload.get("id")
                ordinal = record.get("ordinal")
                if not isinstance(event_id, str) or not event_id:
                    event_id = f"ordinal:{ordinal}" if type(ordinal) is int else ""
                timestamp = record.get("timestamp")
                turns.append(HarvestTurn(role, text, event_id, timestamp if isinstance(timestamp, str) else ""))

        # 坏行也占物理行号，不能因首条元数据晚于默认窗口而在续读时漏掉来源。
        for record in _metadata(path, cursor.last_byte_offset):
            consume(record, metadata_only=True)
            if machine:
                break
        checkpoint = read_jsonl(path, cursor, consume)
        suffix = _UUID_SUFFIX.search(path.stem)
        return HarvestBatch(session_id or (suffix[0] if suffix else path.stem), cwd or fallback_cwd, turns, checkpoint)
