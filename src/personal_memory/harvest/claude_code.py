"""Claude Code 和 Claude-3p Code 主会话解析器。"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from personal_memory.config import AppConfig
from personal_memory.harvest.base import HarvestBatch, HarvestCursor, HarvestTurn, header_records, read_jsonl

_SKIP_FLAGS = ("isSidechain", "isMeta", "isCompactSummary", "isVisibleInTranscriptOnly")
_MACHINE_ORIGINS = ("host_synthetic", "scheduled", "task_notification", "task-notification",
                    "peer", "plugin", "system")
_INTERACTIVE_ENTRIES = ("cli", "claude-desktop-3p", "claude-desktop", "local-agent", "sdk-ts")
_RECEIPT = re.compile(
    r"\[Request interrupted by user(?: for tool use)?\]"
    r"|<(?P<tag>local-command-stdout|local-command-stderr|local-command-caveat|task-notification)>"
    r"(?:(?!</(?P=tag)>).)*</(?P=tag)>", re.DOTALL,
)


def _subagent_path(path: Path) -> bool:
    return any(part.casefold() == "subagents" for part in path.parts[:-1])


def _tool_result(record: dict[str, Any]) -> bool:
    """回执也使用 user 角色。旧格式只带块类型，没有工具来源字段。"""
    if "toolUseResult" in record or "sourceToolAssistantUUID" in record:
        return True
    message = record.get("message")
    blocks = message.get("content") if isinstance(message, dict) else None
    return isinstance(blocks, list) and bool(blocks) and all(
        isinstance(block, dict) and block.get("type") == "tool_result" for block in blocks
    )


@dataclass
class _ClaudeOrigins:
    """仅保留当前文件的入口与轮次状态，子代理可能共用主会话 ID。"""

    code: bool
    child: bool
    machine: bool = False
    main: bool = False
    unmarked: bool = False
    sdk_cli: bool = False
    automated_turn: bool = False

    def accept(self, record: dict[str, Any]) -> bool:
        """旁支只跳过本条。自动任务的助手回复沿用本轮来源，直到下次输入。"""
        if self.child or record.get("isSidechain") is True or record.get("agentId"):
            self.machine = True
            return False

        entry = record.get("entrypoint")
        origin = record.get("origin")
        kind = origin.get("kind") if isinstance(origin, dict) else None
        turn = record.get("turnOrigin")
        prompt = record.get("promptSource")
        human = turn == "human" or kind == "human" or prompt == "typed"
        if self.code and entry == "sdk-cli":
            self.sdk_cli = True
            self.unmarked = False
        elif entry in _INTERACTIVE_ENTRIES or human:
            self.sdk_cli = False
        if self.sdk_cli:
            self.machine = True
            return False

        user = record.get("type") == "user"
        # promptSource=sdk 也用于桌面真人输入。turnOrigin 才是该轮的来源。
        if (turn in _MACHINE_ORIGINS or kind in _MACHINE_ORIGINS or prompt == "system"
                or (turn == "sdk" and not human)):
            self.machine = True
            if user and not record.get("isMeta"):
                self.automated_turn = True
            return False
        if user and _tool_result(record):
            return False
        if user and not any(record.get(flag) is True for flag in _SKIP_FLAGS):
            message = record.get("message")
            if isinstance(message, dict) and not _user_text(message.get("content")):
                # 命令回显和中断提示也用 user 角色，不应恢复真人轮次。
                self.machine = True
                return False
            self.automated_turn = False
            if human or entry in _INTERACTIVE_ENTRIES or (not self.code and entry == "sdk-cli"):
                self.main = True
            else:
                self.unmarked = True
        return not self.automated_turn

    def classification(self) -> str:
        if self.child or self.machine:
            return "mixed" if self.main or self.unmarked else "machine"
        return "main" if self.main else "unknown"


def classify_claude_session(path: Path) -> str:
    """只读单份完整日志的来源元数据，不依赖收割游标，不跨文件关联 sessionId。

    Cowork 使用原生 projects/session 目录。混合文件与来源不明的旧文件保留待核。
    """
    cowork = path.parent.name.casefold() == "session" and path.parent.parent.name.casefold() == "projects"
    state = _ClaudeOrigins(code=not cowork, child=_subagent_path(path))
    try:
        end = HarvestCursor(last_byte_offset=path.stat().st_size)
        for record in header_records(path, end, limit=None):
            state.accept(record)
            if state.machine and state.main:
                return "mixed"
    except OSError:
        return "unknown"
    return state.classification()


def text_blocks(content: object, block_type: str) -> str:
    """仅拼接指定类型的非空文本块。"""
    if not isinstance(content, list):
        return ""
    return "\n".join(
        text.strip() for block in content
        if isinstance(block, dict) and block.get("type") == block_type
        and isinstance(text := block.get("text"), str) and text.strip()
    )


def _project_directory(cwd: str, encoded_name: str) -> PureWindowsPath | None:
    """返回编码完全匹配的祖先，避免用连字符反解目录。"""
    location = PureWindowsPath(cwd)
    for ancestor in (location, *location.parents):
        encoded = str(ancestor).replace(":", "-").replace("\\", "-")
        if encoded.casefold() == encoded_name.casefold():
            return ancestor
    return None


def strip_host_reminders(text: str) -> str:
    """仅剥离行首连续的宿主说明，保留其后的真人请求和正文里的引用。"""
    while text.startswith("<system-reminder>"):
        _, end, tail = text.partition("</system-reminder>")
        if not end:
            break
        text = tail.lstrip()
    return text


def _user_text(content: object) -> str:
    """按文本块过滤完整宿主回执，保留用户在正文中的引用和主动输入的命令。"""
    if isinstance(content, str):
        blocks = [content]
    elif isinstance(content, list):
        blocks = [text_blocks([block], "text") for block in content]
    else:
        return ""
    parts = []
    for block in blocks:
        text = strip_host_reminders(block.strip())
        if text and not _RECEIPT.fullmatch(text):
            parts.append(text)
    return "\n".join(parts)


def _chat_turn(record: dict[str, Any]) -> HarvestTurn | None:
    """按主会话白名单提取用户输入或助手文本。"""
    role = record.get("type")
    if role not in ("user", "assistant") or any(record.get(flag) is True for flag in _SKIP_FLAGS):
        return None
    message = record.get("message")
    if not isinstance(message, dict) or message.get("role", role) != role:
        return None
    content = message.get("content")
    if role == "user" and _tool_result(record):
        return None
    text = _user_text(content) if role == "user" else text_blocks(content, "text")
    event_id, timestamp = record.get("uuid"), record.get("timestamp")
    return HarvestTurn(role, text, event_id if isinstance(event_id, str) else "",
                       timestamp if isinstance(timestamp, str) else "") if text else None


class ClaudeCodeSource:
    """同一日志目录覆盖 Claude Code 和 Claude-3p Code。"""

    source_agent = "claude-code"

    def iter_paths(self, cfg: AppConfig) -> Iterable[Path]:
        """仅匹配项目目录下的主会话文件。"""
        return (path for path in cfg.harvest.claude_code_dir.glob("*/*.jsonl")
                if path.is_file() and path.parent.name.casefold() != "subagents")

    def project_hint(self, path: Path, cwd: str) -> str:
        """匹配真实项目根后交给调度器映射工作区一级目录。"""
        return str(_project_directory(cwd, path.parent.name) or PureWindowsPath(cwd))

    def read_increment(self, path: Path, cursor: HarvestCursor) -> HarvestBatch:
        """从已读部分恢复入口和轮次来源，仅对新增完整行输出文本。"""
        turns: list[HarvestTurn] = []
        cwd = session_id = ""
        matched_project = None
        match_directory = self.source_agent == "claude-code"
        state = _ClaudeOrigins(code=match_directory, child=_subagent_path(path))

        def consume(record: dict[str, Any], *, history: bool = False) -> None:
            nonlocal cwd, matched_project, session_id
            if not state.accept(record):
                # 旧版日志可能先写无标记的派单，再补 sdk-cli 入口。
                if state.sdk_cli and not state.main:
                    turns.clear()
                    cwd = session_id = ""
                    matched_project = None
                return
            if isinstance(value := record.get("cwd"), str) and (value := value.strip()):
                if match_directory and matched_project is None:
                    matched_project = _project_directory(value, path.parent.name)
                if not cwd and (not match_directory or _chat_turn(record) is not None):
                    cwd = value
            if not session_id and isinstance(value := record.get("sessionId"), str):
                session_id = value.strip()

            if not history and (turn := _chat_turn(record)):
                turns.append(turn)

        for record in header_records(path, cursor, limit=None):
            consume(record, history=True)
        checkpoint = read_jsonl(path, cursor, consume)
        # 编码目录可能只匹配到工作区根。保留真实 cwd 供工作区内的一级项目判定。
        hint = str(matched_project) if matched_project is not None else self.project_hint(path, cwd) if cwd else ""
        return HarvestBatch(session_id or path.stem, hint, turns, checkpoint, cwd=cwd)
