"""Claude Code 和 Claude-3p Code 主会话解析器。"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path, PureWindowsPath
from typing import Any

from personal_memory.config import AppConfig
from personal_memory.harvest.base import HarvestBatch, HarvestCursor, HarvestTurn, header_records, read_jsonl

_SKIP_FLAGS = ("isSidechain", "isMeta", "isCompactSummary", "isVisibleInTranscriptOnly")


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


def _chat_turn(record: dict[str, Any]) -> HarvestTurn | None:
    """按主会话白名单提取用户输入或助手文本。"""
    role = record.get("type")
    if role not in ("user", "assistant") or any(record.get(flag) is True for flag in _SKIP_FLAGS):
        return None
    if record.get("promptSource") == "system":
        return None
    message = record.get("message")
    if not isinstance(message, dict) or message.get("role", role) != role:
        return None
    content = message.get("content")
    text = content.strip() if role == "user" and isinstance(content, str) else text_blocks(content, "text")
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
        """提取同一主会话的新轮次，缺少元数据时回看头部。"""
        turns: list[HarvestTurn] = []
        cwd = session_id = ""
        matched_project = None
        machine_session = False
        # Cowork 的目录为不透明 ID，且不使用 Claude Code 的入口分类。
        match_directory = self.source_agent == "claude-code"

        def metadata(record: dict[str, Any]) -> None:
            nonlocal cwd, matched_project, session_id, machine_session
            if match_directory and record.get("entrypoint") == "sdk-cli":
                machine_session = True
            if record.get("isSidechain") is True:
                return
            if isinstance(value := record.get("cwd"), str) and (value := value.strip()):
                if match_directory and matched_project is None:
                    matched_project = _project_directory(value, path.parent.name)
                if not cwd and (not match_directory or _chat_turn(record) is not None):
                    cwd = value
            if not session_id and isinstance(value := record.get("sessionId"), str):
                session_id = value.strip()

        def consume(record: dict[str, Any]) -> None:
            metadata(record)
            if not machine_session and (turn := _chat_turn(record)):
                turns.append(turn)

        for record in header_records(path, cursor, limit=None if match_directory else 64):
            metadata(record)
            # 入口标记可能晚于 cwd 和 sessionId，续读时也要查到它。
            if machine_session or (not match_directory and session_id and cwd):
                break
        checkpoint = read_jsonl(path, cursor, consume)
        # 编码目录可能只匹配到工作区根。保留真实 cwd 供工作区内的一级项目判定。
        hint = str(matched_project) if matched_project is not None else self.project_hint(path, cwd) if cwd else ""
        return HarvestBatch(session_id or path.stem, hint, [] if machine_session else turns, checkpoint, cwd=cwd)
