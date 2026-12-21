"""Antigravity 主 transcript 解析器。"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from personal_memory.config import AppConfig
from personal_memory.harvest.base import HarvestBatch, HarvestCursor, HarvestTurn, read_jsonl, should_exclude_path

_METADATA = re.compile(r"<(ADDITIONAL_METADATA|USER_SETTINGS_CHANGE)\b[^>]*>.*?(?:</\1\s*>|$)", re.DOTALL)
_REQUEST = re.compile(r"<USER_REQUEST>(.*?)</USER_REQUEST>", re.DOTALL)


def child_conversation_ids(directory: Path) -> set[str]:
    """子会话的 transcript 也在顶层。依据父会话登记的 ID 排除，不能排除父会话。"""
    children: set[str] = set()
    for path in directory.glob("*/.system_generated/subagents/*.json"):
        if should_exclude_path(path, ()) or not path.resolve().is_relative_to(directory.resolve()):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError, RecursionError):
            continue
        sid = data.get("conversationId") if isinstance(data, dict) else None
        if isinstance(sid, str) and sid.strip() and sid.casefold() != path.parents[2].name.casefold():
            children.add(sid.strip().casefold())
    return children


def _workspace_hint(brain: Path) -> str:
    """只在有明确 workspace URI 时推断项目，脑会话 ID 不作为项目。"""
    root = brain / ".system_generated" / "subagents"
    for path in sorted(root.glob("*.json")):
        if should_exclude_path(path, ()) or not path.resolve().is_relative_to(root.resolve()):
            continue
        try:
            meta = json.loads(path.read_text(encoding="utf-8-sig"))
            uris = meta.get("workspaceUris") if isinstance(meta, dict) else None
            if not isinstance(uris, list) or not uris or not isinstance(uris[0], str):
                continue
            raw = uris[0].strip()
            if raw.lower().startswith("file:"):
                uri = urlsplit(raw)
                raw = unquote(uri.path)
                if uri.netloc and uri.netloc.casefold() != "localhost":
                    raw = f"//{uri.netloc}{raw}"
                elif re.match(r"^/[A-Za-z]:/", raw):
                    raw = raw[1:]
            if raw:
                return raw
        except (OSError, ValueError, RecursionError):
            continue
    return ""


class AntigravitySource:
    """仅从主 transcript 收割明确的用户请求和可见回答。"""

    source_agent = "antigravity"

    def iter_paths(self, cfg: AppConfig) -> Iterable[Path]:
        """精确匹配主日志，跳过同目录的工具产物。"""
        directory = cfg.harvest.antigravity_dir
        children = child_conversation_ids(directory)
        return (path for path in directory.glob("*/.system_generated/logs/transcript.jsonl")
                if path.parents[2].name.casefold() not in children and path.is_file())

    def read_increment(self, path: Path, cursor: HarvestCursor) -> HarvestBatch:
        """按新增物理行读取主会话。"""
        brain = path.parents[2]
        if brain.name.casefold() in child_conversation_ids(brain.parent):
            return HarvestBatch(brain.name, "", [], read_jsonl(path, cursor, lambda _: None))
        turns: list[HarvestTurn] = []

        def consume(record: dict[str, Any]) -> None:
            content = record.get("content")
            if not isinstance(content, str) or not content.strip():
                return
            step = record.get("step_index")
            event_id = str(step) if type(step) is int else ""
            timestamp = record.get("created_at")
            timestamp = timestamp if isinstance(timestamp, str) else ""
            match record.get("type"):
                case "USER_INPUT":
                    # 旧日志无 source 时沿用显式请求壳。有字段时只认可用户主动输入。
                    if record.get("source", "USER_EXPLICIT") != "USER_EXPLICIT":
                        return
                    request = _REQUEST.search(_METADATA.sub("", content))
                    if request and (text := request[1].strip()):
                        turns.append(HarvestTurn("user", text, event_id, timestamp))
                case "PLANNER_RESPONSE":
                    turns.append(HarvestTurn("assistant", content.strip(), event_id, timestamp))

        checkpoint = read_jsonl(path, cursor, consume)
        return HarvestBatch(brain.name, _workspace_hint(brain) if turns else "", turns, checkpoint)
