"""Codex rollout 主消息解析器。"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path, PureWindowsPath
from typing import Any

from personal_memory.config import AppConfig
from personal_memory.harvest.base import HarvestBatch, HarvestCursor, HarvestTurn, header_records, read_jsonl
from personal_memory.harvest.claude_code import text_blocks

_UUID_SUFFIX = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$", re.IGNORECASE)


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

        def consume(record: dict[str, Any], *, metadata_only: bool = False) -> None:
            nonlocal session_id, cwd, fallback_cwd
            event = record.get("type")
            payload = record.get("payload")
            if not isinstance(payload, dict):
                return
            if event == "session_meta":
                for key in ("id", "session_id"):
                    if not session_id and isinstance(value := payload.get(key), str):
                        session_id = value.strip()
                if not cwd and isinstance(value := payload.get("cwd"), str):
                    cwd = value.strip()
                return
            if event == "turn_context" or (event == "event_msg" and payload.get("type") == "thread_settings_applied"):
                if not fallback_cwd and isinstance(value := payload.get("cwd"), str):
                    fallback_cwd = value.strip()
            if metadata_only or event != "response_item" or payload.get("type") != "message":
                return
            role = payload.get("role")
            if role == "user":
                block_type = "input_text"
            elif role == "assistant" and payload.get("phase") == "final_answer":
                block_type = "output_text"
            else:
                return
            if text := text_blocks(payload.get("content"), block_type):
                event_id = payload.get("id")
                ordinal = record.get("ordinal")
                if not isinstance(event_id, str) or not event_id:
                    event_id = f"ordinal:{ordinal}" if type(ordinal) is int else ""
                timestamp = record.get("timestamp")
                turns.append(HarvestTurn(role, text, event_id, timestamp if isinstance(timestamp, str) else ""))

        for record in header_records(path, cursor):
            consume(record, metadata_only=True)
            if session_id and cwd:
                break
        checkpoint = read_jsonl(path, cursor, consume)
        suffix = _UUID_SUFFIX.search(path.stem)
        return HarvestBatch(session_id or (suffix[0] if suffix else path.stem),
                            PureWindowsPath(cwd or fallback_cwd).name, turns, checkpoint)
