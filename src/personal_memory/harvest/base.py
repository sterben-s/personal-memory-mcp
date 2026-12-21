"""采集来源契约、增量游标、文本分块及入箱调度。"""

from __future__ import annotations

import hashlib
import json
import ntpath
import os
import re
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import ExitStack, closing, contextmanager, nullcontext
from copy import copy
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from fnmatch import fnmatchcase
from itertools import chain, groupby, islice
from pathlib import Path, PureWindowsPath
from typing import Any, BinaryIO, Literal, Protocol
from uuid import uuid4

from personal_memory.config import AppConfig
from personal_memory.entity_meta import safe_label, safe_people, safe_scope, safe_session
from personal_memory.harvest.redactor import redact_text
from personal_memory.wechat_privacy import clean_wechat_text
from personal_memory.index import open_db, transaction, upsert_document
from personal_memory.models import CHINA_TZ, PROJECT_SLUG_PREFIX_LEN, MemoryDocument, normalize_project_name, now_iso
from personal_memory.storage.markdown_io import (
    atomic_write_text, normalize_lf, parse_markdown_file, serialize_document, slugify_filename,
)

_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})([^\n]*)$")
_TURN_FORMAT = "<!-- harvest-turns:v2 -->"
_LEGACY_TURN_FORMAT = "<!-- harvest-turns:v1 -->"
_PARTIAL_USER = "用户（分片）"
_LEGACY_TURN_ROLES = "用户|助手"
_TURN_ROLES = f"{_LEGACY_TURN_ROLES}|{_PARTIAL_USER}"
_LEGACY_TURN_LINE = re.compile(rf"^({_LEGACY_TURN_ROLES})[：:](.*)$")
_TURN_LINE = re.compile(rf"^({_TURN_ROLES})[：:](.*)$")
_TURN_ESCAPE = re.compile(rf"^\\*(?:{_TURN_ROLES})[：:]", re.MULTILINE)
_PROTECTED_FILE_PATTERNS = (
    ".env", ".env.*", "*.env", "secrets.json", "credentials.json", "*accounts.json",
    "*credentials.json", "*secrets.json", "*.pem", "*.key", "id_rsa", "id_ed25519",
)
_REDACTION_MARKER = re.compile(r"\[REDACTED:[A-Z_]+\]")
_CHUNK_MARKER = re.compile(_REDACTION_MARKER.pattern + rf"|^\\+(?:{_TURN_ROLES})[：:]", re.MULTILINE)
_OPAQUE_SESSION_LABEL = re.compile(r"[0-9a-fA-F]{32}")
_TEMP_SESSION_PARENTS = frozenset({"temp", "tmp", "local-agent-mode-sessions", "session-directories"})


@dataclass(frozen=True, slots=True)
class HarvestTurn:
    """来源解析器提取的一条用户或助手纯文本消息。"""

    role: Literal["user", "assistant"]
    text: str
    event_id: str = ""
    timestamp: str = ""
    peer_name: str = ""
    _legacy_digest: bytes = b""


@dataclass(frozen=True, slots=True)
class HarvestChunk:
    """携带来源会话和项目归属的待入箱片段。"""

    source_agent: str
    session_id: str
    project: str
    text: str
    event_time: str = ""
    kind: Literal["harvest_chunk", "backfill_chunk"] = "harvest_chunk"
    project_from_path: bool = False
    people: tuple[str, ...] = ()
    conversation_name: str = ""
    wechat_scope: str = ""
    event_time_estimated: bool = False


@dataclass(frozen=True, slots=True)
class HarvestCursor:
    """已处理字节位置和物理行号，零值表示从头读取。"""

    last_byte_offset: int = 0
    last_line_no: int = 0
    last_mtime_ns: int = 0


@dataclass(frozen=True, slots=True)
class HarvestBatch:
    """单个日志文件本次读到的轮次和下一个安全游标。"""

    session_id: str
    project_hint: str | Path
    turns: Sequence[HarvestTurn]
    cursor: HarvestCursor
    cwd: str = ""  # 仅供当前采集判定，不得落盘。
    conversation_name: str = ""  # 微信适配器提供已匹配白名单的会话显示名。
    wechat_scope: str = "unknown"


class HarvestSource(Protocol):
    """日志适配器仅负责发现文件、增量解析和提取会话元数据。"""

    source_agent: str

    def iter_paths(self, cfg: AppConfig) -> Iterable[Path]:
        """列出候选日志路径，发现阶段不读取文件正文。"""
        ...

    def read_increment(self, path: Path, cursor: HarvestCursor) -> HarvestBatch:
        """从字节游标读取完整记录，未完整写入的尾行留到下次。"""
        ...


def _jsonl_records(stream: BinaryIO, end: int) -> Iterator[dict[str, Any] | None]:
    """流式读取快照内的完整行，坏行仍占一个物理行号。"""
    while stream.tell() < end:
        line = stream.readline(end - stream.tell())
        if not line.endswith(b"\n"):
            return
        try:
            parsed = json.loads(line)
        except (ValueError, RecursionError):
            parsed = None
        yield parsed if isinstance(parsed, dict) else None


def header_records(path: Path, cursor: HarvestCursor, *, limit: int | None = 64) -> Iterator[dict[str, Any]]:
    """回读已消费的记录恢复元数据，默认只查看头部。"""
    if cursor.last_byte_offset:
        with path.open("rb") as stream:
            for record in islice(_jsonl_records(stream, cursor.last_byte_offset), limit):
                if record is not None:
                    yield record


def read_jsonl(
    path: Path, cursor: HarvestCursor, consume: Callable[[dict[str, Any]], None],
) -> HarvestCursor:
    """从游标读取新增完整行，并返回最后一条完整行的下一字节。"""
    offset, line_no = cursor.last_byte_offset, cursor.last_line_no
    with path.open("rb") as stream:
        stat = os.fstat(stream.fileno())
        if offset > stat.st_size:
            offset, line_no = 0, 0
        stream.seek(offset)
        for record in _jsonl_records(stream, stat.st_size):
            offset = stream.tell()
            line_no += 1
            if record is not None:
                consume(record)
    return HarvestCursor(offset, line_no, stat.st_mtime_ns)


def _cursor_path(path: str | Path) -> str:
    """统一为小写绝对正斜杠路径，合并同一日志的路径别名。"""
    return Path(path).resolve().as_posix().lower()


def _stored_prefix(conn: sqlite3.Connection, source_agent: str, path_key: str) -> bytes | None:
    """兼容升级前的索引和只读预览，不在读取时改表。"""
    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'harvest_cursor_prefixes'"
    ).fetchone() is None:
        return None
    row = conn.execute(
        "SELECT digest FROM harvest_cursor_prefixes WHERE source_agent = ? AND source_file = ?",
        (source_agent, path_key),
    ).fetchone()
    return row[0] if row is not None else None


def _prefix_digest(path: str | Path, offset: int) -> bytes:
    """只比较已消费的字节，短文件正常追加时不会误判轮转。"""
    with Path(path).open("rb") as stream:
        return hashlib.sha256(stream.read(min(512, offset))).digest()


def read_cursor(
    conn: sqlite3.Connection, source_agent: str, path: str | Path, *, file_size: int | None = None,
) -> HarvestCursor:
    """文件变短或已消费的首部被替换时，返回零值游标。"""
    path_key = _cursor_path(path)
    row = conn.execute(
        """SELECT last_byte_offset, last_line_no, last_mtime_ns FROM harvest_cursors
           WHERE source_agent = ? AND source_file = ?""",
        (source_agent, path_key),
    ).fetchone()
    if row is None:
        return HarvestCursor()
    size = Path(path).stat().st_size if file_size is None else file_size
    if row[0] > size:
        return HarvestCursor()
    digest = _stored_prefix(conn, source_agent, path_key)
    if digest is not None and digest != _prefix_digest(path, row[0]):
        return HarvestCursor()
    return HarvestCursor(*row)


def update_cursor(conn: sqlite3.Connection, source_agent: str, path: str | Path, cursor: HarvestCursor) -> None:
    """原子更新游标、首部指纹和本地更新时间。"""
    if min(cursor.last_byte_offset, cursor.last_line_no, cursor.last_mtime_ns) < 0:
        raise ValueError("收割游标不能为负数。")
    path_key = _cursor_path(path)
    digest = _prefix_digest(path, cursor.last_byte_offset)
    with transaction(conn):
        conn.execute("""CREATE TABLE IF NOT EXISTS harvest_cursor_prefixes (
            source_agent TEXT NOT NULL, source_file TEXT NOT NULL, digest BLOB NOT NULL,
            PRIMARY KEY (source_agent, source_file),
            FOREIGN KEY (source_agent, source_file) REFERENCES harvest_cursors(source_agent, source_file) ON DELETE CASCADE
        ) WITHOUT ROWID""")
        conn.execute(
            """INSERT INTO harvest_cursors
                   (source_agent, source_file, last_byte_offset, last_line_no, last_mtime_ns, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(source_agent, source_file) DO UPDATE SET
                   last_byte_offset = excluded.last_byte_offset, last_line_no = excluded.last_line_no,
                   last_mtime_ns = excluded.last_mtime_ns, updated_at = excluded.updated_at""",
            (source_agent, path_key, cursor.last_byte_offset, cursor.last_line_no, cursor.last_mtime_ns, now_iso()),
        )
        conn.execute(
            """INSERT INTO harvest_cursor_prefixes VALUES (?, ?, ?)
               ON CONFLICT(source_agent, source_file) DO UPDATE SET digest = excluded.digest""",
            (source_agent, path_key, digest),
        )


def should_exclude_path(path: str | Path, exclude_path_patterns: Iterable[str]) -> bool:
    """按大小写无关的 glob 排除原始文件及链接指向的常见凭据文件。"""
    original = Path(path)
    resolved = _cursor_path(original)
    names = (PureWindowsPath(original).name.casefold(), resolved.rsplit("/", 1)[-1])
    if any(fnmatchcase(name, pattern) for name in names for pattern in _PROTECTED_FILE_PATTERNS):
        return True
    for pattern in exclude_path_patterns:
        normalized = pattern.strip().replace("\\", "/").lower()
        if normalized and (fnmatchcase(resolved, normalized) or fnmatchcase(resolved, f"*/{normalized}")):
            return True
    return False


def is_opaque_claude_project(project: str, source_agent: str) -> bool:
    """仅检查 Claude Code 旧标签的来源和形状，不据此判定完整路径。"""
    return source_agent == "claude-code" and _OPAQUE_SESSION_LABEL.fullmatch(project) is not None


def _is_temporary_claude_path(path: PureWindowsPath) -> bool:
    """工作区外，只有会话/临时目录或客户端数据目录下的十六进制祖先才视作会话目录。"""
    in_session_area = False
    parts = [part.casefold() for part in path.parts]
    for parent, part in zip(parts, parts[1:]):
        if in_session_area and _OPAQUE_SESSION_LABEL.fullmatch(part):
            return True
        if part in _TEMP_SESSION_PARENTS or (parent == "appdata" and part in {"local", "roaming", "locallow"}):
            in_session_area = True
    return False


def infer_project_slug(
    cwd_or_hint: str | Path, workspace_root: str | Path, *, source_agent: str = "", cwd: str = "",
) -> str:
    """工作区内取第一级子目录，根目录和特定来源的临时目录归为跨项目。"""
    raw = str(cwd_or_hint).strip()
    if source_agent == "wechat":
        return normalize_project_name(raw) or "wechat-work"
    if not raw:
        return ""
    workspace = PureWindowsPath(ntpath.normpath(str(workspace_root)))
    short_hint = PureWindowsPath(raw)
    if not short_hint.anchor and len(short_hint.parts) == 1 and short_hint.name.casefold() == workspace.name.casefold():
        return ""
    hint = PureWindowsPath(ntpath.normpath(raw))
    candidate = hint if hint.anchor else workspace / hint
    candidate = PureWindowsPath(ntpath.normpath(str(candidate)))
    if cwd:
        location = PureWindowsPath(ntpath.normpath(cwd))
        if location.is_relative_to(workspace):
            candidate = location
    if candidate.is_relative_to(workspace):
        parts = candidate.relative_to(workspace).parts
        name = parts[0] if parts else ""
    else:
        if source_agent == "claude-code":
            location = PureWindowsPath(ntpath.normpath(cwd)) if cwd else candidate
            if not location.is_relative_to(workspace) and _is_temporary_claude_path(location):
                return ""
        name = candidate.name
    name = normalize_project_name(name)
    if not name or (not hint.root and is_opaque_claude_project(name, source_agent)):
        return ""
    # 长项目保留原始标识，短项目沿用已有的收割标签。
    return name if len(name) > PROJECT_SLUG_PREFIX_LEN else slugify_filename(name).lower()


def fold_long_code_blocks(text: str, max_lines: int = 40) -> str:
    """折叠超过阈值的反引号或波浪线围栏，计数只包含代码行。"""
    if max_lines < 0:
        raise ValueError("代码块行数上限不能为负数。")
    lines = normalize_lf(text).split("\n")
    output = []
    start = None
    fence = ""
    for index, line in enumerate(lines):
        match = _FENCE.fullmatch(line)
        if start is None:
            if match and (match[1][0] == "~" or "`" not in match[2]):
                start, fence = index, match[1]
            else:
                output.append(line)
        elif match and match[1].startswith(fence) and not match[2].strip():
            output.extend(["[代码块省略]"] if index - start - 1 > max_lines else lines[start:index + 1])
            start = None
    if start is not None:
        body_lines = len(lines) - start - 1 - int(lines[-1] == "")
        if body_lines > max_lines:
            output.append("[代码块省略]")
            if lines[-1] == "":
                output.append("")
        else:
            output.extend(lines[start:])
    return "\n".join(output)


def _usable_turns(turns: Iterable[HarvestTurn]) -> list[HarvestTurn]:
    """只保留非空有效消息，先折叠长代码块再计算字符阈值。"""
    return [
        replace(turn, text=fold_long_code_blocks(turn.text).strip())
        for turn in turns if turn.role in ("user", "assistant") and turn.text.strip()
    ]


_DECISION_SIGNAL = re.compile(
    r"改成|改为|改用|换成|纠正|更正|说错|不对|不是.{0,30}是|取消|作废|撤回|否决|推翻|放弃|不要|不再|不用|别再|禁止"
    r"|不同意|否定|不行|反对|拒绝|别用"
    r"|以后都|今后都|记住|记一下|就按|就选|选定|决定|拍板|定了|定为|确认采用|保留原|恢复原|回退|先停"
)


def has_decision_signal(text: str) -> bool:
    """收割阈值和日梦抽样共用同一组用户决策信号。"""
    return _DECISION_SIGNAL.search(text) is not None


def _split_spans(text: str, max_chars: int) -> Iterator[tuple[int, int]]:
    """优先在临近上限的换行处分块，保留各块的字符范围。"""
    if max_chars <= 0:
        raise ValueError("收割分块字符上限必须大于零。")
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = text.rfind("\n", start + max_chars // 2, end)
            if boundary >= start:
                end = boundary + 1
            # 换行或硬边界都应保留完整的脱敏占位符和转义角色头。
            for marker in _CHUNK_MARKER.finditer(text, max(start, end - 32), end + 32):
                if start < marker.start() < end < marker.end():
                    end = marker.start()
                    break
        if text[start:end].strip():
            yield start, end
        start = end


def redact_fragment(body: str) -> tuple[str, dict[str, int]]:
    """新片的真实角色头已与正文区分，跨行脱敏只在同一轮内进行。"""
    header = body.lstrip().partition("\n")[0]
    if header not in (_TURN_FORMAT, _LEGACY_TURN_FORMAT):
        return redact_text(body)
    roles = _TURN_ROLES if header == _TURN_FORMAT else _LEGACY_TURN_ROLES
    counts: Counter[str] = Counter()
    parts = []
    for turn in re.split(rf"(?m)(?=^(?:{roles})[：:])", body):
        text, hits = redact_text(turn)
        counts.update(hits)
        parts.append(text)
    return "".join(parts), dict(counts)


def iter_harvest_user_turns(body: str, first_line: int = 1) -> Iterator[tuple[int, str, bool]]:
    """返回行号、用户段落和可信标记。分片与无格式头的后续轮次均不可信。"""
    lines: Iterator[tuple[int, str]] = enumerate(normalize_lf(body).split("\n"), first_line)
    first = next(((number, line) for number, line in lines if line.strip()), None)
    if first is None:
        return
    split_format = first[1] == _TURN_FORMAT
    trusted_format = split_format or first[1] == _LEGACY_TURN_FORMAT
    role_line = _TURN_LINE if split_format else _LEGACY_TURN_LINE
    if not trusted_format:
        lines = chain((first,), lines)

    origin: tuple[int, bool] | None = None
    text: list[str] = []
    fence = ""
    paragraph_start = True
    for number, line in lines:
        blank = not line.strip()
        role = role_line.fullmatch(line)
        if fence and paragraph_start and role and origin is not None:
            # 旧收割用空行分隔轮次。围栏内仅段首角色行可能换人，闭合后不再采信。
            yield origin[0], "\n".join(text).rstrip(), origin[1]
            origin = None
            text = []
        if not fence and role:
            if origin is not None:
                yield origin[0], "\n".join(text).rstrip(), origin[1]
            label, line = role.groups()
            origin = ((number, label == "用户" and (trusted_format or number == first[0]))
                      if label in ("用户", _PARTIAL_USER) and (trusted_format or paragraph_start) else None)
            text = []
        was_fenced = bool(fence)
        if trusted_format:
            if line.startswith("\\") and role_line.match(line.lstrip("\\")):
                line = line[1:]
        elif marker := _FENCE.fullmatch(line):
            if not fence and (marker[1][0] == "~" or "`" not in marker[2]):
                fence = marker[1]
            elif fence and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
        # 旧片的围栏可能没有闭合，后面的文字有可能已跨到助手轮次。
        if origin is not None:
            text.append("" if was_fenced or fence else line)
        paragraph_start = blank
    if origin is not None:
        yield origin[0], "\n".join(text).rstrip(), origin[1]


@dataclass(frozen=True, slots=True)
class _TurnSlice:
    text: str
    stamp: str
    people: tuple[str, ...]
    estimated: bool


def _turn_chunks(
    turns: Iterable[tuple[HarvestTurn, datetime | None]], max_chars: int,
) -> Iterator[_TurnSlice]:
    """每个日组只输出含真实用户轮次的块，助手回复仅保留能随用户入箱的上下文。"""
    header = _TURN_FORMAT + "\n"
    max_chars -= len(header)
    if max_chars <= 3:
        raise ValueError("收割分块须能容纳格式标识、角色头和正文。")
    parts: list[str] = []
    size = 0
    has_user = False
    latest: tuple[datetime, str] | None = None
    people: list[str] = []
    estimated = False

    def current() -> _TurnSlice:
        return _TurnSlice(header + "\n\n".join(parts), latest[1] if latest else "", tuple(people), estimated)

    for turn, instant in turns:
        is_user = turn.role == "user"
        prefix = "用户：" if is_user else "助手："
        # 先转义再按实际落盘字数分块，正文里原有的反斜杠也可还原。
        text = _TURN_ESCAPE.sub(lambda match: "\\" + match[0], turn.text)
        limit = max_chars - len(prefix)
        if is_user and len(text) > limit:
            # 同一长轮次的首片和续片都不能作为完整原话。
            prefix = f"{_PARTIAL_USER}："
            limit = max_chars - len(prefix)
        suffix = ""
        if not is_user and has_user:
            limit -= size + 2
            if len(text) > limit:
                limit -= 1  # 给截断提示留位。首个脱敏标记也放不下时略过这条回复。
                marker = _REDACTION_MARKER.match(text)
                if limit <= 0 or (marker and marker.end() > limit):
                    continue
                suffix = "…"
        for start, end in _split_spans(text, limit):
            fragment = text[start:end].strip()
            if not is_user and not start and text.startswith('[对方·') and ']' not in fragment:
                break
            part = prefix + fragment + suffix
            if parts and size + 2 + len(part) > max_chars:
                if has_user:
                    yield current()
                parts, size, latest, has_user = [], 0, None, False
                people.clear()
                estimated = False
            size += len(part) + (2 if parts else 0)
            parts.append(part)
            has_user |= is_user
            estimated |= instant is None
            if not is_user and turn.peer_name and len(people) < 8:
                peer = safe_label(turn.peer_name, kind='person')
                if peer and peer not in people and (start or fragment != f'[对方·{peer}]'):
                    people.append(peer)
            if instant is not None and (latest is None or instant >= latest[0]):
                latest = instant, turn.timestamp
            if not is_user and has_user:
                break
    if has_user:
        yield current()


def chunk_turns(turns: Iterable[HarvestTurn], max_chars: int = 4000) -> list[str]:
    """按北京时间自然日和字符上限切分，角色头也计入长度。"""
    timed = ((turn, _event_datetime(turn.timestamp)) for turn in _usable_turns(turns))
    groups = groupby(timed, key=lambda pair: pair[1].astimezone(CHINA_TZ).date() if pair[1] else None)
    return [part.text for _, group in groups for part in _turn_chunks(group, max_chars)]


def _event_datetime(value: str) -> datetime | None:
    """校验来源 ISO 时间；未标注时区的时间按本地时间解释。"""
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.astimezone(UTC)
    except (ValueError, OverflowError, OSError):
        return None


def _timed_chunks(
    turns: Iterable[HarvestTurn], *, fallback: datetime, cutoff: datetime,
    agent: str, session: str, project: str, counts: Counter[str], project_from_path: bool = False,
    conversation_name: str = '', wechat_scope: str = '',
) -> Iterator[HarvestChunk]:
    """按历史边界与北京时间自然日分组，完整消息脱敏后再切分。"""
    def redacted_turns() -> Iterator[tuple[HarvestTurn, datetime | None]]:
        for turn in turns:
            text, hits = redact_text(turn.text)
            counts.update(hits)
            if agent == 'wechat':
                text = clean_wechat_text(text)
            yield replace(turn, text=text), _event_datetime(turn.timestamp)

    def group_key(pair: tuple[HarvestTurn, datetime | None]):
        instant = pair[1] or fallback
        return instant < cutoff, instant.astimezone(CHINA_TZ).date()

    for (historical, _), group in groupby(redacted_turns(), key=group_key):
        for part in _turn_chunks(group, 4000):
            yield HarvestChunk(agent, session, project, part.text, part.stamp or fallback.isoformat(),
                               'backfill_chunk' if historical else 'harvest_chunk', project_from_path=project_from_path,
                               people=part.people, conversation_name=conversation_name, wechat_scope=wechat_scope,
                               event_time_estimated=part.estimated)


@contextmanager
def _undo_created() -> Iterator[list[Path]]:
    """入箱或事务失败时清理本批次新建文件，保留原有记忆。"""
    created: list[Path] = []
    try:
        yield created
    except BaseException as error:
        for path in created:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                error.add_note(f"无法清理本批次新建的入箱文件：{path.name}")
        raise


def _persist_chunks(
    cfg: AppConfig, conn: sqlite3.Connection, chunks: Sequence[HarvestChunk], created: list[Path],
    *, conversation_name: str = "",
) -> list[str]:
    """原子写入收割队列并返回已建立全文索引的即时文档 ID。"""
    doc_ids = []
    now = datetime.now(CHINA_TZ)
    for chunk in chunks:
        historical = chunk.kind == "backfill_chunk"
        directory = "backfill" if historical else "pending"
        uid = uuid4().hex[:8]
        agent = slugify_filename(chunk.source_agent or "agent", max_len=16)
        rel_path = f"inbox/{directory}/{now:%Y%m%d-%H%M%S}-harvest-{agent}-{uid}.md"
        path = cfg.memory_repo / rel_path
        meta: dict[str, Any] = {"kind": chunk.kind, "event_time": chunk.event_time}
        if chunk.project_from_path:
            meta["project_from_path"] = True  # 只保存已判定的标记，不保存本地 cwd。
        if chunk.session_id:
            meta["session_id"] = chunk.session_id
        title = '会话收割片段'
        if chunk.source_agent == 'wechat':
            meta['wechat_scope'] = chunk.wechat_scope
            if chunk.people:
                meta['people'] = list(chunk.people)
            if chunk.event_time_estimated:
                meta['event_time_estimated'] = True
            if chunk.conversation_name:
                meta['conversation_name'] = chunk.conversation_name
                title = f'微信会话：{chunk.conversation_name}'
            elif conversation_name:
                # 保留旧版脱敏标题的全文可搜性，含占位符的值不写入会话字段。
                label = clean_wechat_text(conversation_name)
                if '[REDACTED:' in label and len(label) <= 64 and label.isprintable():
                    title = f'微信会话：{label}'
        doc = MemoryDocument(
            id=f"inb_{now:%Y%m%d}_{uid}", rel_path=rel_path, bucket="inbox", title=title,
            body=chunk.text, project=chunk.project, source_agent=chunk.source_agent, extra_meta=meta,
        )
        atomic_write_text(path, serialize_document(doc))
        created.append(path)
        if not historical:
            indexed, digest = parse_markdown_file(path, rel_path, doc.bucket)
            upsert_document(conn, indexed, digest, path.stat().st_mtime_ns)
            doc_ids.append(indexed.id)
    return doc_ids


def _warn_legacy_redaction(cfg: AppConfig) -> None:
    """旧配置可读取，但不能关闭采集脱敏。"""
    if not cfg.harvest.redact_secrets:
        print("警告：忽略 harvest.redact_secrets=false，采集始终强制脱敏。", file=sys.stderr)


def _prepare_chunks(chunks: Iterable[HarvestChunk], *, self_names: Sequence[str] = ()) -> tuple[list[HarvestChunk], Counter[str]]:
    """在持久化前统一脱敏正文及会话元数据。"""
    counts: Counter[str] = Counter()

    def redact(value: str, *, fragment: bool = False) -> str:
        replaced, matches = redact_fragment(value) if fragment else redact_text(value)
        counts.update(matches)
        return replaced

    prepared = []
    for chunk in chunks:
        if not chunk.text.strip():
            continue
        text = redact(chunk.text, fragment=True)
        event_time = chunk.event_time if _event_datetime(chunk.event_time) is not None else ''
        if chunk.source_agent == 'wechat':
            name = safe_label(chunk.conversation_name, kind='conversation')
            project = safe_label(chunk.project, kind='project')
            session = safe_session(chunk.session_id)
            prepared.append(replace(
                chunk, text=clean_wechat_text(text), project=project, session_id=session, event_time=event_time,
                conversation_name=name, people=safe_people(chunk.people, exclude=(name, *self_names)),
                wechat_scope=safe_scope(chunk.wechat_scope) if project and session else 'unknown',
                event_time_estimated=chunk.event_time_estimated is not False or not event_time,
            ))
        else:
            prepared.append(replace(chunk, text=text, project=redact(chunk.project), session_id=redact(chunk.session_id),
                                    source_agent=redact(chunk.source_agent), event_time=event_time,
                                    people=(), conversation_name='', wechat_scope=''))
    return prepared, counts


def write_harvest_chunks(
    cfg: AppConfig, chunks: Iterable[HarvestChunk], conn: sqlite3.Connection | None = None, dry_run: bool = False,
) -> dict[str, Any]:
    """脱敏、落盘并建索引，只返回数量和分类计数，预览不写入。"""
    _warn_legacy_redaction(cfg)
    prepared, counts = _prepare_chunks(chunks, self_names=cfg.harvest.wechat.self_names)
    if prepared and not dry_run:
        connection = open_db(cfg) if conn is None else nullcontext(conn)
        with connection as db, _undo_created() as created, transaction(db):
            _persist_chunks(cfg, db, prepared, created)
    return {"chunks": len(prepared), "written": 0 if dry_run else len(prepared), "redactions": dict(counts)}


@contextmanager
def _preview_db(cfg: AppConfig) -> Iterator[sqlite3.Connection | None]:
    """读取已检查点的只读游标快照，避免创建 WAL 或 SHM 文件。"""
    if not cfg.db_path.is_file():
        yield None
        return
    wal = cfg.db_path.with_name(f"{cfg.db_path.name}-wal")
    if wal.exists() and wal.stat().st_size > 32:
        raise sqlite3.OperationalError("索引有未检查点的 WAL，请在空闲时预览收割。")
    uri = f"{cfg.db_path.resolve().as_uri()}?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        yield conn


def _event_digest(session: str, event_key: str | tuple[int, int], role: str, text: str) -> bytes:
    key = json.dumps((session, event_key, role, text))
    return hashlib.sha256(key.encode("ascii")).digest()


def _unique_turns(
    conn: sqlite3.Connection | None, source: str, path_key: str, batch: HarvestBatch,
    *, dry_run: bool, start_offset: int, excluded: set[int],
) -> Iterator[HarvestTurn]:
    """忽略同一会话重复追加的相同事件，保留不同事件中用户主动重复的文本。"""
    seen: set[bytes] = set()
    preview_has_history = dry_run and conn is not None and conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name = 'harvest_seen_events' AND type = 'table'"
    ).fetchone()
    for ordinal, turn in enumerate(batch.turns):
        if ordinal in excluded:
            continue
        # 无事件 ID 时使用原始读取位置，同一次延期回放仍有稳定的去重键。
        event_key = turn.event_id or (start_offset, ordinal)
        digest = _event_digest(batch.session_id, event_key, turn.role, turn.text)
        if turn._legacy_digest and conn is not None and (not dry_run or preview_has_history):
            if conn.execute(
                "SELECT 1 FROM harvest_seen_events WHERE source_agent=? AND source_file=? AND event_digest=?",
                (source, path_key, turn._legacy_digest),
            ).fetchone():
                continue
        entry = source, path_key, digest
        if not dry_run and conn is not None:
            if not conn.execute("INSERT OR IGNORE INTO harvest_seen_events VALUES (?, ?, ?)", entry).rowcount:
                continue
        else:
            if digest in seen:
                continue
            seen.add(digest)
            if preview_has_history and conn.execute(
                "SELECT 1 FROM harvest_seen_events WHERE source_agent = ? AND source_file = ? AND event_digest = ?", entry,
            ).fetchone():
                continue
        yield turn


def run_harvest(
    cfg: AppConfig, *, dry_run: bool = False, sources: Iterable[HarvestSource] | None = None,
    acquire_lock: bool = True, since_days: int | None = None, backfill_days: int = 14,
) -> dict[str, Any]:
    """共享做梦锁采集；时间窗口外的日志可留待回溯，历史碎片单独排队。"""
    from personal_memory.dream import DreamLock, DreamLockError
    from personal_memory.harvest import DEFAULT_SOURCES

    if backfill_days < 0 or (since_days is not None and since_days < 0):
        raise ValueError("收割天数不能为负数。")
    now = datetime.now(UTC)
    cutoff = now - timedelta(days=backfill_days)
    since = now - timedelta(days=since_days) if since_days is not None else None
    report = dict(status="dry_run" if dry_run else "success", dry_run=dry_run, enabled=cfg.harvest.enabled,
                  files_scanned=0, files_advanced=0, skipped=0, chunks=0, written=0, harvested_count=0,
                  redactions={}, errors=[])
    if dry_run:
        report["preview_chunks"] = []
    if not cfg.harvest.enabled:
        if sources is None or not cfg.harvest.wechat.enabled:
            return report
        sources = tuple(sources)
        if tuple(source.source_agent for source in sources) != ("wechat",):
            return report
        report["enabled"] = True
    _warn_legacy_redaction(cfg)
    with ExitStack() as stack:
        if acquire_lock:
            lock = DreamLock(cfg.memory_repo, purpose="harvest")
            try:
                if dry_run:
                    if lock.is_locked():
                        report["status"] = "locked"
                        return report
                else:
                    # DreamLock 在同一做梦调用上下文借用外层锁，避免重复获取。
                    stack.enter_context(lock)
            except DreamLockError:
                report["status"] = "locked"
                return report
        wechat_doc_ids = _harvest_sources(cfg, DEFAULT_SOURCES if sources is None else sources, report,
                                          dry_run=dry_run, since=since, cutoff=cutoff)
    if wechat_doc_ids and cfg.embedding.enabled:
        from personal_memory.index.embeddings import refresh_after_write

        # 仅刷新微信文档，向量后端故障不影响已提交的入箱和全文索引。
        for doc_id in wechat_doc_ids:
            try:
                refresh_after_write(cfg, doc_id)
            except Exception:
                continue
    report["harvested_count"] = report["chunks"] if dry_run else report["written"]
    return report


def _log_read_error(report: dict[str, Any], source_agent: str, exc: Exception) -> None:
    """仅报告固定来源与异常类别，不输出路径、异常消息或日志内容。"""
    source = source_agent if source_agent in ("antigravity", "claude-code", "claude-cowork", "codex", "wechat") else "custom"
    category = ("PermissionError" if isinstance(exc, PermissionError) else
                "OSError" if isinstance(exc, OSError) else "ParseError")
    report["errors"].append(f"{source}: {category}")


def _harvest_sources(
    cfg: AppConfig, sources: Iterable[HarvestSource], report: dict[str, Any], *, dry_run: bool,
    since: datetime | None, cutoff: datetime,
) -> list[str]:
    """按文件提交索引和游标，仅返回待刷新向量的微信入箱文档 ID。"""
    from personal_memory.harvest.wechat import WeChatSource

    paths = {}
    for source in sources:
        if source.source_agent == "wechat" and not cfg.harvest.wechat.enabled:
            continue
        if isinstance(source, WeChatSource):
            # 适配器在发现阶段保存本轮白名单，独立实例避免并发收割串用配置。
            source = copy(source)
        try:
            for path in source.iter_paths(cfg):
                try:
                    if should_exclude_path(path, cfg.harvest.exclude_path_patterns):
                        report["skipped"] += 1
                        continue
                    paths.setdefault((source.source_agent, _cursor_path(path)), (source, Path(path)))
                except (OSError, ValueError, RuntimeError) as exc:
                    _log_read_error(report, source.source_agent, exc)
        except (OSError, ValueError, RuntimeError) as exc:
            _log_read_error(report, source.source_agent, exc)
    if not paths:
        return []

    wechat_doc_ids: list[str] = []
    counts: Counter[str] = Counter()
    connection = _preview_db(cfg) if dry_run else open_db(cfg)
    with connection as conn:
        if not dry_run:
            conn.execute("""CREATE TABLE IF NOT EXISTS harvest_seen_events (
                source_agent TEXT NOT NULL, source_file TEXT NOT NULL, event_digest BLOB NOT NULL,
                PRIMARY KEY (source_agent, source_file, event_digest)
            ) WITHOUT ROWID""")
        for (agent, path_key), (source, path) in paths.items():
            scope = nullcontext() if dry_run else transaction(conn)
            with _undo_created() as created, scope:
                try:
                    stat = path.stat()
                    cursor = read_cursor(conn, agent, path, file_size=stat.st_size) if conn is not None else HarvestCursor()
                except OSError as exc:
                    _log_read_error(report, agent, exc)
                    continue
                report["files_scanned"] += 1
                if (cursor.last_byte_offset, cursor.last_mtime_ns) == (stat.st_size, stat.st_mtime_ns):
                    # 旧游标没有指纹时，沿用进度并在首次正式运行建立基线。
                    if not dry_run and _stored_prefix(conn, agent, path_key) is None:
                        try:
                            update_cursor(conn, agent, path, cursor)
                        except OSError as exc:
                            _log_read_error(report, agent, exc)
                    continue
                try:
                    batch = source.read_increment(path, cursor)
                except Exception as exc:
                    # 只拦截单文件适配器异常，不掩盖索引或落盘故障。
                    _log_read_error(report, agent, exc)
                    continue
                fallback = datetime.fromtimestamp(stat.st_mtime, UTC)
                excluded = {
                    idx for idx, turn in enumerate(batch.turns)
                    if since is not None and (_event_datetime(turn.timestamp) or fallback) < since
                }
                deferred = bool(excluded) or (since is not None and not batch.turns and fallback < since)
                # 混合日志保留旧游标供回溯；事件指纹防止已收新轮次再次入箱。
                if not dry_run and not deferred:
                    try:
                        update_cursor(conn, agent, path, batch.cursor)
                    except OSError as exc:
                        _log_read_error(report, agent, exc)
                        continue
                turns = _usable_turns(_unique_turns(
                    conn, agent, path_key, batch, dry_run=dry_run,
                    start_offset=cursor.last_byte_offset, excluded=excluded,
                ))
                chars = sum(len(turn.text) for turn in turns)
                user_turns = [turn for turn in turns if turn.role == "user"]
                # 助手回复只作为上下文。短否决须在本次游标推进时入箱，不能等下一轮重读。
                if user_turns and (len(user_turns) >= cfg.harvest.min_user_turns or chars >= cfg.harvest.min_chars
                                   or any(has_decision_signal(turn.text) for turn in user_turns)):
                    project = infer_project_slug(batch.project_hint, cfg.workspace_root, source_agent=agent, cwd=batch.cwd)
                    project_from_path = (is_opaque_claude_project(project, agent)
                                         and bool(PureWindowsPath(batch.project_hint).root))
                    chunks, matches = _prepare_chunks(_timed_chunks(
                        turns, fallback=fallback, cutoff=cutoff, agent=agent, session=batch.session_id,
                        project=project, counts=counts, project_from_path=project_from_path,
                        conversation_name=batch.conversation_name, wechat_scope=batch.wechat_scope,
                    ), self_names=cfg.harvest.wechat.self_names)
                    counts.update(matches)
                    report["chunks"] += len(chunks)
                    if dry_run:
                        for chunk in chunks:
                            preview = asdict(chunk)
                            preview['people'] = list(chunk.people)
                            report['preview_chunks'].append(preview)
                    else:
                        doc_ids = _persist_chunks(cfg, conn, chunks, created, conversation_name=batch.conversation_name)
                        if doc_ids:
                            report["indexed"] = True
                            if agent == "wechat":
                                wechat_doc_ids.extend(doc_ids)
                        report["written"] += len(chunks)
                else:
                    report["skipped"] += 1
                if not deferred and (batch.cursor != cursor or stat.st_size == 0):
                    report["files_advanced"] += 1
    report["redactions"] = dict(counts)
    return wechat_doc_ids
