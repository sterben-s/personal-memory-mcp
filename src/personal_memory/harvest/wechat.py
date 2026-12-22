"""从本地微信导出文件采集白名单会话。"""

from __future__ import annotations

import csv
import json
import os
import re
import stat
import unicodedata
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from html.parser import HTMLParser
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, AbstractSet, Any, Literal, Protocol

from personal_memory.entity_meta import safe_label
from personal_memory.harvest.base import HarvestBatch, HarvestCursor, HarvestTurn, _event_digest, has_decision_signal
from personal_memory.wechat_privacy import _redact_numbers, _valid_bank_card, clean_wechat_text
from personal_memory.models import CHINA_TZ

if TYPE_CHECKING:
    from personal_memory.config import AppConfig, WeChatHarvestConfig

_SUFFIXES = {".json", ".jsonl", ".csv", ".txt", ".md", ".html", ".htm"}
_MOECT_CHUNK = re.compile(r"c[0-9]+\.js", re.IGNORECASE | re.ASCII)
_MOECT_ASSIGNMENT = re.compile(r"\s*window\.__wxChunk\s*=\s*")
_MOECT_SIDECARS = {"index.html", "resource-report.jsonl", "builtin-faces.js"}
_MOECT_GENERIC_TITLES = {"聊天记录", "微信聊天记录", "chat history", "wechat", "moect", "index"}
# 跳过脚本注释和字面字符串；只解码固定声明，不执行脚本。
_MOECT_SCRIPT_TOKEN = re.compile(
    r"//[^\r\n]*|/\*.*?(?:\*/|\Z)|"
    r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|"
    r"(?P<manifest>\bconst\s+manifest\s*=\s*)(?=\{)", re.DOTALL,
)
_SELF_NAMES = {"我", "自己", "me", "self"}
_TALKER_IDS = ("talker_id", "room_id", "group_id", "groupId", "chat_id")
_TALKER_NAMES = ("contact", "talker", "chat_name", "room_name")
_META_NAMES = ("remark", "nick_name", "name", "nickname")
_SENDER = ("sender_name", "NickName", "sender", "from")
_SENDER_FLAG = ("is_sender", "is_send", "IsSender", "isSender", "isSend")
_TIME = ("timestamp", "create_time", "StrTime", "datetime", "time", "createTime")
_MESSAGE_ID = ("msg_id", "id", "seq", "msgId", "localId")
_DATE_PART = r"(?P<year>[0-9]{4})[-/.年](?P<month>[0-9]{1,2})[-/.月](?P<day>[0-9]{1,2})日?"
_DATE = re.compile(_DATE_PART)
_TEXT_TIME = (
    r"[0-9]{4}[-/.年][0-9]{1,2}[-/.月][0-9]{1,2}日?[ T][0-9]{1,2}[:时][0-9]{2}"
    r"(?:(?:[:分][0-9]{2}(?:\.[0-9]+)?秒?)|分)?(?:Z|[+-][0-9]{2}:?[0-9]{2})?"
)
_TIME_FIRST = re.compile(rf"(?:\[({_TEXT_TIME})\]|({_TEXT_TIME}))[ \t]+(.+?)\s*[：:]\s*(.*)", re.IGNORECASE)
_SENDER_FIRST = re.compile(rf"(.+?)[ \t]+({_TEXT_TIME})\s*", re.IGNORECASE)
_PLACEHOLDER = re.compile(r"(?:\s*[\[【](?:图片|动画表情|表情|语音|视频|文件|链接|红包|转账|位置|名片)[\]】])+[。.!！\s]*")
_SYSTEM_NOTICE = re.compile(
    r"(?:[^\n]{0,80}撤回(?:了)?一条消息|[^\n]{0,80}拍了拍[^\n]{0,80})[。.!！\s]*"
)
_GREETINGS = {
    "嗯", "哦", "好", "好的", "收到", "明白", "谢谢", "感谢", "哈哈", "哈哈哈", "1", "ok", "okay",
    "辛苦了", "晚安", "早安", "在吗", "你好", "您好", "嗯嗯", "哦哦", "行", "可以", "没问题",
}


class _Config(Protocol):
    """微信配置所需字段，运行时可直接传入同形对象。"""

    enabled: bool
    export_dir: Path | None
    self_names: list[str]
    work_contacts: list[str]
    personal_contacts: list[str]
    work_project: str
    personal_project: str
    contact_projects: dict[str, str]


def _text(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    return str(value) if type(value) in (int, float) else ""


def _first(record: Mapping, *keys: str) -> object:
    """取首个有效字段，保留零值和布尔值。"""
    for key in keys:
        value = record.get(key.casefold())
        if value is not None and (not isinstance(value, str) or value.strip()):
            return value
    return None


def _aliases(record: Mapping, keys: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for key in keys if (value := _text(record.get(key.casefold())))))


def _keys(names: Iterable[str]) -> set[str]:
    return {name.strip().casefold() for name in names if name.strip()}


@dataclass(frozen=True, slots=True)
class _Contact:
    ids: tuple[str, ...] = ()
    names: tuple[str, ...] = ()

    @classmethod
    def from_row(cls, row: Mapping, *, metadata: bool = False) -> _Contact:
        names = _META_NAMES + _TALKER_NAMES if metadata else _TALKER_NAMES
        return cls(_aliases(row, _TALKER_IDS), _aliases(row, names))

    @property
    def aliases(self) -> tuple[str, ...]:
        return self.ids + self.names

    def identity(self) -> str:
        return self.aliases[0].casefold()

    def display_name(self) -> str:
        return (self.names or self.ids)[0]

    def for_message(self, row: Mapping) -> _Contact | None:
        """若消息明确声明其他会话，不继承文件级白名单身份。"""
        other = self.from_row(row)
        if not other.aliases or not self.aliases:
            return self if self.aliases else other
        matched_id = bool(_keys(self.ids) & _keys(other.ids))
        if self.ids and other.ids and not matched_id:
            return None
        if not matched_id and not (_keys(self.aliases) & _keys(other.aliases)):
            return None
        return _Contact(self.ids or other.ids, self.names + other.names)


@dataclass(slots=True)
class _Message:
    row: Mapping
    contact: _Contact | None = _Contact()
    member_names: Mapping[str, str] = field(default_factory=dict)
    chatlab: bool = False
    path_name: bool = False
    declared_header: _Contact | None = None


def _casefold_fields(row: dict) -> dict:
    return {key.strip().casefold(): value for key, value in row.items() if isinstance(key, str)}


def _json_messages(
    data: object, header: _Message | None = None, *, include_headers: bool = False,
) -> Iterator[_Message]:
    if isinstance(data, list):
        for row in data:
            if isinstance(row, dict):
                yield from _json_messages(row, header, include_headers=include_headers)
        return
    if not isinstance(data, dict):
        return
    row = _casefold_fields(data)
    if isinstance(row.get("messages"), list):
        header = _json_header(row)
        messages = _json_messages(row["messages"], header, include_headers=include_headers)
        first = next(messages, None)
        if first is not None:
            yield first
            yield from messages
        elif include_headers:
            yield header
    elif not _is_json_header(row):
        yield _message(row, header)
    elif include_headers:
        yield _json_header(row)


def _is_json_header(row: Mapping) -> bool:
    return any(isinstance(row.get(key), dict) for key in ("chat_info", "meta", "chatlab")) and not any(
        key in row for key in ("content", "strcontent", "text", "message")
    )


def _json_header(row: Mapping) -> _Message:
    chatlab = isinstance(row.get("chatlab"), dict) or (isinstance(row.get("meta"), dict) and "members" in row)
    info = _first(row, "chat_info", "meta")
    metadata = _casefold_fields(info) if isinstance(info, dict) else row
    contact = _Contact.from_row(metadata, metadata=True)
    member_names = {}
    if isinstance(members := row.get("members"), list):
        for member in members:
            if isinstance(member, dict):
                member = _casefold_fields(member)
                member_id = _text(_first(member, "platformId", "id", "userId"))
                name = _text(_first(member, "groupNickname", "accountName", "name", "nickname"))
                if member_id and name:
                    member_names[member_id.casefold()] = name
    return _Message(row, contact, member_names, chatlab)


def _message(row: Mapping, header: _Message | None = None) -> _Message:
    if header is None:
        return _Message(row, _Contact.from_row(row))
    contact = header.contact.for_message(row) if header.contact is not None else None
    return _Message(row, contact, header.member_names, header.chatlab, declared_header=header.contact)


def _jsonl_messages(text: str, *, include_headers: bool = False) -> Iterator[_Message]:
    header = None
    header_used = False
    for line in text.split("\n"):
        try:
            data = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(data, dict) and _is_json_header(row := _casefold_fields(data)) and "messages" not in row:
            if include_headers and header is not None and not header_used:
                yield header
            header, header_used = _json_header(row), False
        else:
            for message in _json_messages(data, header, include_headers=include_headers):
                header_used |= header is not None and message.declared_header is header.contact
                yield message
    if include_headers and header is not None and not header_used:
        yield header


def _local_timestamp(value: object) -> str:
    raw = _text(value)
    if not raw:
        return ""
    try:
        if re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", raw):
            number = float(raw)
            if abs(number) >= 100_000_000_000:
                number /= 1_000
            return datetime.fromtimestamp(number, CHINA_TZ).isoformat()
        if date := _DATE.match(raw):
            tail = raw[date.end():].lstrip().removeprefix("T")
            tail = tail.replace("时", ":").replace("分", ":").replace("秒", "").rstrip(":")
            tail = re.sub(r"^([0-9]):", r"0\1:", tail)
            raw = f"{date['year']}-{int(date['month']):02d}-{int(date['day']):02d}"
            if tail:
                raw += "T" + tail
        moment = datetime.fromisoformat(raw)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=CHINA_TZ)
        return moment.astimezone(CHINA_TZ).isoformat()
    except (ValueError, OverflowError, OSError):
        return ""


def _text_messages(text: str) -> Iterator[_Message]:
    sender = timestamp = ""
    lines: list[str] = []
    for line in text.splitlines():
        header = re.sub(r"^(?:[-*+] |#{1,6} )", "", line.strip())
        if match := _TIME_FIRST.fullmatch(header):
            bracketed, plain, next_sender, content = match.groups()
            next_time = bracketed or plain
        elif match := _SENDER_FIRST.fullmatch(header):
            next_sender, next_time = match.groups()
            content = ""
        else:
            next_time = ""
        normalized = _local_timestamp(next_time)
        if not normalized:
            if timestamp:
                lines.append(line)
            continue
        if timestamp:
            yield _message({"sender": sender, "timestamp": timestamp, "content": "\n".join(lines)})
        sender = re.sub(r"^(?:\*\*|__)(.*)(?:\*\*|__)$", r"\1", next_sender.strip())
        timestamp = normalized
        lines = [content] if content else []
    if timestamp:
        yield _message({"sender": sender, "timestamp": timestamp, "content": "\n".join(lines)})


_HTML_MESSAGE = {"message", "msg", "message-item", "chat-message", "chat-msg", "chat-item", "message-row", "msg-item"}
_HTML_FIELDS = {
    "sender": {"sender", "sender-name", "message-sender", "msg-sender", "nickname", "author"},
    "timestamp": {"time", "timestamp", "message-time", "msg-time", "datetime"},
    "content": {"content", "message-content", "msg-content", "message-text", "msg-text", "bubble", "text"},
}
_HTML_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
_HTML_BREAK = {"br", "div", "p", "li", "pre"}
_HTML_IGNORED = {"script", "style", "template"}


class _HtmlExport(HTMLParser):
    """逐块提取可见消息文字和结构化字段，忽略引用资源及脚本。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.messages: list[_Message] = []
        self._stack: list[tuple[str, str, _Contact]] = []
        self._record: dict | None = None
        self._parts: dict[str, list[str]] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if any(kind == "ignore" for _, kind, _ in self._stack):
            return
        contact = self._stack[-1][2] if self._stack else _Contact()
        if tag in _HTML_IGNORED:
            self._stack.append((tag, "ignore", contact))
            return
        attributes = dict(attrs)
        values = _casefold_fields({key[5:].replace("-", "_"): value for key, value in attrs if key.startswith("data-")})
        classes = {name.replace("_", "-") for name in (attributes.get("class") or "").lower().split()}
        message = (bool(classes & _HTML_MESSAGE) or "msg_id" in values or "message_id" in values
                   or (bool(_first(values, *_SENDER, *_SENDER_FLAG)) and bool(_first(values, *_TIME))))
        kind = ""
        if self._record is None and message and tag not in _HTML_VOID:
            if "msg_id" not in values and "message_id" in values:
                values["msg_id"] = values["message_id"]
            self._record = values
            self._parts = {}
            kind = "message"
        elif self._record is not None:
            for name, variants in _HTML_FIELDS.items():
                if classes & variants or (tag == "time" and name == "timestamp"):
                    kind = name
                    if kind == "timestamp" and attributes.get("datetime"):
                        self._record.setdefault("timestamp", attributes["datetime"])
                    break
            if tag in _HTML_BREAK:
                self.handle_data("\n")
        elif (declared := _Contact.from_row(values)).aliases:
            contact = declared
        if tag not in _HTML_VOID:
            self._stack.append((tag, kind, contact))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if any(kind == "ignore" for _, kind, _ in self._stack):
            return
        self.handle_starttag(tag, attrs)
        if tag not in _HTML_VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self._stack) - 1, -1, -1):
            element, kind, _ = self._stack[index]
            if element == tag:
                break
            if kind == "ignore":
                return
        else:
            return
        closed = self._stack[index:]
        del self._stack[index:]
        if self._record is None or closed[0][1] == "ignore":
            return
        for _, kind, contact in closed:
            if kind == "message":
                for name in _HTML_FIELDS:
                    text = "".join(self._parts.get(name, ())).strip()
                    if name == "content" and not text:
                        text = "".join(self._parts.get("body", ())).strip()
                    if text:
                        self._record.setdefault(name, text)
                self.messages.append(_Message(self._record, contact.for_message(self._record), declared_header=contact))
                self._record = None
                return
        if tag in _HTML_BREAK:
            self.handle_data("\n")

    def handle_data(self, data: str) -> None:
        if self._record is None:
            return
        for _, kind, _ in reversed(self._stack):
            if kind == "ignore":
                return
            if kind:
                self._parts.setdefault("body" if kind == "message" else kind, []).append(data)
                return


def _moect_manifest(script: str) -> Iterator[_Contact]:
    decoder = json.JSONDecoder()
    for token in _MOECT_SCRIPT_TOKEN.finditer(script):
        if token.lastgroup != "manifest":
            continue
        try:
            data, end = decoder.raw_decode(script, token.end())
        except (ValueError, RecursionError):
            continue
        if not isinstance(data, dict) or data.get("application") != "Moect":
            continue
        if script[end:].lstrip()[:1] not in ("", ";", "}"):
            continue
        session, name = data.get("session"), data.get("name")
        if isinstance(session, str) and session.strip() and isinstance(name, str) and name.strip():
            yield _Contact((session.strip(),), (name.strip(),))


class _MoectIndex(HTMLParser):
    """只读提取标题和内联脚本的 Moect JSON 声明，不加载外部资源。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title: str | None = None
        self.manifests: set[_Contact] = set()
        self._title_parts: list[str] | None = None
        self._inline_script = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title" and self.title is None and self._title_parts is None:
            self._title_parts = []
        elif tag == "script":
            self._inline_script = "src" not in dict(attrs)

    def handle_endtag(self, tag: str) -> None:
        if tag == "title" and self._title_parts is not None:
            self.title = "".join(self._title_parts).strip()
            self._title_parts = None
        elif tag == "script":
            self._inline_script = False

    def handle_data(self, data: str) -> None:
        if self._inline_script:
            self.manifests.update(_moect_manifest(data))
        elif self._title_parts is not None:
            self._title_parts.append(data)


@dataclass(frozen=True, slots=True)
class _MoectPage:
    title: str = ""
    manifest: _Contact | None = None


def _moect_index(directory: Path, root: Path) -> _MoectPage:
    expected = directory / "index.html"
    index = _within_root(expected, root)
    # 不借用其他会话目录的声明或标题。
    if index is not None and index == expected and index.is_file():
        try:
            with index.open(encoding="utf-8-sig") as stream:
                parser = _MoectIndex()
                while block := stream.read(64 * 1024):
                    parser.feed(block)
                parser.close()
            title = parser.title or ""
            if title.casefold() in _MOECT_GENERIC_TITLES:
                title = ""
            manifest = next(iter(parser.manifests)) if len(parser.manifests) == 1 else None
            return _MoectPage(title, manifest)
        except (OSError, ValueError, RecursionError):
            pass
    return _MoectPage()


def _moect_folder_name(directory: Path) -> str:
    return re.sub(r"^[0-9]+\s+", "", directory.name).strip()


def _moect_messages(text: str, directory: Path, page: _MoectPage, *, include_headers: bool) -> Iterator[_Message]:
    prefix = _MOECT_ASSIGNMENT.match(text)
    if prefix is None:
        raise ValueError("微信归档分片缺少固定数据声明。")
    # 只解码 JSON 数组，带额外语句或表达式的分片不会被采集。
    records = json.loads(text[prefix.end():].rstrip().removesuffix(";"))
    if not isinstance(records, list):
        raise ValueError("微信归档分片必须包含消息数组。")
    name = page.title or _moect_folder_name(directory)
    if include_headers and page.manifest and not any(isinstance(item, dict) for item in records):
        yield _Message({}, page.manifest)
    for item in records:
        if not isinstance(item, dict):
            continue
        row = _casefold_fields(item)
        server_id = _text(row.get("server_id"))
        row["msg_id"] = server_id if server_id not in {"", "0"} else row.get("local_id")
        row["timestamp"] = _local_timestamp(row.get("create_time")) or row.get("time_str")
        row["sender_id"] = row.get("sender_wxid")
        session = _text(row.get("session"))
        if page.manifest:
            if session and session.casefold() != page.manifest.identity():
                # 后续冲突预览复用常规头部/行身份分歧分支；收割不得使用该分片。
                row["talker_id"] = session
                yield _Message(row, None, declared_header=page.manifest)
            else:
                yield _Message(row, page.manifest, declared_header=page.manifest)
        else:
            yield _Message(row, _Contact(ids=(session,) if session else (), names=(name,) if name else ()),
                           path_name=not page.title)


def _read_messages(
    data: bytes, path: Path, root: Path, *, include_headers: bool = False, moect_page: _MoectPage | None = None,
) -> Iterable[_Message]:
    suffix = path.suffix.casefold()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        if suffix != ".csv":
            raise
        text = data.decode("gb18030")
    if suffix == ".js":
        return _moect_messages(text, path.parent, moect_page or _moect_index(path.parent, root),
                               include_headers=include_headers)
    if suffix == ".json":
        return _json_messages(json.loads(text), include_headers=include_headers)
    if suffix == ".jsonl":
        return _jsonl_messages(text, include_headers=include_headers)
    if suffix == ".csv":
        return (_message(_casefold_fields(row)) for row in csv.DictReader(StringIO(text, newline=""), strict=True))
    if suffix in {".html", ".htm"}:
        parser = _HtmlExport()
        parser.feed(text)
        parser.close()
        return parser.messages
    return _text_messages(text)


def _is_noise(raw: str) -> bool:
    if not raw or _PLACEHOLDER.fullmatch(raw) or _SYSTEM_NOTICE.fullmatch(raw):
        return True
    if has_decision_signal(raw):
        return False
    compact = "".join(char for char in raw.casefold() if not char.isspace() and unicodedata.category(char)[0] not in "PS")
    return not compact or compact in _GREETINGS


def _to_turn(message: _Message, contact: _Contact, session_id: str, self_names: set[str]) -> HarvestTurn | None:
    row = message.row
    text_types = {"text", "文本", "0" if message.chatlab else "1"}
    for key in ("type", "type_name"):
        value = _first(row, key)
        if value is not None and _text(value).casefold() not in text_types:
            return None
    body = _first(row, "content", "StrContent", "text", "message")
    if not isinstance(body, str):
        return None
    raw = body.replace("\r\n", "\n").replace("\r", "\n").strip()
    if _is_noise(raw):
        return None
    sender = _text(_first(row, *_SENDER))
    sender_id = _text(_first(row, "sender", "sender_id", "senderId", "from"))
    display = message.member_names.get(sender_id.casefold(), sender or sender_id)
    flag = _first(row, *_SENDER_FLAG)
    if flag is None:
        # 已知成员标识存在时，以导出字段和显式配置为准，不从群昵称猜测本人。
        mine = bool(_keys((sender, sender_id)) & self_names)
    else:
        mine = flag is True or (type(flag) is int and flag == 1) or (
            isinstance(flag, str) and flag.strip().casefold() in {"1", "true"}
        )
    role: Literal["user", "assistant"] = "user" if mine else "assistant"
    timestamp = _local_timestamp(_first(row, *_TIME))
    msg_id = _text(_first(row, *_MESSAGE_ID))
    seed = json.dumps([contact.identity(), msg_id], ensure_ascii=True) if msg_id else f"{session_id}|{timestamp}|{role}|{raw}"
    event_id = sha256(seed.encode("utf-8", errors="surrogatepass")).hexdigest()[:24]
    legacy = _redact_numbers(raw)
    text = clean_wechat_text(raw)
    peer_name = ""
    if not mine:
        old_name = " ".join((display or contact.display_name()).splitlines())
        legacy = f"[对方·{_redact_numbers(old_name)}] {legacy}"
        # ChatLab 的 sender 是成员编号。只有成员表或独立显示字段可授予姓名。
        explicit = _first(row, 'sender_name', 'NickName')
        if explicit is None and not message.chatlab:
            explicit = _first(row, 'sender', 'from')
        candidate = message.member_names.get(sender_id.casefold(), explicit)
        ids = _keys(contact.ids + _aliases(row, ('sender_id', 'senderId', 'sender_wxid')))
        if not isinstance(candidate, str) or candidate.strip().casefold() in ids:
            candidate = ''
        peer_name = safe_label(candidate, kind='person')
        if (_keys((peer_name, sender, sender_id)) & self_names or peer_name.casefold() in _keys(contact.names)):
            peer_name = ''
        # 角色文本兼容旧导出的安全会话称呼，但不据此生成参与者。
        label = candidate.strip() or (contact.names[0] if contact.names else '')
        name = clean_wechat_text(label)
        if not (safe_label(label, kind='person') or label.casefold() in _SELF_NAMES
                or ('[REDACTED:' in name and len(name) <= 64 and name.isprintable())):
            name = '对方'
        text = f"[对方·{name}] {text}"
    digest = _event_digest(session_id, event_id, role, legacy) if text != legacy else b''
    return HarvestTurn(role, text, event_id, timestamp, peer_name, digest)


def _hidden(path: Path) -> bool:
    return path.name.startswith(".") or bool(
        getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_HIDDEN
    )


def _export_root(path: Path) -> Path | None:
    """先核验配置目录本身，再解析路径；链接目标不能充当授权根。"""
    root = Path(path)
    try:
        info = root.lstat()
        is_junction = os.name == "nt" and info.st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT
        if not stat.S_ISDIR(info.st_mode) or is_junction:
            return None
        return root.resolve(strict=True)
    except (OSError, RuntimeError):
        return None


def _within_root(path: Path, root: Path) -> Path | None:
    """同时检查候选路径和链接目标，隐藏路径或越界路径直接略过。"""
    try:
        target = path.resolve(strict=True)
        if not target.is_relative_to(root):
            return None
        for candidate in (path, target):
            if not candidate.is_relative_to(root):
                return None
            while candidate != root:
                if _hidden(candidate):
                    return None
                candidate = candidate.parent
        return target
    except (OSError, RuntimeError):
        return None


def _is_moect_chunk(path: Path) -> bool:
    return _MOECT_CHUNK.fullmatch(path.name) is not None


def _is_moect_sidecar(path: Path) -> bool:
    name = path.name.casefold()
    return name in _MOECT_SIDECARS or (name.startswith("forward_") and bool(path.suffix))


def _has_moect_chunks(directory: Path, root: Path) -> bool:
    for path in directory.iterdir():
        if _is_moect_chunk(path):
            target = _within_root(path, root)
            if target is not None and target.parent == directory and _is_moect_chunk(target) and target.is_file():
                return True
    return False


def _discover(root: Path) -> list[Path]:
    found = set()
    moect_dirs = set()
    visited = set()
    pending = [root]
    while pending:
        directory = pending.pop()
        if directory in visited:
            continue
        visited.add(directory)
        for path in directory.iterdir():
            target = _within_root(path, root)
            if target is None:
                continue
            if target.is_dir():
                pending.append(target)
            elif _is_moect_chunk(target) and target.is_file():
                moect_dirs.add(target.parent)
                found.add(target)
            elif target.suffix.casefold() in _SUFFIXES and target.is_file():
                found.add(target)
    return sorted(path for path in found if path.parent not in moect_dirs or not _is_moect_sidecar(path))


def _project(contact: _Contact, config: _Config, work: set[str], personal: set[str]) -> str:
    names = _keys(contact.aliases)
    is_work = bool(names & work)
    if not is_work and not names & personal:
        return ""
    for name in contact.aliases:
        if project := config.contact_projects.get(name):
            return project
    for name, project in config.contact_projects.items():
        if project and name.strip().casefold() in names:
            return project
    return config.work_project if is_work else config.personal_project


def _scope(contact: _Contact, config: _Config, work: set[str], personal: set[str], project: str) -> str:
    """白名单只授予采集资格，来源不唯一或项目容器冲突时不授予工作路由。"""
    aliases = _keys(contact.aliases)
    if aliases & personal:
        return 'unknown' if aliases & work or project == 'wechat-work' else 'personal'
    if len(aliases & work) != 1 or project == config.personal_project or not safe_label(project, kind='project'):
        return 'unknown'
    bindings = {value for key, value in config.contact_projects.items() if key.strip().casefold() in aliases}
    if bindings:
        return 'work_direct' if bindings == {project} and project not in (
            config.work_project, 'wechat-work', 'wechat-personal') else 'unknown'
    return 'work_aggregate' if config.work_project == project == 'wechat-work' else 'unknown'


def _session_id(contact: _Contact) -> str:
    return "wechat-" + sha256(contact.identity().encode("utf-8", errors="surrogatepass")).hexdigest()[:24]


def _fallback_contact(path: Path, whitelist: set[str]) -> _Contact:
    for candidate in (path.stem, path.parent.name):
        if candidate.strip().casefold() in whitelist:
            return _Contact(names=(candidate,))
    return _Contact()


def _identity_observations(
    path: Path, root: Path, whitelist: set[str], *, moect_page: _MoectPage | None = None,
) -> Iterator[tuple[_Contact, _Contact, str]]:
    """依次返回用于计算会话 ID 的身份、可信声明和冲突原因。"""
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        data = stream.read(before.st_size)
        after = os.fstat(stream.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise OSError("微信导出文件正在更新。")

    saw_message = has_metadata = False
    for message in _read_messages(data, path, root, include_headers=True, moect_page=moect_page) if data else ():
        saw_message = True
        contact = message.contact
        if contact == _Contact():
            continue
        has_metadata = True
        header = message.declared_header
        row_contact = _Contact.from_row(message.row) if header else _Contact()
        if contact is None:
            for declared in (header, row_contact):
                if declared and declared.aliases:
                    yield declared, declared, "conflicting_export_identity"
            continue
        declared = _Contact(contact.ids) if message.path_name else contact
        reason = ""
        if header:
            header_ids, row_ids = _keys(header.ids), _keys(row_contact.ids)
            header_names = _keys(header.names) - header_ids
            row_names = _keys(row_contact.names) - (header_ids | row_ids)
            if ((header_ids and row_ids and not row_ids <= header_ids)
                    or (header_names and row_names and not row_names <= header_names)):
                reason = "conflicting_export_identity"
        yield contact, declared, reason
    if saw_message and not has_metadata and (fallback := _fallback_contact(path, whitelist)).aliases:
        yield fallback, _Contact(), ""


@dataclass(slots=True)
class _PreviewIdentity:
    aliases: set[str] = field(default_factory=set)
    alias_groups: set[frozenset[str]] = field(default_factory=set)
    identity_kinds: set[str] = field(default_factory=set)
    name_keys: set[str] = field(default_factory=set)
    conversation_name: str = ""
    sources: set[Path] = field(default_factory=set)
    conflict_reason: str = ""

    def observe(self, declared: _Contact, reason: str, path: Path) -> None:
        ids = _keys(declared.ids)
        names = _keys(declared.names) - ids
        aliases = ids | names
        self.aliases.update(aliases)
        self.alias_groups.add(frozenset(aliases))
        self.identity_kinds.add("id" if ids else ("name" if names else "path"))
        self.sources.add(path)
        if reason or len(ids) > 1:
            self.conflict_reason = "conflicting_export_identity"
        elif names and self.name_keys and names != self.name_keys and not self.conflict_reason:
            self.conflict_reason = "conflicting_conversation_names"
        if names and not self.name_keys:
            self.name_keys = names
            self.conversation_name = next((label for name in declared.names if name.casefold() in names
                                           and (label := safe_label(name, kind="conversation"))), "")


def _preview_route(
    aliases: AbstractSet[str], wcfg: WeChatHarvestConfig, work: set[str], personal: set[str],
    bindings: dict[str, set[str]],
) -> tuple[str, str, str]:
    is_work, is_personal = bool(aliases & work), bool(aliases & personal)
    work_project, personal_project = wcfg.work_project.strip(), wcfg.personal_project.strip()
    matched_bindings = aliases & bindings.keys()
    if is_work and is_personal:
        return "unknown", "", "duplicate_across_lists"
    if matched_bindings:
        if is_personal:
            return "unknown", "", "personal_bound_to_project"
        if not matched_bindings <= work:
            return "unknown", "", "contact_project_not_whitelisted"
        projects = set().union(*(bindings[key] for key in matched_bindings))
        if len(projects) != 1:
            return "unknown", "", "conflicting_contact_projects"
        project = projects.pop()
        if project in {"", "wechat-work", "wechat-personal", work_project, personal_project}:
            return "unknown", "", "contact_project_reserved"
        if not safe_label(project, kind="project"):
            return "unknown", "", "invalid_project"
        return "work_direct", project, ""
    if not (is_work or is_personal):
        return "unknown", "", ""
    project = work_project if is_work else personal_project
    if (work_project == personal_project or (is_work and wcfg.work_project != "wechat-work")
            or (is_personal and project == "wechat-work") or not safe_label(project, kind="project")):
        return "unknown", "", "conflicting_scope_projects"
    return ("work_aggregate" if is_work else "personal"), project, ""


def _bridge_moect_legacy_ids(
    sessions: dict[str, dict[str, Any]], identities: dict[str, _PreviewIdentity],
    claims: dict[str, dict[str, set[Path]]],
) -> None:
    """历史名称散列不能覆盖独立声明，也不能在多个正式会话间共享。"""
    # 先隔离所有撞车 ID，再决定其余桥接，避免遍历顺序影响授权。
    for legacy, owners in sorted(claims.items()):
        if len(owners) == 1 and (legacy not in sessions or legacy in owners):
            continue
        sources = set().union(*owners.values())
        if legacy in identities:
            sources.update(identities[legacy].sources)
        matched = any(not sessions[sid]["unmatched"] for sid in owners.keys() | ({legacy} & sessions.keys()))
        sessions[legacy] = dict(session_id=legacy, scope="unknown", project="", conversation_name="",
                                source_count=len(sources), conflict=True, conflict_reason="legacy_session_id_collision",
                                unmatched=not matched)
    for legacy, owners in sorted(claims.items()):
        if legacy in sessions:
            continue
        canonical, sources = next(iter(owners.items()))
        row = sessions[canonical]
        if not row["conflict"]:
            sessions[legacy] = dict(row, session_id=legacy, canonical_session_id=canonical, source_count=len(sources))


def scan_export_identities(wcfg: WeChatHarvestConfig) -> dict[str, Any]:
    """只读预览会话。安全桥接的历史 ID 额外标注 canonical_session_id。"""
    root = _export_root(wcfg.export_dir) if wcfg.export_dir else None
    if root is None:
        return {"sessions": {}, "conflicts": [], "unmatched_count": 0, "scanned_files": 0}
    work, personal = _keys(wcfg.work_contacts), _keys(wcfg.personal_contacts)
    whitelist = work | personal
    identities: dict[str, _PreviewIdentity] = {}
    pages: dict[Path, _MoectPage] = {}
    legacy_claims: dict[str, dict[str, set[Path]]] = {}
    try:
        paths = _discover(root)
        for path in paths:
            page = None
            if _is_moect_chunk(path):
                if path.parent not in pages:
                    pages[path.parent] = _moect_index(path.parent, root)
                page = pages[path.parent]
            official = _session_id(page.manifest) if page and page.manifest else ""
            for contact, declared, reason in _identity_observations(path, root, whitelist, moect_page=page):
                sid = _session_id(contact)
                if sid not in identities:
                    identities[sid] = _PreviewIdentity()
                identities[sid].observe(declared, reason, path)
            if page and page.manifest and official in identities and path in identities[official].sources:
                # 旧目录名只参与 ID 回查，绝不参与白名单匹配。
                for name in (*page.manifest.names, _moect_folder_name(path.parent)):
                    if name:
                        legacy = _session_id(_Contact(names=(name,)))
                        legacy_claims.setdefault(legacy, {}).setdefault(official, set()).add(path)
    except (OSError, ValueError, csv.Error, RecursionError):
        raise ValueError("无法完整读取微信导出，未生成身份预览。") from None

    bindings: dict[str, set[str]] = {}
    for alias, project in wcfg.contact_projects.items():
        bindings.setdefault(alias.strip().casefold(), set()).add(project.strip())
    owners: dict[str, set[str]] = {}
    for sid, identity in identities.items():
        for alias in identity.aliases:
            owners.setdefault(alias, set()).add(sid)
    sessions = {}
    for sid, identity in sorted(identities.items()):
        scope, project, route_conflict = _preview_route(identity.aliases, wcfg, work, personal, bindings)
        reason = route_conflict or identity.conflict_reason
        if not reason and len(identity.identity_kinds) > 1:
            reason = "conflicting_identity_sources"
        if not reason and identity.identity_kinds == {"name"}:
            # 同一 Moect 归档的多分片属于一个来源；普通导出文件相互独立。
            if len({path.parent if _is_moect_chunk(path) else path for path in identity.sources}) > 1:
                reason = "name_only_multiple_sources"
        if not reason and any(len(owners[alias]) > 1 for alias in identity.aliases):
            reason = "alias_shared_by_sessions"
        if not reason and len(identity.alias_groups) > 1:
            routes = {_preview_route(group, wcfg, work, personal, bindings) for group in identity.alias_groups}
            if sum(group_scope != "unknown" for group_scope, _, _ in routes) > 1:
                reason = "conflicting_session_routes"
        if reason:
            scope, project = "unknown", ""
        sessions[sid] = dict(session_id=sid, scope=scope, project=project,
                             conversation_name="" if reason else identity.conversation_name,
                             source_count=len(identity.sources), conflict=bool(reason), conflict_reason=reason,
                             unmatched=not (identity.aliases & whitelist))
    _bridge_moect_legacy_ids(sessions, identities, legacy_claims)
    conflicts = sorted(sid for sid, row in sessions.items() if row["conflict"])
    return {"sessions": sessions, "conflicts": conflicts,
            "unmatched_count": sum(row["unmatched"] for row in sessions.values()), "scanned_files": len(paths)}


class WeChatSource:
    """仅解析本地导出，整文件重读时由事件标识交给上游去重。"""

    source_agent: str = "wechat"

    def __init__(self, config: _Config | None = None) -> None:
        self._config = config

    def iter_paths(self, cfg: AppConfig) -> Iterable[Path]:
        """使用当前应用配置递归发现导出文件，无白名单时不枚举。"""
        self._config = getattr(cfg.harvest, "wechat", None)
        config = self._config
        if config is None or not config.enabled or not config.export_dir:
            return ()
        if not (_keys(config.work_contacts) or _keys(config.personal_contacts)):
            return ()
        root = _export_root(config.export_dir)
        return _discover(root) if root is not None else ()

    def read_increment(self, path: Path, cursor: HarvestCursor) -> HarvestBatch:
        """解析覆盖式导出快照，游标计数包含因白名单或噪声过滤的消息。"""
        config = self._config
        empty = HarvestBatch("", "", (), cursor)
        if config is None or not config.enabled or not config.export_dir:
            return empty
        root = _export_root(config.export_dir)
        if root is None:
            return empty
        path = _within_root(Path(os.path.abspath(path)), root)
        if path is None or not (_is_moect_chunk(path) or path.suffix.casefold() in _SUFFIXES) or not path.is_file():
            return empty
        if _is_moect_sidecar(path) and _has_moect_chunks(path.parent, root):
            return empty
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            if (before.st_size, before.st_mtime_ns) == (cursor.last_byte_offset, cursor.last_mtime_ns):
                return empty
            work, personal = _keys(config.work_contacts), _keys(config.personal_contacts)
            data = stream.read(before.st_size) if work or personal else b""
            after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise OSError("微信导出文件正在更新，保留原游标以便下次重试。")
        messages = list(_read_messages(data, path, root)) if data else []
        checkpoint = HarvestCursor(before.st_size, len(messages), before.st_mtime_ns)
        if not messages or (_is_moect_chunk(path) and any(message.contact is None for message in messages)):
            return HarvestBatch("", "", (), checkpoint)

        # 仅在整份文件都没有联系人元数据时，允许文件名或直接父目录兜底。
        fallback = _Contact()
        if all(message.contact == _Contact() for message in messages):
            fallback = _fallback_contact(path, work | personal)
        self_names = _keys(config.self_names) if config.self_names else _SELF_NAMES
        session_id = project_hint = conversation_name = ""
        scopes = set()
        turns = []
        for message in messages:
            contact = message.contact
            if contact is None:
                continue
            if not contact.aliases:
                contact = fallback
            project = _project(contact, config, work, personal)
            if not project:
                continue
            current = _session_id(contact)
            # 接口只能返回单一会话及项目。混合白名单导出不可跨项目合并。
            if session_id and (session_id, project_hint) != (current, project):
                return HarvestBatch("", "", (), checkpoint)
            session_id, project_hint = current, project
            declared = _Contact(contact.ids) if message.path_name else message.contact
            scopes.add(_scope(declared, config, work, personal, project) if declared.aliases else 'unknown')
            if not conversation_name and contact.names:
                label = contact.names[0]
                if label.casefold() not in _keys(contact.ids):
                    conversation_name = safe_label(label, kind='conversation')
                    if not conversation_name:
                        # 带占位符的旧式标题仍可全文搜索，绝不以去掉控制符后的新名字建边。
                        masked = clean_wechat_text(label)
                        if '[REDACTED:' in masked and masked.isprintable() and len(masked) <= 64:
                            conversation_name = masked
            if turn := _to_turn(message, contact, session_id, self_names):
                turns.append(turn)
        return HarvestBatch(session_id, project_hint, tuple(turns), checkpoint, conversation_name=conversation_name,
                            wechat_scope=next(iter(scopes)) if len(scopes) == 1 else 'unknown')
