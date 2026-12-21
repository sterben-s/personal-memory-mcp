"""从 Markdown 的原始扩展元数据构造只读实体视图，不推断正文身份。"""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime

from personal_memory.models import CHINA_TZ, EntityMeta, MemoryDocument, validate_valid_until
from personal_memory.wechat_privacy import clean_wechat_text


_SESSION = re.compile(r"wechat-[0-9a-f]{24}")
_SCOPES = ("work_aggregate", "work_direct", "personal", "unknown")
_ROLES = {"我", "本人", "自己", "用户", "助手", "系统", "对方", "未知", "群成员", "管理员", "群主", "微信用户",
          "me", "self", "user", "assistant", "system", "unknown", "null", "none", "bot"}
_UNSAFE = re.compile(r"[/\\]|\[|\]|【|】|<|>|(?:用户(?:\(分片\))?|助手|系统|对方|user|assistant|system)\s*:", re.I)
_ACCOUNT = re.compile(r"[0-9\s+_.-]+|[a-z][a-z0-9]*[_-][a-z0-9_.-]+|[a-z]+[0-9]{3,}|[0-9a-f]{16,}", re.I | re.ASCII)


def safe_label(value: object, *, kind: str) -> str:
    """按身份原值验收，项目不沿用文件名长度限制，也不对不安全值截短。"""
    if not isinstance(value, str) or not value or any(unicodedata.category(c) in ('Cc', 'Cf', 'Cs', 'Zl', 'Zp') for c in value):
        return ""
    label = value.strip()
    if not label or (kind == 'id' and label != value):
        return ""
    check = unicodedata.normalize('NFKC', label)
    if _UNSAFE.search(check) or clean_wechat_text(label) != label:
        return ""
    if kind in ('person', 'people', 'conversation', 'conversation_name'):
        if len(label) > (32 if kind in ('person', 'people') else 64):
            return ""
        if check.casefold() in _ROLES or '@' in check or check.isnumeric() or _ACCOUNT.fullmatch(check):
            return ""
    elif kind == 'id' and (len(label) > 256 or any(c.isspace() for c in label)):
        return ""
    return label


def safe_people(values: object, *, exclude: tuple[str, ...] = ()) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)):
        return ()
    names = []
    excluded = {key.strip().casefold() for key in exclude}
    for value in values:
        name = safe_label(value, kind='person')
        if name and name not in names and name.casefold() not in excluded:
            names.append(name)
            if len(names) == 8:
                break
    return tuple(names)


def safe_session(value: object) -> str:
    return value if isinstance(value, str) and _SESSION.fullmatch(value) else ''


def safe_scope(value: object) -> str:
    return value if value in _SCOPES else 'unknown'


def is_wechat_context(doc: MemoryDocument) -> bool:
    """旧容器名只用于隔离，不能单凭它获得工作渠道资格。"""
    meta = doc.extra_meta
    session = meta.get('session_id')
    sources = meta.get('source_projects')
    containers = ('wechat-work', 'wechat-personal')
    # 空归属月梦可拥有多个来源。业务项目上单独残留微信来源时只能作未核验线索。
    wechat_source = bool(doc.project) and (sources in containers or (
        isinstance(sources, list) and any(value in containers for value in sources)))
    return (doc.source_agent == 'wechat' or doc.project in containers or wechat_source
            or any(k in meta for k in ('wechat_scope', 'wechat_contact', 'route_card_id', 'conversation_name'))
            or (isinstance(session, str) and session.startswith('wechat-')) or meta.get('wechat_context') is True)


def _event_time(raw: object) -> str:
    try:
        if isinstance(raw, datetime):
            stamp = raw
        elif isinstance(raw, str) and len(raw) > 10:
            stamp = datetime.fromisoformat(validate_valid_until(raw))
        else:
            return ''
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=CHINA_TZ)
        return stamp.astimezone(CHINA_TZ).isoformat()
    except (ValueError, OverflowError, OSError):
        return ''


def read_entity_meta(doc: MemoryDocument) -> EntityMeta:
    """旧联系人和入箱标题仅可回退为会话标签，不能产生人员关系。"""
    meta = doc.extra_meta
    if meta.get('frontmatter_error'):
        return EntityMeta()
    name = safe_label(meta.get('conversation_name'), kind='conversation') or safe_label(
        meta.get('wechat_contact'), kind='conversation')
    if (not name and doc.bucket == 'inbox' and doc.source_agent == 'wechat'
            and 'title' not in doc._invalid_entity_fields and doc.title.startswith('微信会话：')):
        name = safe_label(doc.title.removeprefix('微信会话：'), kind='conversation')
    raw = meta.get('source_projects')
    sources = ()
    if isinstance(raw, list) and all(isinstance(item, str) and item.strip() for item in raw):
        sources = tuple(dict.fromkeys(key for item in raw if (key := safe_label(item, kind='project'))))
    people = meta.get('people')
    return EntityMeta(
        people=safe_people(people) if isinstance(people, list) else (), conversation_name=name,
        session_id=safe_session(meta.get('session_id')), source_projects=sources,
        wechat_scope=safe_scope(meta.get('wechat_scope')) if is_wechat_context(doc) else '',
        route_card_id=safe_label(meta.get('route_card_id'), kind='id'), event_time=_event_time(meta.get('event_time')),
        event_time_estimated=meta.get('event_time_estimated', False) is not False,
        historical=meta.get('source_kind') == 'backfill' or meta.get('kind') == 'backfill_chunk',
    )
