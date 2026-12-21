"""核心领域数据模型定义。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any


CHINA_TZ = timezone(timedelta(hours=8))

VALID_BUCKETS = ("core", "projects", "episodic", "daily", "inbox", "archive")
VALID_TIERS = ("hot", "warm", "cold")
VALID_STATUSES = ("active", "superseded", "archived")
PROJECT_SLUG_PREFIX_LEN = 48


def normalize_project_name(value: str) -> str:
    """项目身份仅去除首尾空白，不折叠内部空白、大小写或文件名字符。"""
    return value.strip()


def now_iso() -> str:
    """返回带 +08:00 时区的 ISO 8601 时间戳（精确到秒）。"""
    return datetime.now(CHINA_TZ).replace(microsecond=0).isoformat()


_DATE_PATTERN = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
_DATE_RE = re.compile(_DATE_PATTERN)
_TIMESTAMP_RE = re.compile(
    _DATE_PATTERN + r"[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,6})?)?(?:Z|[+-][0-9]{2}:[0-9]{2})?"
)


def _parse_valid_until(value: str, *, date_only: bool = False) -> date | datetime | None:
    if value == "":
        return None
    if isinstance(value, str) and _DATE_RE.fullmatch(value):
        return date.fromisoformat(value)
    if isinstance(value, str) and not date_only and _TIMESTAMP_RE.fullmatch(value):
        # 先校验偏移量的分，避免 fromisoformat 将越界值进位。
        if value[-6:-5] in ("+", "-") and int(value[-2:]) >= 60:
            raise ValueError("valid_until 的时区偏移量无效。")
        return datetime.fromisoformat(value)
    raise ValueError("valid_until 必须为空字符串、YYYY-MM-DD 或 ISO 时间戳。")


def validate_valid_until(value: str, *, date_only: bool = False) -> str:
    """校验有效期格式和日历日期，保留原始精度。"""
    _parse_valid_until(value, date_only=date_only)
    return value


def is_expired(valid_until: str, now: datetime | None = None) -> bool:
    """日期含当天，未带时区的时间戳采用项目的北京时间。"""
    if not valid_until:
        return False
    current = now or datetime.now(CHINA_TZ)
    current = current.replace(tzinfo=CHINA_TZ) if current.tzinfo is None else current.astimezone(CHINA_TZ)
    try:
        deadline = _parse_valid_until(valid_until)
    except ValueError:
        return False
    if isinstance(deadline, datetime):
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=CHINA_TZ)
        return deadline < current
    return deadline is not None and deadline < current.date()


@dataclass(frozen=True, slots=True)
class EntityMeta:
    """静态扩展字段的只读安全视图，空值不代表已经核实。"""

    people: tuple[str, ...] = ()
    conversation_name: str = ""
    session_id: str = ""
    source_projects: tuple[str, ...] = ()
    wechat_scope: str = ""
    route_card_id: str = ""
    event_time: str = ""
    event_time_estimated: bool = False
    historical: bool = False


@dataclass(slots=True)
class MemoryDocument:
    """一条落盘的 Markdown 记忆文档（仅静态属性，不含高频统计字段）。"""

    id: str
    rel_path: str
    bucket: str
    title: str
    body: str
    tier: str = "warm"
    status: str = "active"
    pinned: bool = False
    salience: float = 0.6
    project: str = ""
    source_agent: str = "manual"
    tags: list[str] = field(default_factory=list)
    supersedes: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)
    extra_meta: dict[str, Any] = field(default_factory=dict)
    valid_until: str = ""
    related_ids: list[str] = field(default_factory=list)
    # 保留解析时被旧字段兼容逻辑消去的异常，仅供派生校验，不进 YAML。
    _invalid_entity_fields: frozenset[str] = field(default_factory=frozenset, init=False, repr=False, compare=False)

    def to_frontmatter(self) -> dict[str, Any]:
        """导出为有序 YAML Frontmatter 字典（不含高频统计字段）。"""
        meta: dict[str, Any] = {
            "id": self.id,
            "title": self.title,
            "tier": self.tier,
            "status": self.status,
            "pinned": bool(self.pinned),
            "salience": round(float(self.salience), 3),
            "project": self.project,
            "source_agent": self.source_agent,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "tags": list(self.tags),
            "supersedes": list(self.supersedes),
        }
        if self.valid_until:
            meta["valid_until"] = validate_valid_until(self.valid_until)
        if self.related_ids:
            meta["related_ids"] = list(self.related_ids)
        for key, value in self.extra_meta.items():
            # 严禁将高频动态统计回写进 Frontmatter
            if key not in meta and key not in ("hit_count", "last_accessed", "last_score"):
                meta[key] = value
        return meta


@dataclass(slots=True)
class SearchHit:
    """检索命中条目。"""

    id: str
    rel_path: str
    bucket: str
    title: str
    tier: str
    status: str
    project: str
    salience: float
    score: float
    snippet: str
    hit_count: int = 0
    tags: list[str] = field(default_factory=list)
    valid_until: str = ""
    is_expired: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "rel_path": self.rel_path,
            "bucket": self.bucket,
            "title": self.title,
            "tier": self.tier,
            "project": self.project,
            "salience": round(self.salience, 3),
            "score": round(self.score, 5),
            "hit_count": self.hit_count,
            "tags": self.tags,
            "snippet": self.snippet,
            "valid_until": self.valid_until,
            "is_expired": self.is_expired,
        }
