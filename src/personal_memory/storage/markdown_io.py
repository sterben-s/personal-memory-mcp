"""Markdown Frontmatter 解析、序列化与 Windows 原子写盘工具。"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import uuid
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from personal_memory.models import MemoryDocument, now_iso, validate_valid_until


_FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---\n?(.*)\Z", re.DOTALL)
_INVALID_WIN_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_MULTI_SPACE_RE = re.compile(r"\s+")


class _FrontmatterLoader(yaml.SafeLoader):
    """保留非法 YAML 日期字面值，让各元数据字段分别校验。"""

    def construct_timestamp(self, node: yaml.ScalarNode) -> object:
        try:
            return super().construct_yaml_timestamp(node)
        except (ValueError, OverflowError):
            return self.construct_scalar(node)


_FrontmatterLoader.add_constructor("tag:yaml.org,2002:timestamp", _FrontmatterLoader.construct_timestamp)


def normalize_lf(text: str) -> str:
    """将任意换行符规范化为 LF（\\n），并移除开头可能存在的 UTF-8 BOM。"""
    if text.startswith("\ufeff"):
        text = text[1:]
    return text.replace("\r\n", "\n").replace("\r", "\n")


def atomic_write_text(path: Path, text: str) -> bytes:
    """原子替换文件并返回本次写入的 UTF-8 无 BOM、LF 字节。"""
    normalized = normalize_lf(text)
    if normalized and not normalized.endswith("\n"):
        normalized += "\n"
    return atomic_write_bytes(path, normalized.encode("utf-8"))


def atomic_write_bytes(path: Path, data: bytes) -> bytes:
    """原子替换文件，用于落盘正文以及按原始字节回滚。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_path = path.with_name(tmp_name)
    try:
        with tmp_path.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return data


def sha256_text(text: str) -> str:
    """计算规范化 LF 文本的 SHA-256 十六进制摘要。"""
    return hashlib.sha256(normalize_lf(text).encode("utf-8")).hexdigest()


def slugify_filename(text: str, max_len: int | None = 48) -> str:
    """生成 Windows 安全的文件名片段（保留中文、字母、数字与连字符）。"""
    cleaned = _INVALID_WIN_CHARS_RE.sub("-", text.strip())
    cleaned = _MULTI_SPACE_RE.sub("-", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-._ ")
    if not cleaned:
        cleaned = "untitled"
    if max_len is not None and len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("-._ ")
    # 避免 Windows 保留设备名
    reserved = {
        "con", "prn", "aux", "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
    if cleaned.lower() in reserved:
        cleaned = f"doc-{cleaned}"
    return cleaned


def make_summary(body: str, max_chars: int = 280) -> str:
    """从 Markdown 正文提取紧凑纯文本摘要，供检索列表返回。"""
    lines: list[str] = []
    for raw_line in normalize_lf(body).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("```"):
            continue
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^[-*+]\s+", "", line)
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            lines.append(line)
        if sum(len(x) for x in lines) >= max_chars + 40:
            break
    joined = " ".join(lines)
    if len(joined) <= max_chars:
        return joined
    return joined[: max(0, max_chars - 1)].rstrip() + "…"


def serialize_document(doc: MemoryDocument) -> str:
    """将 MemoryDocument 序列化为带 YAML Frontmatter 的 Markdown 字符串。"""
    fm_dict = doc.to_frontmatter()
    # 解析错误标记只存在于内存，不写入静态元数据。
    fm_dict.pop("frontmatter_error", None)
    fm_yaml = yaml.safe_dump(
        fm_dict,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=1000,
    ).strip()
    body = normalize_lf(doc.body).lstrip("\n").rstrip()
    return f"---\n{fm_yaml}\n---\n\n{body}\n"


def parse_markdown_file(path: Path, rel_path: str, bucket: str) -> tuple[MemoryDocument, str]:
    """返回 Markdown 文档与内容哈希，YAML 损坏时保留正文并使用默认元数据。"""
    raw_text = normalize_lf(path.read_text(encoding="utf-8-sig"))
    digest = sha256_text(raw_text)

    meta: dict[str, Any] = {}
    body = raw_text
    match = _FRONTMATTER_RE.match(raw_text)
    if match:
        fm_raw, body_raw = match.group(1), match.group(2)
        try:
            parsed = yaml.load(fm_raw, Loader=_FrontmatterLoader)
        except yaml.YAMLError:
            print(f"警告：{rel_path!r} 的 YAML Frontmatter 无法解析，已使用默认元数据。", file=sys.stderr)
            meta["frontmatter_error"] = True
        else:
            if isinstance(parsed, dict):
                meta = parsed
        body = body_raw.lstrip("\n")

    # 兼容未写 Frontmatter 的纯 Markdown 文件
    default_id = f"doc_{hashlib.sha1(rel_path.encode('utf-8')).hexdigest()[:12]}"
    doc_id = str(meta.get("id") or default_id).strip()
    title = str(meta.get("title") or _infer_title(body, path.stem)).strip()

    default_tier = "hot" if bucket == "core" else ("cold" if bucket == "archive" else "warm")
    tier = str(meta.get("tier") or default_tier).strip().lower()
    if tier not in ("hot", "warm", "cold"):
        tier = default_tier

    default_status = "archived" if bucket == "archive" else "active"
    status = str(meta.get("status") or default_status).strip().lower()
    if status not in ("active", "superseded", "archived"):
        status = default_status

    pinned = bool(meta.get("pinned", bucket == "core"))
    try:
        salience = float(meta.get("salience", 0.9 if bucket == "core" else 0.6))
    except (TypeError, ValueError):
        salience = 0.6
    salience = max(0.1, min(1.0, salience))

    tags_raw = meta.get("tags") or []
    if isinstance(tags_raw, str):
        tags = [t.strip() for t in tags_raw.split(",") if t.strip()]
    elif isinstance(tags_raw, list):
        tags = [str(t).strip() for t in tags_raw if str(t).strip()]
    else:
        tags = []

    sup_raw = meta.get("supersedes") or []
    supersedes = [str(s).strip() for s in sup_raw] if isinstance(sup_raw, list) else []
    related_raw = meta.get("related_ids")
    related_ids = [item.strip() for item in related_raw if isinstance(item, str) and item.strip()] if isinstance(related_raw, list) else []
    deadline = meta.get("valid_until", "")
    if isinstance(deadline, date):
        deadline = deadline.isoformat()
    try:
        valid_until = validate_valid_until(deadline)
    except ValueError:
        valid_until = ""

    stat_ts = now_iso()
    created_at = str(meta.get("created_at") or stat_ts)
    updated_at = str(meta.get("updated_at") or created_at)
    project = str(meta.get("project") or "").strip()
    source_agent = str(meta.get("source_agent") or "manual").strip()

    known_keys = {
        "id", "title", "tier", "status", "pinned", "salience", "project",
        "source_agent", "created_at", "updated_at", "tags", "supersedes",
        "hit_count", "last_accessed", "last_score", "valid_until", "related_ids",
    }
    extra_meta = {k: v for k, v in meta.items() if k not in known_keys}

    doc = MemoryDocument(
        id=doc_id,
        rel_path=rel_path,
        bucket=bucket,
        title=title,
        body=body.rstrip(),
        tier=tier,
        status=status,
        pinned=pinned,
        salience=salience,
        project=project,
        source_agent=source_agent,
        tags=tags,
        supersedes=supersedes,
        created_at=created_at,
        updated_at=updated_at,
        extra_meta=extra_meta,
        valid_until=valid_until,
        related_ids=related_ids,
    )
    # 文档链接仍兼容旧列表的过滤规则，实体渠道必须校验过滤前的原值。
    invalid = set()
    for key in ("id", "project", "source_agent", "title"):
        if key not in meta:
            continue
        raw = meta[key]
        if (not isinstance(raw, str) or any(not c.isprintable() and c != "　" for c in raw)
                or (key in ("id", "source_agent") and (not raw or raw != raw.strip()))):
            invalid.add(key)
    for key in ("related_ids", "supersedes"):
        raw = meta.get(key, [])
        if not isinstance(raw, list) or any(not isinstance(v, str) or not v or v != v.strip() for v in raw):
            invalid.add(key)
    doc._invalid_entity_fields = frozenset(invalid)
    return doc, digest


def _infer_title(body: str, fallback: str) -> str:
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("# "):
            return s[2:].strip()
    return fallback
