"""Read-only review of historical daily dream cards at the old cutoff."""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import Any

import yaml

from personal_memory.harvest.base import is_opaque_claude_project, iter_harvest_user_turns
from personal_memory.harvest.redactor import redact_text
from personal_memory.models import CHINA_TZ, is_expired, normalize_project_name
from personal_memory.storage.repo import iter_markdown_stats


_PRIORITY_TERMS = (
    "用户", "要求", "强调", "否决", "拍板", "决定", "提醒", "理由", "依据", "纠正",
    "不建议", "未确认", "待确认", "未授权", "未验证",
)
_SENTENCE_END = frozenset("。！？!?．.…｡")
_CLOSERS = " \t\n\"'”’」』）)】]》〉〕}*_`"
_FRONTMATTER = re.compile(r"\A---\n(.*?)\n---(?:\n|\Z)", re.DOTALL)
_ID = re.compile(r"[A-Za-z0-9_-]{1,96}")
_GENERATED_ID = re.compile(r"(?:mem_\d{8}_[a-f0-9]{6}|inb_\d{8}_[a-f0-9]{8})", re.ASCII)
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_REDACTION_MARKER = re.compile(r"\[REDACTED:[A-Z_]*\]?")
_ANCHOR_CHARS = 18
_CLUE_CHARS = 10
_CLUE_WORDS = re.compile(r"[^\W_]+")
_HAN = re.compile(r"[㐀-䶿一-鿿\U00020000-\U000323af]")
_CLUE_NOISE = re.compile(
    r"\[[^\]\n]{0,120}\]|【[^】\n]{0,120}】|<[^>\n]{0,120}>|\{[^}\n]{0,120}\}"
    r"|(?:请)?(?:根据|结合|按照)(?:实际|具体)(?:情况|需求)(?:进行)?(?:处理|调整|安排|执行)?"
    r"|(?:具体内容|最终结果|实际情况)以[^，。；、！？\s]{1,16}为准"
    r"|用户(?:明确)?(?:要求|强调|指出|提出)(?:后续|进一步|继续)?"
    r"|(?:后续|下一步)(?:需要|将|要)?(?:进一步)?(?:确认|核实|沟通|安排|处理|跟进|推进|完善)"
    r"|(?:待确认|待补充|待核实|占位符|此处填写|此处省略|示例文本|示例内容|暂无内容)"
)
_MANUAL_NOTICE = "只供人工核对，不可据此自动补写"
_SENSITIVE = re.compile(
    r"(?i:[a-z][a-z0-9+.-]*://|www\.)[^\s，。；、！？<>\"']+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"
    r"|[A-Za-z]:[\\/][^，。；、！？\n<>\"']+|\\\\[^\s，。；、！？]+|(?<!\w)/(?:[^\s/]+/)+[^\s，。；、！？]*"
    r"|\+?\d(?:[ .()-]?\d){5,}|[A-Za-z0-9_+/=-]{16,}"
    r"|(?i:密码|口令|密钥|令牌|手机号|身份证(?:号)?|住址|password|passwd|pwd|secret|api[_ -]?key|access[_ -]?token)"
    r"\s*[：:=]\s*[^\s，。；、！？]+",
)

_REASON_TEXT = {
    "comparison_not_requested": "待核 · 尚未比对原片",
    "duplicate_card_id": "待核 · 候选卡 ID 重复",
    "invalid_source_ids": "待核 · 来源 ID 格式无效",
    "source_missing": "待核 · 声明的已处理原片缺失",
    "duplicate_source_id": "待核 · 已处理原片 ID 重复",
    "source_project_conflict": "待核 · 声明原片与卡片项目归属冲突",
    "source_scan_incomplete": "待核 · 部分已处理原片无法读取或解析",
    "no_explicit_user_line": "待核 · 声明原片没有可用的明确用户行",
    "no_reliable_overlap": "待核 · 未找到足够具体的用户行断点重合",
    "ambiguous_overlap": "待核 · 多处重合，无法定位唯一断点",
    "no_continuation": "待核 · 重合处之后没有可复核的文字",
    "unique_user_overlap": "有候选证据 · 用户行与卡尾精确重合，且断点后还有文字",
}


class _PreviewLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError("元数据键重复")
        return mapping


@dataclass
class _Hit:
    source_id: str
    line_number: int
    text: str
    end: int


@dataclass
class _Clue:
    line_number: int
    snippet: str | None


@dataclass
class _Candidate:
    card_id: str
    project: str
    anchor: str
    source_ids: tuple[str, ...] | None
    row: dict[str, Any]
    legacy_body: str
    hits: list[_Hit] = field(default_factory=list)
    uncertain_overlap: bool = False
    clues: dict[str, list[_Clue]] = field(default_factory=dict)


def _is_plain(info: os.stat_result) -> bool:
    return not (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _directory(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISDIR(info.st_mode) and _is_plain(info)


def _documents(directory: Path) -> Iterator[tuple[Path, dict, str, int] | None]:
    """Read each Markdown file once. None accounts for an unreadable entry."""
    try:
        for path, _ in iter_markdown_stats(directory):
            if path.name.startswith("."):
                continue
            try:
                # Windows DirEntry.stat does not populate inode or link count.
                before = path.lstat()
                if not stat.S_ISREG(before.st_mode) or not _is_plain(before) or before.st_nlink != 1:
                    continue
                with path.open("r", encoding="utf-8-sig") as stream:
                    opened = os.fstat(stream.fileno())
                    if (not os.path.samestat(before, opened) or opened.st_nlink != 1
                            or path.parent.resolve() != path.parent):
                        yield None
                        continue
                    raw = stream.read()
                header = _FRONTMATTER.match(raw)
                if not header:
                    if raw.startswith("---\n"):
                        yield None
                    continue
                metadata = yaml.load(header[1], Loader=_PreviewLoader)
                if not isinstance(metadata, dict):
                    yield None
                    continue
                yield path, metadata, raw[header.end():], raw.count("\n", 0, header.end()) + 1
            except (OSError, ValueError, OverflowError, RecursionError, yaml.YAMLError):
                yield None
    except (OSError, RuntimeError):
        yield None


def _label(value: str, prefix: str) -> str:
    """Display generated IDs directly and keep legacy metadata out of output."""
    return value if _GENERATED_ID.fullmatch(value) else f"{prefix}-{hashlib.sha256(value.encode()).hexdigest()[:16]}"


def _source_ids(metadata: dict) -> tuple[str, ...] | None:
    ids = metadata.get("source_ids", [])
    if not isinstance(ids, list) or any(not isinstance(item, str) or not _ID.fullmatch(item) for item in ids):
        return None
    return tuple(dict.fromkeys(ids))


def _candidate(card_id: str, metadata: dict, body: str, now: datetime) -> _Candidate | None:
    if (metadata.get("source_agent") != "dream" or metadata.get("status", "active") != "active"
            or is_expired(str(metadata.get("valid_until") or ""), now)):
        return None
    tail = body[-40:]
    if len(body) not in (399, 400) or tail.rstrip(_CLOSERS)[-1:] in _SENTENCE_END:
        return None
    terms = [term for term in _PRIORITY_TERMS if term in tail]
    if re.search(r"\bWhy\b", tail, re.IGNORECASE | re.ASCII):
        terms.append("Why")
    anchor = tail[-_ANCHOR_CHARS:]
    letters = [char.casefold() for char in anchor if char.isalnum()]
    if (len(letters) < 14 or len(set(letters)) < 8
            or any(marker.end() > len(body) - len(anchor) for marker in _REDACTION_MARKER.finditer(body))):
        anchor = ""
    ids = _source_ids(metadata)
    return _Candidate(card_id, normalize_project_name(str(metadata.get("project") or "")), anchor, ids, {
        "card_id": card_id, "body_chars": len(body), "priority_terms": terms,
        "source_id_count": len(ids or ()), "status": "pending_review", "reason": "comparison_not_requested",
    }, legacy_body=body if ids == () else "")


def _user_lines(body: str, first_line: int) -> Iterator[tuple[int, str, bool]]:
    """Match on the header line of each user turn, skipping code fence openers."""
    for number, turn, trusted in iter_harvest_user_turns(body, first_line):
        text = turn.partition("\n")[0].strip()
        if text and not _FENCE.match(text):
            yield number, text, trusted


def _anchor_ends(text: str) -> Iterator[int]:
    """Only scan exact-match windows wholly outside redaction markers."""
    start = 0
    for marker in _REDACTION_MARKER.finditer(text):
        yield from range(start + _ANCHOR_CHARS, marker.start() + 1)
        start = marker.end()
    yield from range(start + _ANCHOR_CHARS, len(text) + 1)


def _has_continuation(text: str, end: int) -> bool:
    return any(char.isalnum() for char in _REDACTION_MARKER.sub("", text[end:]))


def _clue_windows(text: str) -> Iterator[tuple[int, str]]:
    """Keep offsets while excluding placeholders, boilerplate and punctuation."""
    filtered = _CLUE_NOISE.sub(lambda match: " " * len(match[0]), text)
    for run in _CLUE_WORDS.finditer(filtered):
        for start in range(run.start(), run.end() - _CLUE_CHARS + 1):
            yield start, text[start:start + _CLUE_CHARS]


def _add_clue(card: _Candidate, source_id: str, number: int, text: str, start: int, phrase: str, *, show: bool) -> None:
    locations = card.clues.setdefault(source_id, [])
    if len(locations) == 2 or (locations and locations[-1].line_number == number):
        return
    snippet = None
    if show:
        # A repeated phrase on one line cannot identify the excerpt's position.
        repeated = text.find(phrase) != start or text.find(phrase, start + 1) >= 0
        snippet = "[请核对原片中重复出现的短语]" if repeated else _snippet(text, phrase)
    locations.append(_Clue(number, snippet))


def _collect_hits(
    repo: Path, candidates: list[_Candidate], *, show: str | None,
) -> tuple[Counter, dict[str, tuple[str, bool]], int]:
    by_anchor: dict[str, list[_Candidate]] = defaultdict(list)
    by_phrase: dict[str, list[_Candidate]] = defaultdict(list)
    claimed = {source_id for card in candidates for source_id in card.source_ids or ()}
    legacy = any(card.source_ids == () and card.anchor for card in candidates)
    counts: Counter = Counter()
    source_info: dict[str, tuple[str, bool]] = {}
    unreadable = 0
    inbox = repo / "inbox"
    processed = inbox / "processed"
    if not _directory(inbox) or not _directory(processed):
        return counts, source_info, unreadable
    for card in candidates:
        if card.anchor:
            by_anchor[card.anchor].append(card)
        phrases = {phrase for _, phrase in _clue_windows(card.legacy_body)
                   if len(set(phrase)) >= 6 and len(_HAN.findall(phrase)) >= 7}
        for phrase in phrases:
            by_phrase[phrase].append(card)
    for document in _documents(processed):
        if document is None:
            unreadable += 1
            continue
        _, metadata, body, first_line = document
        source_id = metadata.get("id")
        if not isinstance(source_id, str) or not _ID.fullmatch(source_id):
            continue
        if source_id not in claimed and not (legacy or by_phrase):
            continue
        counts[source_id] += 1
        project = normalize_project_name(str(metadata.get("project") or ""))
        opaque_project = (metadata.get("project_from_path") is not True
                          and is_opaque_claude_project(project, metadata.get("source_agent", "")))
        if opaque_project:
            project = ""
        has_user = False
        if metadata.get("kind") in ("harvest_chunk", "backfill_chunk"):
            for number, text, trusted in _user_lines(body, first_line):
                has_user = True
                for end in _anchor_ends(text):
                    start = end - _ANCHOR_CHARS
                    anchor = text[start:end]
                    for card in by_anchor.get(anchor, ()):
                        if card.source_ids and source_id not in card.source_ids:
                            continue
                        if card.project and project and card.project != project:
                            continue
                        if opaque_project or not trusted:
                            if _has_continuation(text, end):
                                card.uncertain_overlap = True
                                _add_clue(card, source_id, number, text, start, anchor, show=show == card.card_id)
                        elif len(card.hits) < 2:
                            card.hits.append(_Hit(source_id, number, text, end))
                if by_phrase:
                    for start, phrase in _clue_windows(text):
                        for card in by_phrase.get(phrase, ()):
                            if not card.project or not project or card.project == project:
                                _add_clue(card, source_id, number, text, start, phrase, show=show == card.card_id)
        if source_id in claimed:
            source_info[source_id] = project, has_user
    return counts, source_info, unreadable


def _snippet(text: str, anchor: str) -> str:
    # Redact the entire line before slicing so a cutoff cannot expose half a token.
    text = _SENSITIVE.sub("[已脱敏]", redact_text(text)[0])
    text = "".join(char for char in text if char.isprintable())
    start = text.find(anchor)
    return "[重合处已脱敏]" if start < 0 else text[start:start + 60]


def _review(card: _Candidate, counts: Counter, source_info: dict, unreadable: int, *, show: bool) -> None:
    row = card.row
    ids = card.source_ids
    row["method"] = "source_ids" if ids else "specific_overlap"
    if unreadable:
        reason = "source_scan_incomplete"
    elif any(counts[source_id] > 1 for source_id in ids or ()):
        reason = "duplicate_source_id"
    elif any(not counts[source_id] for source_id in ids or ()):
        reason = "source_missing"
    elif ids and card.project and any(project and project != card.project for project, _ in (source_info[i] for i in ids)):
        reason = "source_project_conflict"
    elif ids and not any(source_info[i][1] for i in ids):
        reason = "no_explicit_user_line"
    elif any(counts[hit.source_id] > 1 for hit in card.hits):
        reason = "duplicate_source_id"
    elif len(card.hits) > 1 or (card.hits and card.uncertain_overlap):
        reason = "ambiguous_overlap"
        if card.uncertain_overlap:
            for hit in card.hits:
                _add_clue(card, hit.source_id, hit.line_number, hit.text, hit.end - _ANCHOR_CHARS,
                          card.anchor, show=show)
    elif not card.hits:
        reason = "no_reliable_overlap"
    else:
        hit = card.hits[0]
        if not _has_continuation(hit.text, hit.end):
            reason = "no_continuation"
        else:
            reason = "unique_user_overlap"
            row.update(status="evidence_found", source={
                "id": _label(hit.source_id, "fragment"), "line": hit.line_number, "overlap_chars": _ANCHOR_CHARS,
            }, suggestion="复核该用户行断点后的文字，确认归属和语义后再人工决定是否补充。")
            if show:
                row["snippet"] = _snippet(hit.text, hit.text[hit.end - _ANCHOR_CHARS:hit.end])
    row["reason"] = reason


def _review_clues(card: _Candidate, counts: Counter) -> None:
    if card.row["reason"] not in {"no_reliable_overlap", "ambiguous_overlap", "no_continuation"}:
        return
    locations = (
        (source_id, clue) for source_id, clues in sorted(card.clues.items()) if counts[source_id] == 1
        for clue in clues
    )
    clues = []
    for source_id, clue in islice(locations, 2):
        entry = {"id": _label(source_id, "fragment"), "line": clue.line_number}
        if clue.snippet:
            entry["snippet"] = clue.snippet
        clues.append(entry)
    if clues:
        card.row["manual_review"] = {"notice": _MANUAL_NOTICE, "ambiguous": len(clues) > 1, "clues": clues}


def build_repair_preview(repo: Path, *, compare: bool = False, show: str | None = None) -> dict:
    """Return metadata and optional evidence without loading application config."""
    root = Path(os.path.abspath(repo))
    if root.drive.startswith("\\\\") or not all(_directory(part) for part in (*reversed(root.parents), root)):
        raise ValueError("数据仓须为本地目录，路径不可经过链接。")
    candidates: list[_Candidate] = []
    identities: Counter[str] = Counter()
    unreadable_cards = 0
    now = datetime.now(CHINA_TZ)
    if _directory(root / "episodic"):
        for document in _documents(root / "episodic"):
            if document is None:
                unreadable_cards += 1
                continue
            path, metadata, body, _ = document
            card_id = _label(str(metadata.get("id") or path.relative_to(root).as_posix()), "card")
            identities[card_id] += 1
            if card := _candidate(card_id, metadata, body.lstrip("\n").rstrip(), now):
                candidates.append(card)
    candidates.sort(key=lambda card: (not card.row["priority_terms"], card.card_id))
    if show is not None and (identities[show] != 1 or not any(card.card_id == show for card in candidates)):
        raise ValueError("未找到唯一的候选卡 ID。")
    selected = []
    for card in candidates:
        if identities[card.card_id] > 1:
            card.row["reason"] = "duplicate_card_id"
        elif compare or show == card.card_id:
            if card.source_ids is None:
                card.row["reason"] = "invalid_source_ids"
            else:
                selected.append(card)
    unreadable_sources = 0
    if selected:
        counts, info, unreadable_sources = _collect_hits(root, selected, show=show)
        for card in selected:
            _review(card, counts, info, unreadable_sources, show=show == card.card_id)
            _review_clues(card, counts)
    for card in candidates:
        card.row["detail"] = _REASON_TEXT[card.row["reason"]]
    return {
        "candidate_count": len(candidates),
        "priority_count": sum(bool(card.row["priority_terms"]) for card in candidates),
        "unreadable_cards": unreadable_cards,
        "unreadable_sources": unreadable_sources,
        "candidates": [card.row for card in candidates],
    }
