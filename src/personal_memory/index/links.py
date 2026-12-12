"""从 Markdown 元数据与正文派生文档双向关联。"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import PurePosixPath

_FENCE = re.compile(r"^(`{3,}|~{3,})(.*)$")
_QUOTE = re.compile(r"^(?:[ \t]*+(?:[-+*]|[0-9]{1,9}[.)])[ \t]++)*+[ \t]*+>[ \t]?")
_LIST_ITEM = re.compile(r"(?:[-+*]|[0-9]{1,9}[.)]) +(?=\S)")
_INLINE_OR_LINK = re.compile(
    r"\\[\\`\[]|(?<!`)(`+)(?!`).*?(?<!`)\1(?!`)|\[\[([^\[\]\n]+)\]\]", re.DOTALL,
)


def _quote_prefix(line: str) -> tuple[int, str]:
    depth = 0
    while match := _QUOTE.match(line):
        depth += 1
        line = line[match.end():]
    return depth, line


def _prose_parts(body: str) -> Iterator[str]:
    fence: tuple[str, int, int] | None = None
    lines: list[str] = []
    lists: list[int] = []
    previous_depth = 0
    for raw in body.splitlines():
        depth, line = _quote_prefix(raw)
        text = line.lstrip(" \t")
        indent = len(line[:len(line) - len(text)].expandtabs(4))
        if fence:
            marker, quote_depth, list_indent = fence
            if depth == quote_depth and (not text or indent >= list_indent):
                match = _FENCE.match(text)
                if match and indent <= list_indent + 3 and match[1].startswith(marker) and not match[2].strip():
                    fence = None
                continue
            if depth > quote_depth:
                continue  # 围栏内额外的引用标记属于代码，不是闭合前缀。
            fence = None  # 退出引用块或列表项也会结束其中未闭合的围栏。

        if depth != previous_depth or not text:
            yield "\n".join(lines)
            lines.clear()
            if depth != previous_depth:
                lists.clear()
                previous_depth = depth
        if not text:
            continue
        while lists and indent < lists[-1]:
            lists.pop()
        list_indent = lists[-1] if lists else 0
        if indent <= list_indent + 3:
            while item := _LIST_ITEM.match(text):
                yield "\n".join(lines)
                lines.clear()
                list_indent = indent + item.end()
                lists.append(list_indent)
                indent = list_indent
                text = text[item.end():]
            match = _FENCE.match(text)
            if match and (match[1][0] == "~" or "`" not in match[2]):
                yield "\n".join(lines)
                lines.clear()
                fence = match[1], depth, list_indent
                continue
        lines.append(text)
    yield "\n".join(lines)


def extract_wikilinks(body: str) -> list[str]:
    """提取围栏和行内代码之外的目标名，去除别名及章节锚点。"""
    return [
        target
        for prose in _prose_parts(body)
        for match in _INLINE_OR_LINK.finditer(prose)
        if match[2] and (target := match[2].split("|", 1)[0].split("#", 1)[0].strip())
    ]


_SOURCE_COLUMNS = "id, related_ids_json, supersedes_json, body"
_INSERT_EDGE = "INSERT OR IGNORE INTO document_links(src_id, dst_id, link_type, raw_ref) VALUES (?, ?, ?, ?)"
# 目标标识由 ID、仓内路径和标题共同决定。
LinkTarget = tuple[str, str, str]


def _references(row: sqlite3.Row) -> Iterator[tuple[str, str]]:
    for kind, raw in (("related", row[1]), ("supersedes", row[2])):
        for ref in json.loads(raw):
            if isinstance(ref, str) and ref:
                yield kind, ref
    if "[[" in row[3]:
        for ref in extract_wikilinks(row[3]):
            yield "wikilink", ref


def _edges(
    src: str, references: Iterator[tuple[str, str]], resolve: Callable[[str, bool], str | None],
) -> Iterator[tuple[str, str, str, str]]:
    for kind, ref in references:
        dst = resolve(ref, kind == "wikilink")
        if dst is not None and dst != src:
            yield src, dst, kind, ref


def _target_keys(targets: tuple[LinkTarget, ...]) -> tuple[set[str], set[str]]:
    ids = {key[0] for key in targets}
    names = {name for doc_id, path, title in targets
             for name in (doc_id, path, path.removesuffix(".md"), PurePosixPath(path).stem, title) if name}
    return ids, names


def rebuild_document_links(
    conn: sqlite3.Connection, *, sources: set[str] | None = None, changed_targets: tuple[LinkTarget, ...] = (),
) -> None:
    """批内只构建一次目标映射。指定来源时仅更新受影响的边，包括先前未解析的引用。"""
    ids: set[str] = set()
    paths: dict[str, str] = {}
    stems: dict[str, list[str]] = defaultdict(list)
    titles: dict[str, list[str]] = defaultdict(list)
    for doc_id, rel_path, title in conn.execute("SELECT id, rel_path, title FROM documents"):
        ids.add(doc_id)
        paths[rel_path] = doc_id
        stems[PurePosixPath(rel_path).stem].append(doc_id)
        titles[title].append(doc_id)

    def resolve(ref: str, wiki: bool) -> str | None:
        if ref in ids:
            return ref
        if wiki:
            if dst := paths.get(ref) or paths.get(ref + ".md"):
                return dst
            for matches in (stems.get(ref, ()), titles.get(ref, ())):
                if len(matches) == 1:
                    return matches[0]
        return None

    if sources is None:
        conn.execute("DELETE FROM document_links")
    else:
        # 即使新正文已无引用，也要清掉旧出边。
        conn.executemany("DELETE FROM document_links WHERE src_id = ?", ((src,) for src in sources))
    if sources is not None and not changed_targets:
        rows = conn.execute(f"SELECT {_SOURCE_COLUMNS} FROM documents WHERE id IN (SELECT value FROM json_each(?))",
                            (json.dumps(list(sources)),))
    else:
        rows = conn.execute(f"""
            SELECT {_SOURCE_COLUMNS} FROM documents
            WHERE related_ids_json != '[]' OR supersedes_json != '[]' OR instr(body, '[[') > 0
        """)
    changed_ids, names = _target_keys(changed_targets)
    for row in rows:
        refs = list(_references(row))
        if sources is not None and row[0] not in sources:
            if not any(ref in (names if kind == "wikilink" else changed_ids) for kind, ref in refs):
                continue
            conn.execute("DELETE FROM document_links WHERE src_id = ?", (row[0],))
        conn.executemany(_INSERT_EDGE, _edges(row[0], iter(refs), resolve))


def refresh_document_links(
    conn: sqlite3.Connection, source_id: str, *, changed_targets: tuple[LinkTarget, ...] = (),
) -> None:
    """仅刷新本卡出边和可能受目标新增、改名、删除或重名影响的引用。"""
    @lru_cache(maxsize=256)
    def resolve(ref: str, wiki: bool) -> str | None:
        if conn.execute("SELECT 1 FROM documents WHERE id = ?", (ref,)).fetchone():
            return ref
        if not wiki:
            return None
        path = conn.execute("""
            SELECT id FROM documents WHERE rel_path IN (?, ?) ORDER BY (rel_path = ?) DESC LIMIT 1
        """, (ref, ref + ".md", ref)).fetchone()
        if path:
            return path[0]
        if "/" not in ref:
            stem = conn.execute("""
                SELECT id FROM documents WHERE substr(rel_path, -length(?) - 3, length(?)) = ?
                    AND lower(substr(rel_path, -3)) = '.md' LIMIT 2
            """, (f"/{ref}", f"/{ref}", f"/{ref}")).fetchall()
            if len(stem) == 1:
                return stem[0][0]
        title = conn.execute("SELECT id FROM documents WHERE title = ? LIMIT 2", (ref,)).fetchall()
        return title[0][0] if len(title) == 1 else None

    def replace(src: str, references: Iterator[tuple[str, str]]) -> None:
        conn.execute("DELETE FROM document_links WHERE src_id = ?", (src,))
        conn.executemany(_INSERT_EDGE, _edges(src, references, resolve))

    row = conn.execute(f"SELECT {_SOURCE_COLUMNS} FROM documents WHERE id = ?", (source_id,)).fetchone()
    if row is not None:
        replace(source_id, _references(row))
    if not changed_targets:
        return
    ids, names = _target_keys(changed_targets)
    # 包括尚未解析成功的引用；先粗筛正文，再按解析结果精确匹配。
    candidates = conn.execute(f"""
        SELECT {_SOURCE_COLUMNS} FROM documents AS d WHERE d.id != ? AND (
            (instr(body, '[[') > 0 AND EXISTS (SELECT 1 FROM json_each(?) WHERE instr(d.body, value) > 0))
            OR EXISTS (SELECT 1 FROM json_each(d.related_ids_json) WHERE value IN (SELECT value FROM json_each(?)))
            OR EXISTS (SELECT 1 FROM json_each(d.supersedes_json) WHERE value IN (SELECT value FROM json_each(?)))
        )
    """, (source_id, json.dumps(sorted(names)), json.dumps(sorted(ids)), json.dumps(sorted(ids))))
    for candidate in candidates:
        refs = list(_references(candidate))
        if any(ref in (names if kind == "wikilink" else ids) for kind, ref in refs):
            replace(candidate[0], iter(refs))


def get_document_links(
    conn: sqlite3.Connection, doc_id: str, *, max_per_group: int = 12,
) -> dict[str, list[dict[str, str]]]:
    """返回实际存在的关联文档，每组按更新时间降序、ID 升序去重。"""
    groups: dict[str, list[dict[str, str]]] = {}
    for group, source, target, types in (
        ("outgoing", "src_id", "dst_id", "'related', 'wikilink'"),
        ("backlinks", "dst_id", "src_id", "'related', 'wikilink'"),
        ("supersedes", "src_id", "dst_id", "'supersedes'"),
        ("superseded_by", "dst_id", "src_id", "'supersedes'"),
    ):
        rows = conn.execute(f"""
            SELECT d.id, d.rel_path, d.title, d.bucket, d.status, MIN(l.link_type) AS link_type
            FROM document_links AS l JOIN documents AS d ON d.id = l.{target}
            WHERE l.{source} = ? AND l.link_type IN ({types})
            GROUP BY d.id ORDER BY julianday(d.updated_at) DESC, d.id ASC LIMIT ?
        """, (doc_id, max(0, max_per_group)))
        groups[group] = [dict(row) for row in rows]
    return groups
