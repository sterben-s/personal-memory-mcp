"""在调用方的 SQLite 读快照中查一跳关系。任何候选都不能成为下一次扩展的起点。"""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime

from personal_memory.entity_meta import safe_label
from personal_memory.index import search
from personal_memory.index.entities import entities_for_ids
from personal_memory.index.tokenizer import build_fts_query, tokenize_text
from personal_memory.models import CHINA_TZ, MemoryDocument, is_expired
from personal_memory.wechat_privacy import clean_wechat_text

_WINDOW = 14 * 86400
_SENTENCES = re.compile(r'[^。！？!?；;\n]+[。！？!?；;]?')
_COLUMNS = 'd.id,d.project,d.body,d.title,d.bucket,d.updated_at,d.valid_until,d.salience,d.related_ids_json'
_ACTIVE = "d.status='active' AND NOT memory_expired(d.valid_until) AND d.tier<>'cold'"


@dataclass(frozen=True, slots=True)
class GraphCandidate:
    doc_id: str
    project: str
    project_id: str
    via: str
    at_s: int
    historical: bool
    people: tuple[str, ...]
    conversation_name: str
    source_projects: tuple[str, ...]
    session: str = ''
    channel: str = ''
    bucket: str = 'episodic'
    body: str = ''
    title: str = ''
    updated_at: str = ''
    valid_until: str = ''
    salience: float = 0
    snippet: str = ''
    match_offset: int = 0
    similarity: float | None = None
    source_kind: str = ''

    @property
    def id(self):
        return self.doc_id

    @property
    def date(self):
        return datetime.fromtimestamp(self.at_s, CHINA_TZ).date().isoformat() if self.at_s else ''

    def context(self, max_chars: int) -> dict:
        item = dict(id=self.id, project=self.project, via=self.via, historical=self.historical,
                    use='unverified_inbox' if self.bucket == 'inbox' else 'verify_context')
        if self.project_id:
            item['project_id'] = self.project_id
        if self.source_projects:
            item['source_projects'] = list(self.source_projects[:2])
        if self.date:
            item['event_date'] = self.date
        if self.people:
            item['people'] = list(self.people[:2])
        if self.conversation_name:
            item['conversation_name'] = self.conversation_name
        if self.snippet and len(self.snippet) <= min(96, max_chars):
            item.update(snippet=self.snippet, match_offset=self.match_offset)
        return item


def _clock(conn, now):
    conn.create_function('memory_expired', 1, lambda deadline: is_expired(deadline, now), deterministic=True)
    return int((now if now.tzinfo else now.replace(tzinfo=CHINA_TZ)).timestamp())


def _anchor(conn, name):
    if not name or name in search.CONTAINERS or safe_label(name, kind='project') != name:
        return ''
    rows = conn.execute("""SELECT d.id, memory_expired(d.valid_until), d.tier, EXISTS (
            SELECT 1 FROM entity_links e WHERE e.doc_id=d.id AND e.kind='project' AND e.entity_key=d.project)
        FROM documents d WHERE d.project=? AND d.bucket='projects' AND d.status='active' LIMIT 2""", (name,)).fetchall()
    if len(rows) != 1 or not rows[0][3] or rows[0][2] == 'cold':
        return ''
    return '' if rows[0][1] else rows[0][0]


def _load(conn, rows, stamp, via, anchor=''):
    by_id = {r['id']: r for r in rows}
    edges = entities_for_ids(conn, by_id)
    result = []
    for key, row in by_id.items():
        group = edges.get(key, ())
        if not group:
            continue
        edge = group[0]
        labels = {e.kind: e for e in group}
        if row['project'] and 'project' not in labels:
            continue
        conversation = labels.get('conversation')
        routed = edge.channel == 'work_routed'
        result.append(GraphCandidate(
            key, row['project'], json.loads(row['related_ids_json'])[0] if routed else anchor,
            via or ('project_related' if routed else 'project_direct'), edge.at_s,
            bool(edge.historical or (edge.channel != 'ordinary' and edge.at_s < stamp - _WINDOW)),
            tuple(e.label for e in group if e.kind == 'person'), conversation.label if conversation else '',
            tuple(e.label for e in group if e.kind == 'source_project' and (routed or not row['project'])),
            conversation.entity_key if conversation else f'doc/{key}', edge.channel, row['bucket'], row['body'],
            row['title'], row['updated_at'], row['valid_until'] or '', row['salience'],
        ))
    return result


def _lexical_rows(conn, questions, terms, scope, params):
    """在词法候选截取前验证实体和项目范围。只回取入选的十张卡。"""
    if not terms:
        return []
    expression = build_fts_query(sorted(terms)[:48], 'OR')
    rows = search._match_rows(conn, 'documents_fts', 'bm25(documents_fts)', expression, scope, params, 10)
    if not rows and questions:
        phrase = questions[-1]
        if len(phrase) >= 3:
            rows = search._match_rows(conn, 'documents_trigram', 'bm25(documents_trigram)',
                                      build_fts_query([phrase], 'AND'), scope, params, 10)
        else:
            rows = search._short_query_rows(conn, phrase, scope, params, 10)
    if not rows:
        return []
    return conn.execute(f'SELECT {_COLUMNS} FROM documents d WHERE d.id IN (SELECT value FROM json_each(?))',
                        (json.dumps([row['id'] for row in rows]),)).fetchall()


def _topic(item, query, words):
    phrase = query.casefold()

    def value(text):
        folded = text.casefold()
        return int(bool(phrase) and phrase in folded), search._lexical(words, folded)

    # 定位和输出均基于原文。敏感句整句省略，不能清洗后沿用旧偏移。
    best = max(_SENTENCES.finditer(item.body), key=lambda m: value(m[0]), default=None)
    match = value(best[0]) if best else (0, 0)
    literal, coverage = max(match, value(item.title), value(item.conversation_name),
                            (int(any(phrase == p.casefold() for p in item.people)),
                             max((len(p) for p in item.people if p.casefold() in words), default=0)))
    if query and not literal and coverage < 2:
        return None
    if best and (not query or any(match)):
        text = best[0].strip()
        if text and clean_wechat_text(text) == text and '[REDACTED:' not in text:
            item = replace(item, snippet=text, match_offset=best.start() + best[0].index(text))
    return item, 40 * literal + 20 * min(coverage, 6) / 6


def _rank(items, stamp, query, words):
    counts = Counter(p for item in items for p in item.people)
    latest = {}
    for item in items:
        for p in item.people:
            latest[p] = max(latest.get(p, 0), item.at_s)
    scored = []
    for item in items:
        match = _topic(item, query, words)
        if match is None:
            continue
        item, score = match
        score += 12 * (item.channel == 'work_routed') + 8 * min(1, max(0, item.salience))
        if item.at_s and not item.historical:
            score += 20 * max(0, 1 - (stamp - item.at_s) / _WINDOW)
        people = sorted(item.people, key=lambda p: (-counts[p], -latest[p], p))
        scored.append((-score, -item.at_s, item.id, replace(item, people=tuple(people))))
    result = []
    sessions, texts = set(), set()
    for _, _, _, item in sorted(scored):
        text = ' '.join(unicodedata.normalize('NFKC', item.body).casefold().split())
        if item.session in sessions or text in texts:
            continue
        result.append(item)
        sessions.add(item.session)
        texts.add(text)
    return result


def project_context(conn, anchor, *, now, terms, tier_filter='', mode) -> list[GraphCandidate]:
    """业务项目只认精确原名和唯一主卡。缺卡时只允许显式查询直绑正文。"""
    name, expected = anchor
    stamp = _clock(conn, now)
    target = _anchor(conn, name)
    if not name or name in search.CONTAINERS or (expected and target != expected) or (not target and mode != 'search'):
        return []
    query = terms if isinstance(terms, str) else ' '.join(terms)
    query = re.sub(re.escape(name), ' ', query, flags=re.I).strip()
    if mode != 'search':
        query = ''
    elif not query:
        return []
    words = search._specific_terms(tokenize_text(query))
    tier = ' AND d.tier=?' if tier_filter else ''
    tiers = (tier_filter,) if tier_filter else ()
    rows = []
    if target:
        for channel in ('work_routed', 'work_direct'):
            check = ''
            params = (name, channel, stamp - _WINDOW, stamp, name, *tiers)
            if channel == 'work_routed':
                check = """AND EXISTS (SELECT 1 FROM document_links l WHERE l.src_id=e.doc_id
                                      AND l.dst_id=? AND l.link_type='related')
                           AND EXISTS (SELECT 1 FROM entity_links s WHERE s.doc_id=e.doc_id
                                      AND s.kind='source_project' AND s.entity_key='wechat-work')"""
                params += (target,)
            rows.extend(conn.execute(f"""SELECT {_COLUMNS} FROM entity_links e INDEXED BY idx_entity_channel
                CROSS JOIN documents d ON d.id=e.doc_id
                WHERE e.kind='project' AND e.entity_key=? AND e.channel=? AND e.historical=0
                AND e.at_s BETWEEN ? AND ? AND d.project=? AND d.bucket='episodic' AND {_ACTIVE} {tier} {check}
                ORDER BY e.at_s DESC,e.doc_id LIMIT 24""", params))
    recent = _rank(_load(conn, rows, stamp, '', target), stamp, query, words)
    if recent or not query:
        return recent
    # 老约定和直绑原片只从当前项目的独立词法查询补一条。没有主卡不接受认领边。
    scope = f"""d.project=? AND d.bucket IN ('episodic','inbox') AND {_ACTIVE} {tier}
        AND EXISTS (SELECT 1 FROM entity_links e WHERE e.doc_id=d.id AND e.kind='project'
                    AND e.entity_key=d.project AND e.at_s<=? AND (e.channel='work_direct'
                    OR (?<>'' AND e.channel='work_routed' AND {search.ROUTED_SCOPE})))"""
    old = _lexical_rows(conn, [query], words or {query}, scope, (name, *tiers, stamp, target))
    return _rank(_load(conn, old, stamp, '', target), stamp, query, words)[:1]


def person_context(conn, subject, *, project, tier_filter, now, probes, container_ids=None,
                   navigation=False) -> list[GraphCandidate]:
    """按人精确查找，或为没有 subject 的明确项目探针补充同范围的本地证据。"""
    name = safe_label(subject, kind='person')
    project = search.normalize_search_project(project)
    if (subject and not name) or (not name and not project):
        return []
    stamp = _clock(conn, now)
    params = [stamp]
    scope = f"""{_ACTIVE} AND d.bucket IN ('projects','episodic','inbox') AND e.at_s<=?
        AND (e.channel='ordinary' OR EXISTS (SELECT 1 FROM entity_links pe WHERE pe.doc_id=d.id
             AND pe.kind='project' AND pe.entity_key=d.project))"""
    if tier_filter:
        scope += ' AND d.tier=?'
        params.append(tier_filter)
    routed = f"(e.channel='work_routed' AND {search.ROUTED_SCOPE})"
    if project in search.CONTAINERS:
        # 旧卡也可在原容器核验。仅按人导航允许沿已验证的工作来源边反查。
        local = "(d.project=? COLLATE NOCASE AND d.bucket='episodic')"
        params.append(project)
        if navigation and project == 'wechat-work':
            scope += f' AND ({local} OR {routed})'
        else:
            scope += f' AND {local}'
    else:
        scope += f""" AND ((e.channel='ordinary' AND {search.OUTSIDE_CONTAINERS})
                       OR e.channel IN ('work_pool','work_direct') OR {routed})"""
        if project:
            scope += """ AND (d.project=? OR (d.project='' AND d.bucket='episodic' AND e.channel='ordinary'
                      AND EXISTS (SELECT 1 FROM entity_links s WHERE s.doc_id=d.id
                                  AND s.kind='source_project' AND s.entity_key=?)))"""
            params.extend((project, project))
    key = "e.kind='person' AND e.entity_key=?" if name else "e.kind='project' AND e.channel<>'ordinary'"
    rows = []
    if name:
        rows = conn.execute(f"""SELECT {_COLUMNS} FROM entity_links e INDEXED BY idx_entity_lookup
            CROSS JOIN documents d ON d.id=e.doc_id WHERE {key} AND {scope}
            ORDER BY e.at_s DESC,e.doc_id LIMIT 32""", (name, *params)).fetchall()
    if project in search.CONTAINERS and container_ids is not None:
        # 主路已按原容器检索正文。按 ID 批取并与按人候选一起逐句核验、按会话去重。
        if container_ids:
            rows.extend(conn.execute(f"""SELECT {_COLUMNS} FROM documents d
                WHERE d.id IN (SELECT value FROM json_each(?)) AND EXISTS (
                    SELECT 1 FROM entity_links e WHERE e.doc_id=d.id AND e.kind='project'
                    AND e.entity_key=d.project AND {scope})""", (json.dumps(list(container_ids)), *params)))
    else:
        words = set().union(*(terms for _, _, terms in probes)) - {name.casefold(), project.casefold()}
        if name:
            params.insert(0, name)
        if name and project in search.CONTAINERS:
            key = f"(({key}) OR (e.kind='project' AND instr(d.body,?)>0 AND d.bucket='episodic'))"
            params.insert(1, name)
        lexical = f"EXISTS (SELECT 1 FROM entity_links e WHERE e.doc_id=d.id AND {key} AND {scope})"
        rows.extend(_lexical_rows(conn, [q for _, q, _ in probes], words, lexical, tuple(params)))
    return _load(conn, rows, stamp, 'person' if name else 'project', '')


def read_entities(conn, doc: MemoryDocument, *, now: datetime) -> dict:
    if doc.bucket == 'archive' or doc.status != 'active' or is_expired(doc.valid_until, now):
        return {}
    edges = entities_for_ids(conn, [doc.id]).get(doc.id, ())
    if not edges:
        return {}
    people = [e.label for e in edges if e.kind == 'person']
    sources = [e.label for e in edges if e.kind == 'source_project']
    projects, conversations = [], []
    if doc.bucket == 'projects':
        recent = project_context(conn, (doc.project, doc.id), now=now, terms='', mode='read')
        for item in recent[:2]:
            people.extend(item.people[:2])
            if item.conversation_name:
                conversations.append(dict(name=item.conversation_name, id=item.id))
    else:
        conversations = [dict(name=e.label, id=doc.id) for e in edges if e.kind == 'conversation' and e.label]
        if doc.project and any(e.kind == 'project' for e in edges):
            project = {'project': doc.project}
            _clock(conn, now)
            target = _anchor(conn, doc.project)
            if target and conn.execute("""SELECT 1 FROM document_links WHERE src_id=? AND dst_id=?
                                         AND link_type='related'""", (doc.id, target)).fetchone():
                project['id'] = target
            projects.append(project)
    groups = dict(people=list(dict.fromkeys(people))[:4], projects=projects[:2],
                  source_projects=sources[:2], conversations=conversations[:2])
    return {key: values for key, values in groups.items() if values}
