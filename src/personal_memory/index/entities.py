"""单文档实体投影，读取侧另行验证可见范围与目标卡是否仍然有效。"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from personal_memory.entity_meta import is_wechat_context, read_entity_meta, safe_label
from personal_memory.models import EntityMeta, MemoryDocument


@dataclass(frozen=True, slots=True)
class EntityEdge:
    doc_id: str
    kind: str
    entity_key: str
    label: str
    channel: str
    at_s: int
    historical: int


def _channel(doc: MemoryDocument, meta: EntityMeta, project: str) -> str:
    if not is_wechat_context(doc):
        return 'ordinary'
    if (not project or not meta.session_id or doc._invalid_entity_fields - {'title'}
            or doc.supersedes != []):
        return 'unknown'
    raw = doc.extra_meta
    episode = doc.bucket == 'episodic' and doc.source_agent == 'dream'
    if episode:
        ids = raw.get('source_ids')
        if (raw.get('evidence_kind') not in ('summary', 'temporary') or not isinstance(ids, list) or not ids
                or raw.get('source_kind', '') not in ('', 'backfill') or meta.route_card_id == doc.id
                or not all(safe_label(key, kind='id') for key in ids) or len(set(ids)) != len(ids)):
            return 'unknown'
    elif not (doc.bucket == 'inbox' and doc.source_agent == 'wechat' and raw.get('kind') == 'harvest_chunk'):
        return 'unknown'
    business = project not in ('wechat-work', 'wechat-personal')
    if (episode and business and meta.wechat_scope == 'work_aggregate' and meta.route_card_id
            and raw.get('source_projects') == ['wechat-work'] and doc.related_ids == [meta.route_card_id]):
        return 'work_routed'
    if raw.get('source_projects', []) != [] or 'route_card_id' in raw or doc.related_ids != []:
        return 'unknown'
    if meta.wechat_scope == 'work_aggregate' and project == 'wechat-work':
        return 'work_pool'
    if meta.wechat_scope == 'work_direct' and business:
        return 'work_direct'
    if meta.wechat_scope == 'personal' and project != 'wechat-work':
        return 'personal'
    return 'unknown'


def derive_entity_links(doc: MemoryDocument) -> tuple[EntityEdge, ...]:
    """只从静态信息派生，普通卡和不可靠事件不用索引时间冒充事件时间。"""
    if (doc.bucket not in ('projects', 'episodic', 'archive', 'inbox') or doc.extra_meta.get('frontmatter_error')
            or 'id' in doc._invalid_entity_fields or not safe_label(doc.id, kind='id')):
        return ()
    if doc.bucket == 'inbox' and (not doc.rel_path.startswith('inbox/pending/') or '..' in doc.rel_path.split('/')
                                  or doc.extra_meta.get('kind') == 'backfill_chunk'):
        return ()
    meta = read_entity_meta(doc)
    project = '' if 'project' in doc._invalid_entity_fields else safe_label(doc.project, kind='project')
    channel = _channel(doc, meta, project)
    at_s = 0
    if channel != 'ordinary' and meta.event_time and not meta.event_time_estimated:
        at_s = int(datetime.fromisoformat(meta.event_time).timestamp())
    labels = {('person', person): person for person in meta.people}
    labels.update({('source_project', name): name for name in meta.source_projects})
    if project:
        labels['project', project] = project
    # 无显示名时仍按会话去重，内部摘要绝不回填到展示标签。
    if meta.session_id or meta.conversation_name:
        labels['conversation', meta.session_id or f'doc/{doc.id}'] = meta.conversation_name
    return tuple(EntityEdge(doc.id, kind, key, label, channel, at_s, int(meta.historical))
                 for (kind, key), label in sorted(labels.items()))


def replace_entity_links(conn: sqlite3.Connection, doc: MemoryDocument, *, insert: bool = False) -> None:
    """在调用者的写事务中同步该文档全部实体，空投影也要清除旧边。"""
    write_entity_projection(conn, doc.id, derive_entity_links(doc), insert=insert)


def write_entity_projection(
    conn: sqlite3.Connection, doc_id: str, edges: Iterable[EntityEdge], *, insert: bool = False,
) -> None:
    """写入调用者已从同版本原件计算的投影。"""
    if not insert:
        conn.execute('DELETE FROM entity_links WHERE doc_id=?', (doc_id,))
    if edges:
        conn.executemany('''INSERT INTO entity_links(doc_id,kind,entity_key,label,channel,at_s,historical)
                            VALUES(?,?,?,?,?,?,?)''',
                         ((e.doc_id, e.kind, e.entity_key, e.label, e.channel, e.at_s, e.historical) for e in edges))


def entities_for_ids(conn: sqlite3.Connection, ids: Iterable[str]) -> dict[str, tuple[EntityEdge, ...]]:
    """单次参数化查询，按文档主键前缀批取，不对空集合执行 SQL。"""
    keys = list(dict.fromkeys(ids))
    if not keys:
        return {}
    grouped = defaultdict(list)
    for row in conn.execute('''SELECT doc_id,kind,entity_key,label,channel,at_s,historical FROM entity_links
                               WHERE doc_id IN (SELECT value FROM json_each(?)) ORDER BY doc_id,kind,entity_key''',
                            (json.dumps(keys),)):
        grouped[row[0]].append(EntityEdge(*row))
    return {key: tuple(edges) for key, edges in grouped.items()}
