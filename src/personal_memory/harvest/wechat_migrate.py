"""仅凭导出身份和原片追溯链补齐微信元数据。预演不打开 SQLite，也不取锁。"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import yaml

from personal_memory import config
from personal_memory.dream.lock import DreamLock
from personal_memory.entity_meta import _event_time, safe_label, safe_scope, safe_session
from personal_memory.harvest import wechat
from personal_memory.index.db import open_db, transaction
from personal_memory.index.indexer import upsert_document
from personal_memory.storage.markdown_io import (
    _FrontmatterLoader, atomic_write_bytes, atomic_write_text, normalize_lf, parse_markdown_file, sha256_text,
)
from personal_memory.storage.repo import infer_bucket, iter_markdown_stats

_AREAS = ('inbox/pending', 'inbox/backfill', 'inbox/processed', 'episodic', 'archive')
_CONTAINERS = ('wechat-work', 'wechat-personal')
_RULE = 'wechat-meta-v1'
_MANIFEST = re.compile(r'wechat-migration-[a-f0-9]{32}\.json')
_FIELDS = ('wechat_scope', 'conversation_name', 'project')


def _sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def safe_conversation_name(value: object) -> str:
    return safe_label(value, kind='conversation')


def _plain(path: Path) -> Path:
    if path.is_symlink() or path.is_junction() or path.resolve() != path:
        raise ValueError('拒绝链接或间接路径')
    return path


def _header(data: bytes) -> tuple[str, str]:
    text = normalize_lf(data.decode('utf-8'))
    if not text.startswith('---\n'):
        raise ValueError('缺少元数据')
    head, delim, body = text[4:].partition('\n---\n')
    if not delim:
        raise ValueError('元数据未闭合')
    return head, delim + body


class _UniqueHeader(_FrontmatterLoader):
    """YAML 默认以后值覆盖前值，重复身份字段不能作为追溯证据。"""

    def construct_mapping(self, node, deep=False):
        values = super().construct_mapping(node, deep=deep)
        if len(values) != len(node.value):
            raise ValueError('重复字段')
        return values


def _metadata(data: bytes) -> dict:
    try:
        head, _ = _header(data)
        meta = yaml.load(head, Loader=_UniqueHeader)
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError('无效元数据') from exc
    if not isinstance(meta, dict):
        raise ValueError('无效元数据')
    return meta


def _check_config(root, wcfg):
    known = Counter()
    if wcfg.contact_projects:
        for path, _ in iter_markdown_stats(root / 'projects', reject_links=True):
            if path.name.startswith('.'):
                continue
            try:
                meta = _metadata(path.read_bytes())
            except ValueError:
                continue
            if meta.get('status', 'active') == 'active' and (name := safe_label(meta.get('project'), kind='project')):
                known[name] += 1
    projects = {name for name, count in known.items() if count == 1}
    validator = getattr(config, 'validate_wechat_config', None)
    if validator:
        issues = validator(wcfg, known_projects=projects)
    else:
        work, personal = wechat._keys(wcfg.work_contacts), wechat._keys(wcfg.personal_contacts)
        codes = ['duplicate_across_lists' for _ in work & personal]
        for alias, target in wcfg.contact_projects.items():
            alias = alias.strip().casefold()
            if alias in personal:
                codes.append('personal_bound_to_project')
            elif alias not in work:
                codes.append('contact_project_not_whitelisted')
            if target.strip() in ('', *_CONTAINERS, wcfg.work_project, wcfg.personal_project):
                codes.append('contact_project_reserved')
            elif target.strip() not in projects:
                codes.append('contact_project_unknown')
        issues = [{'severity': 'error', 'code': code} for code in codes]
    errors = sum(item['severity'] == 'error' for item in issues)
    return {'errors': errors, 'warnings': len(issues) - errors, 'issues': dict(Counter(i['code'] for i in issues))}


@dataclass(frozen=True)
class _Identity:
    session: str
    scope: str
    project: str
    name: str


def _identities(wcfg):
    """共享扫描器负责白名单判定。逐消息核对历史时间，旧版适配器同时在此归并别名。"""
    stats = dict(work=0, personal=0, conflict=0, unmatched=0)
    root = wechat._export_root(wcfg.export_dir) if wcfg.export_dir else None
    if not root:
        return {}, {}, stats
    scanner = getattr(wechat, 'scan_export_identities', None)
    paths = wechat._discover(root)
    versions = [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    rows = scanner(wcfg)['sessions'] if scanner else {}
    times = defaultdict(set)
    aliases = defaultdict(set)
    work, personal = wechat._keys(wcfg.work_contacts), wechat._keys(wcfg.personal_contacts)
    for path in paths:
        messages = wechat._read_messages(_plain(path).read_bytes(), path, root)
        for msg in messages:
            contact = msg.contact
            if contact is None:
                if not scanner:
                    raise ValueError('导出身份前后不符')
                continue
            if msg.path_name:
                contact = wechat._Contact(contact.ids)
            if not contact.aliases:
                continue
            sid = 'wechat-' + _sha(contact.identity().encode('utf-8', 'surrogatepass'))[:24]
            if stamp := wechat._local_timestamp(wechat._first(msg.row, *wechat._TIME)):
                times[sid].add(stamp)
            if scanner:
                continue
            for alias in wechat._keys(contact.aliases):
                aliases[alias].add(sid)
            project = wechat._project(contact, wcfg, work, personal)
            scope = wechat._scope(contact, wcfg, work, personal, project) if project else 'unknown'
            name = contact.names[0] if contact.names else ''
            if name.casefold() in wechat._keys(contact.ids):
                name = ''
            row = dict(scope=scope, project=project, conversation_name=name, unmatched=not project,
                       conflict=bool(project and scope == 'unknown'))
            if sid in rows and rows[sid] != row:
                row['conflict'] = True
            rows[sid] = row
    if paths != wechat._discover(root) or versions != [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]:
        raise ValueError('扫描期间导出变更')
    for group in aliases.values():
        if len(group) > 1:
            for sid in group:
                rows[sid]['conflict'] = True
    approved = {}
    for sid, row in rows.items():
        scope = safe_scope(row['scope'])
        project = safe_label(row['project'], kind='project')
        # 与收割器 _scope 一致，只有默认工作池可获得日梦聚合权限。
        # 导出预览可把自定义工作容器归为工作类，但不能借旧片的容器名授权。
        if row['conflict'] or (scope == 'work_aggregate' and not (wcfg.work_project == project == 'wechat-work')):
            stats['conflict'] += 1
        elif row['unmatched'] or not safe_session(sid) or scope == 'unknown' or not project:
            stats['unmatched'] += 1
        else:
            # Moect 旧片保留原 ID，仅复用唯一、同身份的正式会话时间证据。
            if 'canonical_session_id' in row:
                canonical = safe_session(row.get('canonical_session_id'))
                target = rows.get(canonical)
                if (not canonical or not target or target['conflict'] or target['unmatched']
                        or 'canonical_session_id' in target or target['session_id'] != canonical
                        or any(target[k] != row[k] for k in ('scope', 'project', 'conversation_name'))):
                    stats['conflict'] += 1
                    continue
                times[sid] = times[canonical]
            stats['personal' if scope == 'personal' else 'work'] += 1
            approved[sid] = _Identity(sid, scope, project, safe_conversation_name(row['conversation_name']))
    return approved, times, stats


@dataclass
class _Note:
    area: str
    path: Path
    meta: dict
    digest: str


def _notes(root, areas, report):
    notes = []
    counts = Counter()
    for area in areas:
        for path, _ in sorted(iter_markdown_stats(root / area, reject_links=True)):
            if path.name.startswith('.'):
                continue
            try:
                raw = _plain(path).read_bytes()
                meta = _metadata(raw)
            except ValueError:
                report['skipped']['invalid_header'] += 1
                report['conflicts'] += 1
                continue
            key = safe_label(meta.get('id'), kind='id')
            counts[key] += 1
            projects = meta.get('source_projects')
            if (meta.get('source_agent') == 'wechat' or meta.get('project') in _CONTAINERS
                    or safe_session(meta.get('session_id')) or 'wechat_scope' in meta or 'wechat_contact' in meta
                    or 'conversation_name' in meta or meta.get('wechat_context') is True
                    or projects in _CONTAINERS or (isinstance(projects, list) and any(p in _CONTAINERS for p in projects))):
                notes.append(_Note(area, path, meta, _sha(raw)))
    return notes, counts


def _protected(m):
    return (not safe_label(m.get('id'), kind='id') or m.get('status', 'active') != 'active'
            or m.get('related_ids', []) != [] or m.get('supersedes', []) != [] or 'route_card_id' in m
            or m.get('source_projects', []) != [] or m.get('event_time_estimated', False) is not False
            or m.get('evidence_kind') == 'manual_correction' or m.get('manual_correction') or m.get('manual_override')
            or m.get('manually_edited') or m.get('frontmatter_error'))


def _matches(m, identity):
    return (m.get('wechat_scope') in (None, '', 'unknown', identity.scope)
            and all(m.get(k) in (None, '', identity.name) for k in ('conversation_name', 'wechat_contact')))


def _fragment(note, approved, times):
    m = note.meta
    kinds = {'inbox/pending': ('harvest_chunk',), 'inbox/backfill': ('backfill_chunk',),
             'inbox/processed': ('harvest_chunk', 'backfill_chunk')}
    if _protected(m) or m.get('source_agent') != 'wechat' or m.get('kind') not in kinds[note.area]:
        return None, 'protected'
    sid = safe_session(m.get('session_id'))
    identity = approved.get(sid)
    if not identity or _event_time(m.get('event_time')) not in times.get(sid, ()):
        return None, 'missing_evidence'
    if not _matches(m, identity) or m.get('project') not in (*_CONTAINERS, identity.project):
        return None, 'conflict'
    return identity, ''


def _episode(note, processed):
    m = note.meta
    refs = m.get('source_ids')
    if (_protected(m) or m.get('source_agent') != 'dream' or m.get('evidence_kind') not in ('summary', 'temporary')
            or m.get('source_kind', '') not in ('', 'backfill') or m.get('project') not in _CONTAINERS
            or m.get('updated_at', m.get('created_at')) != m.get('created_at') or m.get('pinned')
            or not isinstance(refs, list) or not refs or not all(safe_label(k, kind='id') for k in refs)
            or len(set(refs)) != len(refs)):
        return None, 'protected'
    if any(k not in processed for k in refs):
        return None, 'missing_evidence'
    sources = [processed[k] for k in refs]
    identity = sources[0][1]
    if (any(i != identity or n.meta.get('project') != m['project'] or
            (n.meta['kind'] == 'backfill_chunk') != (m.get('source_kind') == 'backfill') for n, i in sources)
            or identity.project != m['project'] or not _matches(m, identity)
            or m.get('session_id', identity.session) != identity.session):
        return None, 'conflict'
    stamps = [_event_time(n.meta['event_time']) for n, _ in sources]
    if 'event_time' in m and _event_time(m['event_time']) != min(stamps):
        return None, 'conflict'
    return identity, ''


def _plan(root, wcfg, report, selected, move, limit, *, audit=False):
    approved, times, report['identities'] = _identities(wcfg)
    areas = [area for area in _AREAS if audit or area in selected or (area == 'inbox/processed' and 'episodic' in selected)]
    notes, counts = _notes(root, areas, report)
    dirty = {}
    if 'episodic' in areas and (root / '.git').exists():
        from personal_memory.storage.git_ops import git_worktree_status

        # 即使已重建索引，仍要保护未提交的人工改动。此入口禁用 Git 可选锁。
        dirty = git_worktree_status(root)
    processed = {}
    plans = []
    for area in areas:
        report['documents'][area] = dict(total=0, missing_scope=0, missing_name=0, project_mismatch=0)
    for note in notes:
        m, area = note.meta, note.area
        stats = report['documents'][area]
        stats['total'] += 1
        stats['missing_scope'] += safe_scope(m.get('wechat_scope')) == 'unknown'
        stats['missing_name'] += not safe_conversation_name(m.get('conversation_name'))
        if counts[safe_label(m.get('id'), kind='id')] != 1:
            identity, reason = None, 'conflict'
        elif area == 'episodic' and note.path.relative_to(root).as_posix() in dirty:
            identity, reason = None, 'protected'
        elif area.startswith('inbox/'):
            identity, reason = _fragment(note, approved, times)
            if area == 'inbox/processed' and identity:
                processed[m['id']] = note, identity
        else:
            identity, reason = _episode(note, processed)
        # 受保护的卡也要展示容器差异。仅用于诊断，不能反过来授予写入资格。
        observed = identity
        if audit and not observed:
            observed = approved.get(safe_session(m.get('session_id')))
            refs = m.get('source_ids')
            if not observed and isinstance(refs, list) and refs and all(isinstance(k, str) and k in processed for k in refs):
                identities = {processed[k][1] for k in refs}
                if len(identities) == 1:
                    observed = identities.pop()
        if observed and observed.project != m.get('project'):
            stats['project_mismatch'] += 1
        if not audit and area not in selected:
            continue
        if not identity or area == 'archive':
            report['skipped'][reason or 'protected'] += 1
            report['conflicts'] += reason == 'conflict'
            continue
        changes = {'wechat_scope': identity.scope}
        if identity.name:
            changes['conversation_name'] = identity.name
        if move and area.startswith('inbox/') and identity.project in _CONTAINERS and m['project'] in _CONTAINERS:
            changes['project'] = identity.project
        changes = {k: v for k, v in changes.items() if m.get(k) != v}
        if not changes:
            report['skipped']['consistent'] += 1
        elif limit is not None and len(plans) >= limit:
            report['skipped']['limit'] += 1
        else:
            sources = [processed[k][0] for k in m['source_ids']] if area == 'episodic' else []
            try:
                entry, data = _prepare(root, note, changes)
            except ValueError:
                report['conflicts'] += 1
                continue
            plans.append((note.path, entry, data, sources))
    return plans


def _patch(raw, changes, *, reverse=False):
    """只改顶层标量，逆操作仅记录缺失标志或原有的非敏感占位值。"""
    head, tail = _header(raw)
    try:
        node = yaml.compose(head, Loader=_FrontmatterLoader)
    except yaml.YAMLError as exc:
        raise ValueError('无法定位头部') from exc
    if not isinstance(node, yaml.MappingNode) or node.flow_style:
        raise ValueError('不支持的头部格式')
    fields = {k.value: (k, v) for k, v in node.value if isinstance(k, yaml.ScalarNode)}
    if len(fields) != len(node.value) or '<<' in fields or not changes or not changes.keys() <= set(_FIELDS):
        raise ValueError('重复或异常字段')
    edits, undo = [], {}
    for key, value in changes.items():
        if key not in fields:
            if reverse:
                raise ValueError('缺少写后字段')
            undo[key] = None
            edits.append((len(head), len(head), f'\n{key}: {json.dumps(value, ensure_ascii=False)}'))
            continue
        k, v = fields[key]
        if not isinstance(v, yaml.ScalarNode) or k.start_mark.column or k.start_mark.line != v.end_mark.line:
            raise ValueError('非普通标量')
        start, end = v.start_mark.index, v.end_mark.index
        old = head[start:end]
        placeholder = value if reverse else old
        if placeholder is not None and not re.fullmatch(r'''['"]?(?:unknown|wechat-work|wechat-personal|null|~)?['"]?''', placeholder):
            raise ValueError('拒绝保存非占位字段')
        undo[key] = old
        if reverse and value is None:
            edits.append((k.start_mark.index - 1, end, ''))
        elif reverse:
            edits.append((start - (value == ''), end, value))
        else:
            edits.append((start, end, (' ' if old == '' else '') + json.dumps(value, ensure_ascii=False)))
    for start, end, replacement in sorted(edits, key=lambda e: e[0], reverse=True):
        head = head[:start] + replacement + head[end:]
    return ('---\n' + head + tail).encode('utf-8'), undo


def _undo(raw, entry):
    before, _ = _patch(raw, entry['before_fields'], reverse=True)
    if entry['newline'] == 'crlf':
        before = before.replace(b'\n', b'\r\n')
    elif entry['newline'] == 'cr':
        before = before.replace(b'\n', b'\r')
    if entry['bom']:
        before = b'\xef\xbb\xbf' + before
    if (_sha(before) != entry['before_sha256'] or _sha(raw) != entry['after_sha256']
            or entry['after_digest'] != entry['after_sha256']
            or sha256_text(before.decode('utf-8-sig')) != entry['before_digest']):
        raise ValueError('回滚校验失败')
    return before


def _locator(root, path):
    # 原片自动文件名不带正文。情景卡及自定义文件名可能包含标题，改用相对路径摘要。
    rel = path.relative_to(root).as_posix()
    if re.fullmatch(r'inbox/(?:pending|processed|backfill)/\d{8}-\d{6}-harvest-wechat-[a-f0-9]{8}\.md', rel):
        return rel
    return 'sha256:' + _sha(rel.encode())


def _prepare(root, note, changes):
    raw = _plain(note.path).read_bytes()
    if _sha(raw) != note.digest:
        raise ValueError('原件变更')
    after, undo = _patch(raw, changes)
    if _metadata(after) != note.meta | changes:
        raise ValueError('意外的元数据变化')
    entry = dict(rel_path=_locator(root, note.path), area=note.area, before_sha256=note.digest,
                 after_sha256=_sha(after), before_fields=undo,
                 after_fields={k: _sha(v.encode()) if k == 'conversation_name' else v for k, v in changes.items()},
                 before_digest=sha256_text(raw.decode('utf-8-sig')), after_digest=_sha(after),
                 bom=raw.startswith(b'\xef\xbb\xbf'), newline='crlf' if b'\r\n' in raw else 'cr' if b'\r' in raw else 'lf',
                 reason='project_move' if 'project' in changes else 'verified_metadata')
    if _undo(after, entry) != raw:
        raise ValueError('无法无损还原')
    return entry, after


def _report(root, wcfg):
    return dict(status='dry_run', config=_check_config(root, wcfg), documents={}, skipped=Counter(),
                planned=0, changed=0, conflicts=0, project_moves=0)


def audit_wechat(cfg: config.AppConfig) -> dict:
    root = _plain(cfg.memory_repo.absolute())
    report = _report(root, cfg.harvest.wechat)
    plans = _plan(root, cfg.harvest.wechat, report, set(), False, None, audit=True)
    report.update(status='ok', planned=len(plans))
    return report


def _locate(root, entries):
    # 只从受控目录反查，不把清单里的任何字符串拼入文件系统路径。
    areas = {entry['area'] for entry in entries}
    if not areas <= set(_AREAS[:-1]):
        raise ValueError('禁止回滚该目录')
    return {_locator(root, path): path for area in areas
            for path, _ in iter_markdown_stats(root / area, reject_links=True) if not path.name.startswith('.')}


def _rollback_plan(root, manifest, limit, report):
    path = _plain(root / manifest)
    if path.parent != root / 'logs' or not _MANIFEST.fullmatch(path.name):
        raise ValueError('无效清单路径')
    batch = json.loads(path.read_text(encoding='utf-8'))
    if batch['rule_version'] != _RULE or path.name != f"wechat-migration-{batch['batch_id']}.json":
        raise ValueError('清单版本错误')
    paths = _locate(root, batch['files'])
    plans = []
    for entry in reversed(batch['files']):
        target = paths.get(entry['rel_path'])
        if not target or entry.get('result') == 'skipped':
            report['conflicts'] += 1
            continue
        raw = _plain(target).read_bytes()
        digest = _sha(raw)
        if digest == entry['before_sha256']:
            report['skipped']['already_restored'] += 1
            continue
        if digest != entry['after_sha256']:
            report['conflicts'] += 1
            continue
        before = _undo(raw, entry)
        meta = _metadata(raw)
        if (meta.get('source_agent') != ('dream' if entry['area'] == 'episodic' else 'wechat')
                or (entry['area'] == 'episodic' and 'project' in entry['before_fields'])
                or _metadata(before).get('id') != meta.get('id')):
            raise ValueError('清单与原件不符')
        plans.append((target, entry, before, []))
        if len(plans) == limit:
            break
    report['manifest'] = path.relative_to(root).as_posix()
    return plans


def _failure_rows(conn, entry):
    if not conn.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='dream_fragment_failures'").fetchone():
        return []
    return list(conn.execute('SELECT * FROM dream_fragment_failures WHERE digest IN (?,?)',
                             (entry['before_digest'], entry['after_digest'])))


def _failure_conflict(rows):
    return len(rows) == 2 and any(rows[0][k] != rows[1][k] for k in rows[0].keys() if k != 'digest')


def _index_conflict(conn, root, path, raw, entry, reverse):
    if _failure_conflict(_failure_rows(conn, entry)):
        return True
    rel = path.relative_to(root).as_posix()
    if not infer_bucket(rel):
        return False
    key = _metadata(raw)['id']
    rows = conn.execute('SELECT id,rel_path,content_sha256 FROM documents WHERE id=? OR rel_path=?', (key, rel))
    for doc_id, doc_path, digest in rows:
        if (doc_id, doc_path) != (key, rel):
            return True
        if not reverse and entry['area'] == 'episodic' and digest != entry['before_digest']:
            return True
    return False


def _stage(conn, entry, reverse):
    """替换前提交双键。凭据和复制在同一事务中，外部 JSON 无权指定删除的键。"""
    source, target = entry['before_digest'], entry['after_digest']
    if reverse:
        source, target = target, source
    rows = {row['digest']: row for row in _failure_rows(conn, entry)}
    copied = source in rows and target not in rows
    if copied:
        row = rows[source]
        columns = ','.join('"' + key.replace('"', '""') + '"' for key in row.keys())
        values = [target if key == 'digest' else row[key] for key in row.keys()]
        placeholders = ','.join('?' for _ in values)
        conn.execute(f'INSERT INTO dream_fragment_failures ({columns}) VALUES ({placeholders})', values)
    pending = {key: entry[key] for key in ('area', 'rel_path', 'before_sha256', 'after_sha256', 'before_digest',
                                            'after_digest', 'before_fields', 'bom', 'newline')}
    pending.update(reverse=reverse, had_source=source in rows, copied=copied)
    conn.execute('''CREATE TABLE IF NOT EXISTS wechat_migration_guard (
        slot INTEGER PRIMARY KEY CHECK(slot=1), pending TEXT NOT NULL)''')
    conn.execute('INSERT INTO wechat_migration_guard VALUES(1,?)', (json.dumps(pending),))
    return pending


def _sync(conn, root, path, entry, reverse):
    """只清理已证明的冗余副本。恢复路径不创建、不移动任何失败记录。"""
    old, new = entry['before_digest'], entry['after_digest']
    if reverse:
        old, new = new, old
    rel = path.relative_to(root).as_posix()
    bucket = infer_bucket(rel)
    doc, digest = parse_markdown_file(path, rel, bucket or 'inbox')
    if digest != new:
        raise ValueError('写后摘要不一致')
    if entry['had_source']:
        rows = _failure_rows(conn, entry)
        if {r['digest'] for r in rows} != {old, new} or _failure_conflict(rows):
            raise ValueError('失败记录缺失或存在冲突')
        # 未切换原件时，只撤销本次新建的副本，保留原先存在的记录。
        if entry['copied'] or reverse == entry['reverse']:
            conn.execute('DELETE FROM dream_fragment_failures WHERE digest=?', (old,))
    if bucket:
        rows = conn.execute('SELECT id,rel_path FROM documents WHERE id=? OR rel_path=?', (doc.id, rel))
        if any(tuple(row) != (doc.id, rel) for row in rows):
            raise ValueError('索引身份冲突')
        upsert_document(conn, doc, digest, path.stat().st_mtime_ns)


def _save(path, data):
    atomic_write_text(_plain(path), json.dumps(data, ensure_ascii=False, indent=2))


def _finish(conn, root, path, pending, journal, *, recovering=False):
    with transaction(conn):
        raw = _plain(path).read_bytes()
        digest = _sha(raw)
        before = digest == pending['before_sha256']
        if not before and digest != pending['after_sha256']:
            raise ValueError('中断批次原件已被编辑')
        if not recovering and before != pending['reverse']:
            raise ValueError('文件未切换到预期版本')
        if not before:
            _undo(raw, pending)  # 从写后原件独立还原并核验两个版本的字节及规范化摘要。
        _sync(conn, root, path, pending, before)
        if _plain(path).read_bytes() != raw:
            raise ValueError('同步期间原件已被编辑')
        # 先清外部日志。此后若 SQL 提交前中断，库内仍有双键及完整凭据。
        _save(journal, {})
        conn.execute('DELETE FROM wechat_migration_guard WHERE slot=1')


def _recover(cfg, root, journal):
    """只使用与双写同时提交的凭据。单独伪造或重放外部清单不能触发换键。"""
    external = json.loads(_plain(journal).read_text(encoding='utf-8')) if journal.exists() else {}
    if not cfg.db_path.is_file():
        if external != {}:
            raise ValueError('缺少中断批次凭据')
        return
    with open_db(cfg) as conn:
        row = None
        if conn.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name='wechat_migration_guard'").fetchone():
            row = conn.execute('SELECT pending FROM wechat_migration_guard WHERE slot=1').fetchone()
        if not row:
            if external != {}:
                raise ValueError('缺少中断批次凭据')
            return
        pending = json.loads(row[0])
        if external != {} and external != pending:
            raise ValueError('中断清单与双写凭据不一致')
        path = _locate(root, [pending]).get(pending['rel_path'])
        if not path:
            raise ValueError('中断批次原件缺失')
        conn.execute('PRAGMA synchronous=FULL')
        _finish(conn, root, path, pending, journal, recovering=True)


def _execute(cfg, root, plans, report, journal, reverse):
    batch_id = uuid4().hex
    manifest = root / 'logs' / f'wechat-migration-{batch_id}.json'
    batch = dict(rule_version=_RULE, batch_id=batch_id, files=[row[1] for row in plans])
    if not reverse:
        _save(manifest, batch)
        report['manifest'] = manifest.relative_to(root).as_posix()
    expected = 'after_sha256' if reverse else 'before_sha256'
    committed = {}
    with open_db(cfg) as conn:
        # WAL 的 NORMAL 模式不能保证断电时刚提交的双键仍在。仅此连接使用 FULL。
        conn.execute('PRAGMA synchronous=FULL')
        for path, entry, data, sources in plans:
            # 已处理原片可在本批先行补齐。仅接受已经提交的写后摘要。
            sources_ok = all(_plain(n.path).is_file() and _sha(n.path.read_bytes()) == committed.get(n.path, n.digest)
                             for n in sources)
            raw = _plain(path).read_bytes() if path.is_file() else b''
            with transaction(conn):
                if (not sources_ok or _sha(raw) != entry[expected]
                        or _index_conflict(conn, root, path, raw, entry, reverse)):
                    report['conflicts'] += 1
                    entry['result'] = 'skipped'
                    continue
                pending = _stage(conn, entry, reverse)
            # 这里已提交，其他连接即便在进程被强杀后也能读到两份暂停记录。
            _save(journal, pending)
            if _plain(path).read_bytes() != raw:
                raise ValueError('替换前原件已被编辑，保留双键待核验')
            atomic_write_bytes(path, data)
            _finish(conn, root, path, pending, journal)
            committed[path] = _sha(data)
            entry['result'] = 'applied'
            report['changed'] += 1
            report['project_moves'] += 'project' in entry['before_fields']
    if not reverse:
        _save(manifest, batch)


def migrate_wechat_meta(cfg: config.AppConfig, *, apply=False, scope='pending', limit=None,
                        allow_project_move=False, include_processed=False, include_episodic=False,
                        rollback=None) -> dict:
    root = _plain(cfg.memory_repo.absolute())
    if (not root.is_dir() or scope not in ('pending', 'backfill', 'all') or (limit is not None and limit < 1)
            or rollback == '' or (rollback and (allow_project_move or include_processed or include_episodic or scope != 'pending'))):
        raise ValueError('迁移参数无效')
    wcfg = cfg.harvest.wechat
    report = _report(root, wcfg)
    journal = root / 'logs' / 'wechat-migration-pending.json'
    if apply:
        if report['config']['errors']:
            report['status'] = 'invalid_config'
            return report
        for path in (journal, root / '.index' / 'dream.lock', root / '.index' / 'dream.guard',
                     cfg.db_path, Path(str(cfg.db_path) + '-wal'), Path(str(cfg.db_path) + '-shm')):
            _plain(path.absolute())
    with DreamLock(root, purpose='wechat-migrate') if apply else nullcontext():
        if apply:
            _recover(cfg, root, journal)
        if rollback:
            plans = _rollback_plan(root, rollback, limit, report)
        else:
            selected = set(_AREAS[:2]) if scope == 'all' else {f'inbox/{scope}'}
            if include_processed:
                selected.add('inbox/processed')
            if include_episodic:
                selected.add('episodic')
            plans = _plan(root, wcfg, report, selected, allow_project_move, limit)
        report['planned'] = len(plans)
        if apply:
            report['status'] = 'ok'
            if plans:
                _execute(cfg, root, plans, report, journal, bool(rollback))
        else:
            report['project_moves'] = sum('project' in row[1]['before_fields'] for row in plans)
        return report
