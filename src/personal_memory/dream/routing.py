"""日梦工作沟通的只读项目目录、逐条证据绑定和写前复核。"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

from personal_memory.entity_meta import is_wechat_context, read_entity_meta, safe_label, safe_session
from personal_memory.harvest.base import iter_harvest_user_turns
from personal_memory.models import CHINA_TZ, MemoryDocument, is_expired
from personal_memory.storage.markdown_io import parse_markdown_file, sha256_text
from personal_memory.storage.repo import iter_markdown_stats, project_note_rel_path
from personal_memory.wechat_privacy import clean_wechat_text

ROUTE_GUIDANCE = ('仅工作摘要或临时情景可填 route_ref，取 known_projects 的 ref 或空串。'
                  '每片本人明确提及同一项目且同一会话，标题或正文点名，project 留空。'
                  'project_updates、supersedes_ids、related_ids 均为 []。禁止推断授权、本人定案或偏好。')
_GENERIC = {'客户', '项目', '工作', '验收', '交付', '方案', '测试', '需求', '进度', '会议', '业务', '个人', '沟通'}
_REPORTED = re.compile(
    r'\[对方|(?:用户(?:（分片）)?|助手|系统|对方|客户|同事|群友|assistant|system|user)\s*[：:]|[<>`]|~~~|'
    r'转述|引用|转发|原话|聊天记录|据说|听说|(?:他|她|对方|客户|同事|别人|群里|有人)(?:曾|刚|刚才)?(?:说|表示|要求|提到)|'
    r'(?:说|表示|回复|写道)[：:]|[“「『][^”」』]*[。！？][”」』]', re.I,
)
RETRACTION = re.compile(r'别记|不要记|忘掉|撤回|作废|前面.{0,8}不算|说错|改口|收回|刚才.{0,12}错|更正一下|取消上')
_DOUBTFUL = re.compile(
    r'不|没|未|并非|否认|取消|拒绝|排除|无关|别用|别把|暂停|假设|假如|如果|若|要是|可能|也许|还是|或者|'
    r'举例|例子|譬如|例如|比如|示例|比方|比较|对比|相比|相较|类似|是否|能否|怎么|哪个|什么|为何|吗|呢|[?？]|'
    r'\b(?:if|not|never|versus|vs|example)\b', re.I,
)
_CLAIM = re.compile(r'授权|获批|(?:用户|本人|我)(?:已|已经|明确|亲自|最终|正式|确认|同意|决定|拍板)*'
                    r'(?:定案|拍板|批准|确认|同意|决定|允许|许可|承诺)')
_PAIRS = (('《', '》'), ('“', '”'), ('‘', '’'), ('「', '」'), ('『', '』'), ('"', '"'), ("'", "'"))


class RouteError(ValueError):
    """仅携带本地固定原因，不带模型回包或原件内容。"""

    def __init__(self, message: str, code: str = 'route_evidence'):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class ProjectTarget:
    project: str
    card_id: str
    rel_path: str
    digest: str
    aliases: tuple[str, ...]
    updated: float = 0


@dataclass(frozen=True, slots=True)
class RouteCatalog:
    # None 表示有竞争或无可用原件，仍参加裁剪前的冲突判定。
    terms: Mapping[str, ProjectTarget | None]
    excluded: frozenset[str]
    merged: Mapping[str, str]
    repo: Path | None = None
    # 分批、预算拆分和指定重试共用本轮本地撤回记录，绝不发送会话标识。
    withdrawn_sessions: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class RouteContext:
    visible: Mapping[str, ProjectTarget]
    eligible_by_source: Mapping[str, str]
    scope: str
    catalog: RouteCatalog | None = None
    project: str = 'wechat-work'

    @property
    def rows(self) -> list[dict]:
        return [dict(ref=ref, project=t.project, aliases=list(t.aliases)) for ref, t in self.visible.items()]

    def subset(self, refs: Iterable[str]) -> RouteContext:
        return replace(self, visible=MappingProxyType({key: self.visible[key] for key in refs}))


@dataclass(frozen=True, slots=True)
class EpisodeBinding:
    target_project: str
    related_ids: tuple[str, ...]
    extra_meta: Mapping[str, Any]
    routed: bool
    # 复核只需要本条的证据文本，绝不写入情景或日志。
    evidence: tuple[str, ...] = field(default=(), repr=False)


def route_fields(rows: Sequence[dict]) -> dict:
    return {'known_projects': rows, 'route_guidance': ROUTE_GUIDANCE} if rows else {}


def route_bytes(rows: Sequence[dict]) -> int:
    # 在已有 JSON 对象中追加，去掉两个花括号，补一个逗号。
    return len(json.dumps(route_fields(rows), ensure_ascii=False, separators=(',', ':')).encode()) - 1 if rows else 0


def personal_turn(text: str) -> bool:
    return not _REPORTED.search(text)


def _alias(term: str) -> bool:
    return term not in _GENERIC and (len(re.findall('[㐀-鿿]', term)) >= 2
                                     or len(re.findall('[a-zA-Z0-9]', term)) >= 3)


def _names(doc: MemoryDocument, key: str) -> set[str]:
    raw = doc.extra_meta.get(key)
    if not isinstance(raw, list) or not all(isinstance(value, str) for value in raw):
        return set()
    return {term for value in raw if (term := safe_label(value, kind='project')) and _alias(term)}


def _timestamp(value: str) -> float:
    try:
        stamp = datetime.fromisoformat(value)
        return (stamp if stamp.tzinfo else stamp.replace(tzinfo=CHINA_TZ)).timestamp()
    except (ValueError, OSError, OverflowError):
        return 0


def build_catalog(cards: Iterable[tuple[MemoryDocument, str]], *, now: datetime, excluded: Iterable[str],
                  repo: Path | None = None) -> RouteCatalog:
    """先按原件计数；失效、冲突的原件不能因按 ID 去重而消失。"""
    excluded = frozenset({'wechat-work', 'wechat-personal', *excluded})
    cards = list(cards)
    counts = Counter(doc.id for doc, _ in cards)
    if repo and cards:
        # 一次扫描核对冷热 ID 冲突，不按目录项逐个定位或唤醒归档卡。
        for path, _ in iter_markdown_stats(repo / 'archive', reject_links=True):
            archived, _ = parse_markdown_file(path, path.relative_to(repo).as_posix(), 'archive')
            if archived.id in counts:
                counts[archived.id] += 1
    projects = [(d, digest) for d, digest in cards if d.bucket == 'projects' and d.rel_path.startswith('projects/')
                and not d.extra_meta.get('frontmatter_error')]
    by_name = defaultdict(list)
    owners = defaultdict(set)
    targets, merged, terms = {}, {}, {}
    for doc, digest in projects:
        name = safe_label(doc.project, kind='project')
        if not name:
            continue
        by_name[name].append(doc)
        if doc.status == 'superseded':
            continue
        aliases = _names(doc, 'aliases')
        old = _names(doc, 'weekly_merged_projects') | _names(doc, 'monthly_merged_projects')
        for term in {name, *aliases, *old}:
            owners[term].add(doc.rel_path)
        if (name in excluded or name in _GENERIC or doc.status != 'active' or doc.tier == 'cold'
                or counts[doc.id] != 1 or not safe_label(doc.id, kind='id') or doc._invalid_entity_fields
                or is_expired(doc.valid_until, now) or is_wechat_context(doc)):
            continue
        targets[doc.rel_path] = ProjectTarget(name, doc.id, doc.rel_path, digest, tuple(sorted(aliases)),
                                              _timestamp(doc.updated_at))
        for term in old - aliases:
            merged[term] = doc.rel_path
    for term, paths in owners.items():
        target = targets.get(next(iter(paths))) if len(paths) == 1 else None
        originals = by_name[term]
        if (not target or term in excluded or len(originals) > 1 or len(by_name[target.project]) != 1
                or len(owners[target.project]) != 1):
            terms[term] = None
            continue
        if term != target.project and (originals or term in merged):
            # 旧名必须有反向确认，并在实际命中时再调用存储层核对路径。
            old = originals[0] if originals else None
            if (not old or old.status != 'superseded' or counts[old.id] != 1 or old._invalid_entity_fields
                    or old.extra_meta.get('superseded_by') != target.card_id
                    or old.extra_meta.get('superseded_by_path', old.extra_meta.get('merged_into_path')) != target.rel_path):
                terms[term] = None
                continue
            merged[term] = target.rel_path
        terms[term] = target
    return RouteCatalog(MappingProxyType(terms), excluded, MappingProxyType(merged), repo)


def _literal(text: str, term: str) -> bool:
    if term not in text:
        return False
    token = re.escape(term)
    if re.search(r'项目\s*[=＝]\s*' + token + r'(?![\w.\-])', text):
        return True
    if len(term) == 1:
        return False
    if any(left + term + right in text for left, right in _PAIRS):
        return True
    # 成对标记已单独处理，避免把半截引号当作完整名称。
    return bool(re.search(r'''(?<![\w.\-《“‘「『"'])''' + token + r'''(?:项目)?(?![\w.\-》”’」』"'])''', text))


def literal_terms(catalog: RouteCatalog, text: str) -> tuple[str, ...]:
    return tuple(term for term in catalog.terms if _literal(text, term))


def _match(catalog: RouteCatalog, text: str) -> tuple[ProjectTarget | None, tuple[str, ...]]:
    terms = literal_terms(catalog, text)
    targets = {catalog.terms[term] for term in terms}
    if len(targets) != 1 or None in targets:
        return None, terms
    target = targets.pop()
    for term in terms:
        if term in catalog.merged:
            try:
                if not catalog.repo or project_note_rel_path(catalog.repo, term) != target.rel_path:
                    return None, terms
            except (ValueError, OSError):
                return None, terms
    return target, terms


def _aggregate(doc: MemoryDocument) -> bool:
    return (doc.project == 'wechat-work' and doc.source_agent == 'wechat' and doc.bucket == 'inbox'
            and doc.extra_meta.get('kind') in ('harvest_chunk', 'backfill_chunk')
            and doc.extra_meta.get('wechat_scope') == 'work_aggregate' and not doc._invalid_entity_fields
            and bool(safe_session(doc.extra_meta.get('session_id'))) and not doc.extra_meta.get('frontmatter_error')
            and not doc.related_ids and not doc.supersedes and not doc.extra_meta.get('source_projects')
            and 'route_card_id' not in doc.extra_meta)


def channel(project: str, doc: MemoryDocument) -> str:
    """提示、调度和写入共用本地来源许可。容器或声明本身不能赋予工作权限。"""
    if doc.source_agent != 'wechat':
        return ''
    if project == doc.project and _aggregate(doc):
        return 'work_aggregate'
    scope = doc.extra_meta.get('wechat_scope')
    if (scope == 'work_direct' and project and doc.project == project and project not in ('wechat-work', 'wechat-personal')
            and doc.bucket == 'inbox' and not doc.extra_meta.get('frontmatter_error')
            and doc.extra_meta.get('kind') in ('harvest_chunk', 'backfill_chunk')
            and safe_session(doc.extra_meta.get('session_id')) and not doc._invalid_entity_fields):
        return 'work_direct'
    return 'personal' if scope == 'personal' else 'unknown'


def batch_channel(project: str, fragments: Sequence[MemoryDocument]) -> str:
    scopes = {channel(project, doc) for doc in fragments}
    return 'unknown' if len(scopes) > 1 else next(iter(scopes), '')


def aggregate_batch(project: str, fragments: Sequence[MemoryDocument]) -> bool:
    return batch_channel(project, fragments) == 'work_aggregate'


def _turns(doc: MemoryDocument) -> tuple[str, ...]:
    return tuple(turn for _, turn, trusted in iter_harvest_user_turns(doc.body) if trusted and personal_turn(turn))


def _source_text(turns: Iterable[str]) -> str:
    # 撤回先按全部可信轮次检查，脱敏改变的文字不能成为新项目名证据。
    return '\n'.join(t for t in turns if not _DOUBTFUL.search(t) and clean_wechat_text(t) == t)


def select_routes(catalog: RouteCatalog | None, fragments: Sequence[MemoryDocument], *, max_bytes: int = 2048,
                  project: str = 'wechat-work') -> RouteContext:
    aggregate = aggregate_batch(project, fragments)
    empty = MappingProxyType({})
    context = RouteContext(empty, empty, 'work_aggregate' if aggregate else '', catalog, project)
    if not aggregate or not catalog or max_bytes <= 0:
        return context
    turns = {d.id: _turns(d) for d in fragments}
    withdrawn = {d.extra_meta['session_id'] for d in fragments if any(RETRACTION.search(t) for t in turns[d.id])}
    withdrawn.update(catalog.withdrawn_sessions)
    eligible, hits = {}, defaultdict(list)
    for doc in fragments:
        if doc.extra_meta['session_id'] in withdrawn:
            continue
        text = _source_text(turns[doc.id])
        target, terms = _match(catalog, text)
        if target:
            eligible[doc.id] = target.project
            hits[target].append(terms)
    matched = {target: set().union(*groups) for target, groups in hits.items()}
    ranked = sorted(hits, key=lambda t: (-len(hits[t]), t.project not in matched[t], -t.updated, t.project, t.card_id))
    visible = {}
    for target in ranked:
        aliases = tuple(sorted(matched[target] - {target.project})[:2])
        ref = f'p{len(visible) + 1}'
        visible[ref] = replace(target, aliases=aliases)
        if route_bytes(replace(context, visible=visible).rows) > min(2048, max_bytes):
            del visible[ref]
        if len(visible) == 12:
            break
    return replace(context, visible=MappingProxyType(visible), eligible_by_source=MappingProxyType(eligible))


def _wechat_meta(docs: Sequence[MemoryDocument], body: str) -> dict[str, Any]:
    entities = [read_entity_meta(d) for d in docs]
    times = [e.event_time for e in entities if e.event_time]
    result: dict[str, Any] = {'wechat_scope': 'unknown'}
    if times:
        result['event_time'] = min(times, key=datetime.fromisoformat)
    if any(e.event_time_estimated or not e.event_time for e in entities):
        result['event_time_estimated'] = True
    sessions = {e.session_id for e in entities}
    if len(sessions) != 1 or not all(sessions) or any(d.source_agent != 'wechat' for d in docs):
        return result
    result['session_id'] = entities[0].session_id
    if len({e.wechat_scope for e in entities}) == 1:
        result['wechat_scope'] = entities[0].wechat_scope
    labels = {e.conversation_name for e in entities}
    if len(labels) == 1 and all(labels):
        result['conversation_name'] = entities[0].conversation_name
    names = list(dict.fromkeys(name for e in entities for name in e.people))
    if len(names) > 1:
        names = [name for name in names if re.search(r'(?<!\w)' + re.escape(name) +
                 r'(?!\w)|(?<!\w)' + re.escape(name) + r'(?=提出|表示|确认|负责|要求|建议|说)', body)]
    if names:
        result['people'] = tuple(names[:8])
    return result


def check_project_updates(updates: Sequence[dict], docs: Mapping[str, MemoryDocument], project: str) -> None:
    """项目名不能证明工作来源。每条更新引用的微信原片都须为同项目的定向工作片。"""
    for update in updates:
        for ref in update['source_ids']:
            doc = docs[ref]
            if channel(project, doc) not in ('', 'work_direct'):
                raise RouteError('仅同项目定向工作微信原片可用于更新项目卡。', 'wechat_update')


def bind_routes(result: dict, fragments: Sequence[MemoryDocument], *, routes: RouteContext | None) -> tuple[EpisodeBinding, ...]:
    docs = {d.id: d for d in fragments}
    project = routes.project if routes else (fragments[0].project if fragments else '')
    visible = {t.project: t for t in routes.visible.values()} if routes else {}
    check_project_updates(result['project_updates'], docs, project)
    bindings, assigned = [], {}
    for item in result['episodic_items']:
        refs = item['source_ids']
        sources = [docs[key] for key in refs]
        wechat = any(d.source_agent == 'wechat' for d in sources)
        if wechat and (item['supersedes_ids'] or item.get('related_ids') or (not project and item['project'])):
            raise RouteError('微信沟通不得自行指定项目、替代或关联。', 'wechat_link')
        sessions = {d.extra_meta.get('session_id') for d in sources if isinstance(d.extra_meta.get('session_id'), str)}
        if len(sessions) > 1 or (wechat and len(sources) > 1 and (
                not all(d.source_agent == 'wechat' and safe_session(d.extra_meta.get('session_id')) for d in sources)
                or len({channel(project, d) for d in sources}) != 1)):
            raise RouteError('不能跨渠道或跨会话拼接情景。', 'mixed_session')
        meta = _wechat_meta(sources, item['content']) if wechat else {}
        target, evidence = None, ()
        if routes and routes.scope == 'work_aggregate':
            names = {routes.eligible_by_source.get(key) for key in refs}
            if len(names - {None}) > 1 or len({d.extra_meta['session_id'] for d in sources}) != 1:
                raise RouteError('不能跨项目或跨会话拼接工作沟通。')
        if (routes and routes.scope == 'work_aggregate' and routes.catalog and visible
                and item['evidence_kind'] in ('summary', 'temporary') and not item.get('_literal_quote')
                and meta.get('session_id')
                and all(map(_aggregate, sources))):
            candidate = visible.get(names.pop()) if len(names) == 1 else None
            if candidate:
                text = item['title'] + '\n' + item['content']
                match, terms = _match(routes.catalog, text)
                if (match and match.project == candidate.project and terms == item.get('_route_terms', terms)
                        and set(terms).intersection((candidate.project, *candidate.aliases))):
                    if _CLAIM.search('\n'.join([text, *item['tags']])):
                        raise RouteError('工作沟通不能推断授权或本人定案。')
                    target = candidate
                    evidence = (*(_source_text(_turns(d)) for d in sources), text)
        if (ref := item.get('route_ref')) and (not target or routes.visible.get(ref) != target):
            raise RouteError('项目建议与本条来源证据不一致。')
        name = target.project if target else project or item['project']
        if target:
            meta.update(source_projects=('wechat-work',), route_card_id=target.card_id)
        if wechat and any(assigned.setdefault(key, name) != name for key in refs):
            raise RouteError('同一原片不能分属多个项目。')
        related = (target.card_id,) if target else tuple(item.get('related_ids', ()))
        bindings.append(EpisodeBinding(name, related, MappingProxyType(meta), bool(target), evidence))
    return tuple(bindings)


def recheck_routes(repo: Path, bindings: Sequence[EpisodeBinding], routes: RouteContext | None, *, now: datetime,
                   protected: Mapping[str, str], expected_blobs: Mapping[str, bytes | None] | None = None) -> None:
    """在首个写操作前重建一次反向表。只接受本轮已冻结的合法内容变化。"""
    routed = [b for b in bindings if b.routed]
    if not routed:
        return
    if not routes or not routes.catalog:
        raise RouteError('目录不可用。')
    originals = {t.project: t for t in routes.visible.values()}
    cards = [parse_markdown_file(path, path.relative_to(repo).as_posix(), 'projects')
             for path, _ in iter_markdown_stats(repo / 'projects', reject_links=True) if not path.name.startswith('.')]
    current = build_catalog(cards, now=now, excluded=routes.catalog.excluded, repo=repo)
    for binding in routed:
        old = originals[binding.target_project]
        digest = old.digest
        if expected_blobs and old.rel_path in expected_blobs:
            blob = expected_blobs[old.rel_path]
            if blob is None or (repo / old.rel_path).read_bytes() != blob:
                raise RouteError('项目原件已变化。')
            digest = sha256_text(blob.decode('utf-8-sig'))
        for text in binding.evidence:
            target, terms = _match(current, text)
            if (not target or target.rel_path in protected or target.digest != digest
                    or (target.project, target.card_id, target.rel_path) != (old.project, old.card_id, old.rel_path)
                    or any(current.terms.get(term) != target for term in (*terms, *old.aliases))):
                raise RouteError('项目原件或别名已变化。')
