"""一跳召回的范围、证据、分页和整包预算。全部使用虚构原件。"""

import sqlite3
from datetime import datetime, timedelta

import pytest

from personal_memory.index import open_db, search, sync_index
from personal_memory.mcp_server import tools
from personal_memory.mcp_server.activation import activate_memories as activate
from personal_memory.models import CHINA_TZ, MemoryDocument
from personal_memory.storage.markdown_io import atomic_write_text, serialize_document


NOW = datetime(2031, 5, 21, 10, tzinfo=CHINA_TZ)
NAME = '星桥展馆'


class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW.astimezone(tz)


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    monkeypatch.setattr(tools, 'datetime', Clock)
    monkeypatch.setattr(search, 'datetime', Clock)


def card(cfg, key='star', body='布展进度。', *, project=NAME, bucket='projects', **kwargs):
    doc = MemoryDocument(key, f'{bucket}/{key}.md', bucket, '展览', body, project=project,
                         updated_at=NOW.isoformat(), **kwargs)
    atomic_write_text(cfg.memory_repo / doc.rel_path, serialize_document(doc))
    return doc


def chat(cfg, key='msg', body='林岚提出周四交付样板。', *, project=NAME, target='star', session=1,
         people=('林岚',), age=0, meta=None, **kwargs):
    data = dict(session_id=f'wechat-{session:024x}', people=list(people), conversation_name=f'协调组{session}',
                event_time=(NOW - timedelta(seconds=age)).isoformat(), source_ids=['inb_demo'],
                evidence_kind='summary', wechat_scope='work_direct')
    if target:
        data.update(route_card_id=target, source_projects=['wechat-work'], wechat_scope='work_aggregate')
    return card(cfg, key, body, project=project, bucket='episodic', source_agent='dream',
                related_ids=[target] if target else [], extra_meta={**data, **(meta or {})}, **kwargs)


def test_baseline_unchanged_even_with_high_salience_and_alias(memory_cfg):
    cfg = memory_cfg
    card(cfg)
    for i in range(3):
        card(cfg, f'd{i}', f'交付样板第{i}版。', bucket='episodic')
    card(cfg, 'old', project='old', status='superseded',
         extra_meta={'superseded_by': 'star', 'superseded_by_path': 'projects/star.md'})
    card(cfg, 'main', project='main')
    opening = tools.memory_bootstrap(cfg, project=NAME)
    hits = tools.memory_search(cfg, '交付样板', project=NAME, top_k=3)
    for i in range(15):
        chat(cfg, f'w{i:02}', f'林岚提出交付样板第{i}稿。', salience=1, session=1 + i % 3)
    chat(cfg, 'outside', project='main', target='main')
    chat(cfg, 'wiki', '交付样板 [[star]]', target=None, meta={'wechat_scope': 'unknown'})
    full = tools.memory_bootstrap(cfg, project=NAME)
    assert len(full.pop('related_context')) == 2 and full == opening
    highlights = tools.memory_bootstrap(cfg)['recent_highlights']
    assert highlights and all(x['id'].startswith('d') for x in highlights)
    actual = tools.memory_search(cfg, '交付样板', project=NAME, top_k=3)
    items = actual.pop('related_context')
    assert actual == hits and len({x['conversation_name'] for x in items}) == 2
    assert [x['id'] for x in items] == ['w00', 'w01']
    for kwargs in ({'project_only': True}, {'include_projects': False}):
        assert len(tools.memory_bootstrap(cfg, project=NAME, **kwargs)['related_context']) == 2
    assert 'related_context' not in tools.memory_bootstrap(cfg, project='old')
    assert 'related_context' not in tools.memory_search(cfg, '交付样板', project='old')
    assert 'related_context' not in tools.memory_search(cfg, NAME, project=NAME)
    assert 'related_context' not in tools.memory_search(cfg, '飞行航线', project=NAME)
    assert 'related_context' not in tools.memory_deep_recall(cfg, '交付样板', project=NAME)
    assert not activate(cfg, '周四交付', '林岚')['hits']
    assert 'related_context' not in tools.memory_search(cfg, '交付样板', project=NAME, top_k=0)


@pytest.mark.parametrize('failure', ['missing', 'expired', 'retired', 'duplicate', 'reused', 'wrong_edge'])
def test_no_reassignment_when_target_invalid(memory_cfg, failure):
    cfg = memory_cfg
    if failure != 'missing':
        card(cfg, 'other' if failure == 'reused' else 'star', valid_until='2020-01-01' if failure == 'expired' else '',
             status='superseded' if failure == 'retired' else 'active')
    if failure == 'duplicate':
        card(cfg, 'second')
    chat(cfg, target='other' if failure == 'wrong_edge' else 'star')
    assert 'related_context' not in tools.memory_bootstrap(cfg, project=NAME)
    assert 'related_context' not in tools.memory_search(cfg, '交付样板', project=NAME)
    assert not tools.memory_search(cfg, '交付样板', project='wechat-work')['hits']
    assert not activate(cfg, '交付样板', '', subject='林岚')['hits']
    assert all('id' not in x for x in tools.memory_read(cfg, 'msg').get('entities', {}).get('projects', []))


def test_recent_boundaries_and_historical_fallback(memory_cfg):
    cfg = memory_cfg
    card(cfg)
    for i, params in enumerate([{'age': 1209600}, {'age': 1209601}, {'age': -1},
                                {'meta': {'source_kind': 'backfill'}}, {'meta': {'event_time': ''}},
                                {'meta': {'event_time_estimated': True}}, {'valid_until': '2020-01-01'},
                                {'status': 'superseded'}, {'meta': {'evidence_kind': 'inference'}}]):
        chat(cfg, f'm{i}', f'展品{chr(65+i)}号运输。', session=i, **params)
    item, = tools.memory_bootstrap(cfg, project=NAME)['related_context']
    assert item['id'] == 'm0' and not item['historical'] and item['event_date'] == '2031-05-07'
    chat(cfg, 'older', '林岚负责陶瓷包装。', age=1209601)
    result = tools.memory_search(cfg, '陶瓷包装', project=NAME)
    assert result['hits'] == [] and result['total_returned'] == 0
    old, = result['related_context']
    assert old['id'] == 'older' and old['historical']
    assert 'related_context' not in tools.memory_search(cfg, '陶瓷包装', project=NAME, tier_filter='hot')
    assert 'related_context' not in tools.memory_search(cfg, '陶瓷包装', project='other')


def test_direct_search_without_card_and_no_unverified_sources(memory_cfg):
    cfg = memory_cfg
    chat(cfg, target=None)
    chat(cfg, 'fake', target=None, meta={'source_projects': ['wechat-work']})
    result = tools.memory_search(cfg, '交付样板', project=NAME)
    assert not result['hits'] and [r['id'] for r in result['related_context']] == ['msg']
    assert 'project_id' not in result['related_context'][0]
    assert not tools.memory_search(cfg, '交付样板', project='wechat-work')['hits']
    assert 'related_context' not in tools.memory_bootstrap(cfg, project=NAME)
    assert tools.memory_search(cfg, '交付样板')['hits']


def test_monthly_index_beyond_old_shortlist(memory_cfg):
    for i in range(40):
        card(memory_cfg, f'c{i:02}', '联合布展。', project='', bucket='episodic',
             extra_meta={'source_projects': ['北阁', NAME] if i == 39 else ['南阁']})
    row, = tools.memory_search(memory_cfg, '联合布展', project=NAME)['hits']
    assert row['id'] == 'c39' and row['source_projects'] == ['北阁', NAME]


@pytest.mark.parametrize('body', ['林岚已到场。叶舟负责交付样板。', '叶舟负责交付样板。', '林岚和叶舟负责交付样板。',
                                  '林岚尚未承诺交付样板。', '林岚转述叶舟负责交付样板。', '林岚可能交付样板。',
                                  '林岚团队负责交付样板。'])
def test_participation_is_not_evidence(memory_cfg, body):
    card(memory_cfg)
    chat(memory_cfg, body=body, people=('林岚', '叶舟'))
    payload = activate(memory_cfg, '交付样板', '', subject=' 林岚 ')
    assert not payload['hits']
    item, = payload['related_context']
    assert item['via'] == 'person' and item['use'] == 'participant_only'
    assert 'snippet' not in item and 'title' not in item and '叶舟' not in str(item)
    assert 'related_context' not in activate(memory_cfg, '林岚', '', subject='林岚')
    assert 'related_context' not in activate(memory_cfg, '交付样板', '', subject='林岚', project='南阁')


def test_subject_reverse_lookup_and_older_exact_evidence(memory_cfg, monkeypatch):
    cfg = memory_cfg
    card(cfg)
    for i in range(36):
        chat(cfg, f'w{i}', 'Anna负责交付样板。', people=('Ann', 'Anna'), session=i)
    chat(cfg, 'early', '记录。Ann负责陶瓷包装。', age=1700000, people=('Ann',), session=55)
    calls = []
    original = search.sync_index

    def observe(*args, **kwargs):
        calls.append(kwargs['conn'])
        return original(*args, **kwargs)

    monkeypatch.setattr(search, 'sync_index', observe)
    out = activate(cfg, '准备布展', '陶瓷包装', subject='Ann')
    assert len(calls) == 1
    row, = out['hits']
    assert row['id'] == 'early' and row['use'] == 'verify_context' and row['match_offset'] == 3
    assert row['snippet'] == 'Ann负责陶瓷包装。' and row['event_date'] and row['historical']
    assert not activate(cfg, '交付样板', '', subject='Ann')['hits']
    assert 'related_context' not in activate(cfg, '相关会话', '', subject='ann')
    nav = activate(cfg, '参与项目', '', subject='Ann', top_k=2)
    assert len(nav['related_context']) == 2 and all(r['identity_unverified'] for r in nav['related_context'])
    assert nav['total_returned'] == 0 and tools._estimate_tokens(nav) <= cfg.search.search_max_tokens
    assert activate(cfg, '准备布展', '陶瓷包装', project=NAME)['hits'][0]['id'] == 'early'


def test_same_person_distinct_projects_and_private_scope(memory_cfg):
    cfg = memory_cfg
    card(cfg)
    chat(cfg)
    chat(cfg, 'second', '林岚负责交付样板。', project='南阁', session=2, target=None)
    chat(cfg, 'private', project='wechat-personal', target=None, session=3, meta={'wechat_scope': 'personal'})
    nav = activate(cfg, '最近沟通', '', subject='林岚')['related_context']
    assert {x['project'] for x in nav} == {NAME, '南阁'} and all(x['identity_unverified'] for x in nav)
    assert [x['id'] for x in activate(cfg, '最近沟通', '', subject='林岚', project='wechat-work')['related_context']] == ['msg']
    nav = activate(cfg, '最近沟通交付样板', '', subject='林岚', project='WeChat-Work')
    assert not nav['hits'] and [item['id'] for item in nav['related_context']] == ['msg']
    assert activate(cfg, '相关会话', '', subject='林岚', project='wechat-personal')['related_context'][0]['id'] == 'private'
    assert not activate(cfg, '交付样板', '', subject='林岚', top_k=0)['hits']


def test_read_entities_original_links_and_statistics(memory_cfg):
    cfg = memory_cfg
    card(cfg)
    chat(cfg)
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in cfg.memory_repo.rglob('*.md')}
    page = tools.memory_read(cfg, 'star')
    assert page['entities']['conversations'] == [{'name': '协调组1', 'id': 'msg'}]
    with open_db(cfg) as conn:
        assert [tuple(r) for r in conn.execute('SELECT doc_id,hit_count FROM access_stats')] == [('star', 1)]
    msg = tools.memory_read(cfg, 'msg')
    assert msg['entities']['projects'] == [{'id': 'star', 'project': NAME}]
    assert msg['entities']['source_projects'] == ['wechat-work'] and msg['entities']['people'] == ['林岚']
    assert msg['source_status'] == 'declared_unverified' and msg['source_ids'] == ['inb_demo']
    assert set(msg['links']) == {'outgoing', 'backlinks', 'supersedes', 'superseded_by'}
    assert msg['links']['outgoing'][0]['id'] == 'star'
    for data in (page, msg):
        assert 'wechat-0000' not in str(data) and 'processed/' not in str(data)
        assert tools._estimate_tokens(data) <= 6400
        assert tools._estimate_tokens(data) - tools._estimate_tokens({k: v for k, v in data.items() if k != 'entities'}) <= 240
    assert before == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in cfg.memory_repo.rglob('*.md')}


def test_read_entities_use_only_space_left_after_links(memory_cfg, monkeypatch):
    card(memory_cfg, extra_meta={'people': ['林岚']})
    full = tools.memory_read(memory_cfg, 'star')
    assert full['entities'] == {'people': ['林岚']} and 'links' in full
    monkeypatch.setattr(tools, '_READ_MAX_TOKENS', tools._estimate_tokens(full) - 1)
    small = tools.memory_read(memory_cfg, 'star')
    assert small == {**{k: v for k, v in full.items() if k != 'entities'}, 'hit_count': 2}


def test_escaped_long_page_progress_and_hash(memory_cfg):
    body = '🌱' * 7400 + ('\\"\n🌱' * 1430) + '终。'
    card(memory_cfg, body=body, extra_meta={'people': ['林岚']})
    offset = 0
    while offset is not None:
        page = tools.memory_read(memory_cfg, 'star', offset=offset)
        assert len(page['content']) <= 6000
        if offset == 0:
            assert page['content'].startswith('🌱' * 5900)
        if tools._estimate_tokens(page) > 6400:
            assert 'links' not in page and 'entities' not in page
        end = page['next_offset'] or len(body)
        assert page['offset'] <= offset < end and page['content'].startswith(body[page['offset']:end])
        offset = page['next_offset']
    card(memory_cfg, body='更新。')
    assert tools.memory_read(memory_cfg, 'star')['body_hash'] != page['body_hash']


def test_context_only_uses_remaining_budget(memory_cfg):
    cfg = memory_cfg
    card(cfg)
    chat(cfg, body='说明。林岚负责交付样板🌱。')
    for tool, key, maximum in [(lambda: tools.memory_bootstrap(cfg, project=NAME), 'bootstrap_max_tokens', 360),
                               (lambda: tools.memory_search(cfg, '交付样板', project=NAME), 'search_max_tokens', 280)]:
        result = tool()
        baseline = {k: v for k, v in result.items() if k != 'related_context'}
        delta = tools._estimate_tokens(result) - tools._estimate_tokens(baseline)
        assert 0 < delta <= maximum
        setattr(cfg.search, key, tools._estimate_tokens(baseline))
        small = tool()
        assert 'related_context' not in small and small['budget_truncated']
        assert tools._estimate_tokens(small) <= getattr(cfg.search, key)
        for field in baseline.keys() - {'budget_truncated', 'truncated_sections'}:
            assert small[field] == baseline[field]
        setattr(cfg.search, key, 1)
        with pytest.raises(ValueError, match='预算'):
            tool()


def test_exact_graph_budget_and_one_unit_short():
    baseline = dict(budget_truncated=False, truncated_sections=[], hits=[], total_returned=0)
    item = {'id': 'card', 'snippet': '交付样板🌱。', 'project': NAME}
    full = {**baseline, 'related_context': [item]}
    cost = tools._estimate_tokens(full) - tools._estimate_tokens(baseline)
    assert tools._append_context(baseline, [item], limit=2400, extra_limit=cost, cap=1) == full
    lost = tools._append_context(baseline, [item], limit=2400, extra_limit=cost - 1, cap=1, bootstrap=True)
    assert 'related_context' not in lost and lost['budget_truncated']
    assert lost['truncated_sections'] == ['related_context'] and not baseline['truncated_sections']


def test_personal_scope_and_work_pool_require_body_for_evidence(memory_cfg):
    cfg = memory_cfg
    chat(cfg, 'pool', project='wechat-work', target=None, meta={'wechat_scope': 'work_aggregate'})
    chat(cfg, 'personal', project='wechat-personal', target=None, meta={'wechat_scope': 'personal'})
    for project, key in [('wechat-work', 'pool'), ('wechat-personal', 'personal')]:
        assert activate(cfg, '交付样板', '', project=project, subject='林岚')['hits'][0]['id'] == key
        assert activate(cfg, '安排', '交付样板', project=project)['hits'][0]['id'] == key
    assert not activate(cfg, '交付样板', '')['hits']


@pytest.mark.parametrize('project', ['wechat-work', 'wechat-personal'])
def test_explicit_container_legacy_evidence_stays_local(memory_cfg, project):
    cfg = memory_cfg
    requested = f' {project.title()} '
    card(cfg, 'legacy', '林岚负责交付样板。', project=project, bucket='episodic')
    card(cfg, 'expired', '林岚负责交付样板旧版。', project=project, bucket='episodic', valid_until='2020-01-01')
    card(cfg, 'monthly', '林岚负责交付样板月报。', project='', bucket='episodic',
         extra_meta={'source_projects': [project]})
    card(cfg)
    chat(cfg, 'routed', '林岚负责交付样板外场。')
    raw = MemoryDocument('raw', 'inbox/pending/raw.md', 'inbox', '收割', '林岚负责交付样板原稿。',
                         project=project, source_agent='wechat', extra_meta={'kind': 'harvest_chunk'})
    atomic_write_text(cfg.memory_repo / raw.rel_path, serialize_document(raw))
    ordinary = tools.memory_search(cfg, '交付样板', project=requested)['hits']
    assert 'raw' in {item['id'] for item in ordinary}
    if project == 'wechat-work':
        assert next(item for item in ordinary if item['id'] == 'routed')['source_projects'] == ['wechat-work']
    for subject in ('', '林岚'):
        for scope in (requested, project):
            result = activate(cfg, '准备布展', '交付样板', project=scope, subject=subject)
            assert [item['id'] for item in result['hits']] == ['legacy']
            assert 'related_context' not in result


def test_legacy_container_spelling_in_storage(memory_cfg):
    card(memory_cfg, 'mixed', '林岚负责交付样板。', project='WeChat-Work', bucket='episodic',
         extra_meta={'people': ['林岚']})
    for project in ('wechat-work', 'WeChat-Work'):
        hit, = tools.memory_search(memory_cfg, '交付样板', project=project)['hits']
        assert hit['id'] == 'mixed' and 'source_projects' not in hit
        result = activate(memory_cfg, '布展', '交付样板', project=project)
        assert [item['id'] for item in result['hits']] == ['mixed']
    assert not activate(memory_cfg, '布展', '交付样板')['hits']
    assert not activate(memory_cfg, '布展', '交付样板', subject='林岚')['hits']


def test_explicit_container_checks_body_and_deduplicates_sessions(memory_cfg):
    for i, verb in enumerate(('负责', '提出', '可能')):
        chat(memory_cfg, f'w{i}', f'林岚{verb}交付样板第{i}版。', project='wechat-work', target=None,
             session=1 if i < 2 else 2, meta={'wechat_scope': 'work_aggregate', 'conversation_name': ''})
    result = activate(memory_cfg, '准备布展', '交付样板', project='WeChat-Work', subject='林岚')
    assert len(result['hits']) == 1 and result['hits'][0]['id'] in {'w0', 'w1'}
    assert 'wechat-0000' not in str(result)


def test_routed_uniqueness_uses_target_project_index(memory_cfg):
    card(memory_cfg)
    chat(memory_cfg)
    sync_index(memory_cfg)
    with open_db(memory_cfg) as conn:
        conn.create_function('memory_expired', 1, lambda _: 0)
        plan = [row[3] for row in conn.execute(
            f'EXPLAIN QUERY PLAN SELECT d.id FROM documents d WHERE d.id=? AND {search.ROUTED_SCOPE}', ('msg',))]
    assert any('idx_docs_project (project=?)' in detail for detail in plan), plan
    assert not any('GROUP BY' in detail for detail in plan), plan


def test_unlabelled_sessions_deduplicate_without_exposing_keys(memory_cfg):
    cfg = memory_cfg
    card(cfg)
    for i, session in enumerate((1, 1, 2)):
        chat(cfg, f'm{i}', f'林岚负责交付样板第{i}版。', session=session, meta={'conversation_name': ''})
    for result in (tools.memory_bootstrap(cfg, project=NAME), tools.memory_search(cfg, '交付样板', project=NAME),
                   activate(cfg, '相关会话', '', subject='林岚')):
        items = result['related_context']
        assert [item['id'] for item in items] == ['m0', 'm2']
        assert all('conversation_name' not in item for item in items)
        assert 'wechat-0000' not in str(result)
    for key in ('star', 'm0'):
        page = tools.memory_read(cfg, key)
        assert 'conversations' not in page['entities'] and 'wechat-0000' not in str(page)


def test_pending_direct_not_a_decision_or_person_promise(memory_cfg):
    cfg = memory_cfg
    meta = dict(kind='harvest_chunk', wechat_scope='work_direct', people=['林岚'],
                session_id='wechat-' + '0' * 24, conversation_name='协调组', event_time=NOW.isoformat())
    doc = MemoryDocument('pending', 'inbox/pending/entry.md', 'inbox', '沟通', '林岚负责交付样板。',
                         project=NAME, source_agent='wechat', extra_meta=meta)
    atomic_write_text(cfg.memory_repo / doc.rel_path, serialize_document(doc))
    item, = tools.memory_search(cfg, '交付样板', project=NAME)['related_context']
    assert item['use'] == 'unverified_inbox' and 'source_kind' not in item
    assert not tools.memory_bootstrap(cfg, project=NAME)['recent_project_decisions']
    assert not activate(cfg, '交付样板', '', subject='林岚', project=NAME)['hits']
    assert activate(cfg, '相关会话', '', subject='林岚')['related_context'][0]['unverified_inbox']


def test_unsafe_sentences_and_long_ids_are_never_clipped(memory_cfg):
    cfg = memory_cfg
    card(cfg)
    chat(cfg, body='林岚提出交付样板，联系 wxid_fiction。')
    row, = tools.memory_search(cfg, '交付样板', project=NAME)['related_context']
    assert 'snippet' not in row and 'match_offset' not in row and 'wxid_' not in str(row)
    chat(cfg, body='林岚提出交付样板' + '🌱' * 120 + '。')
    row, = tools.memory_search(cfg, '交付样板', project=NAME)['related_context']
    assert 'snippet' not in row and 'match_offset' not in row
    card(cfg, 'huge', bucket='episodic', tags=['🌱' * 3000])
    page = tools.memory_read(cfg, 'huge')
    assert page['tags'] == ['🌱' * 3000] and page['content'] == '布展进度。'
    assert 'entities' not in page and 'links' not in page


def test_context_prioritizes_complete_sentences_over_secondary_labels():
    base = dict(hits=[], total_returned=0, budget_truncated=False)
    required = [dict(id=f'c{i}', project=NAME, snippet=f'周四交付样板第{i}版。', match_offset=0) for i in range(2)]
    rows = [dict(r, people=['林' * 32, '叶' * 32], conversation_name='展' * 64) for r in required]
    out = tools._append_context(base, rows, limit=2400, extra_limit=160, cap=2)
    assert [i['snippet'] for i in out['related_context']] == [r['snippet'] for r in required]
    assert out['budget_truncated'] and tools._estimate_tokens(out) <= tools._estimate_tokens(base) + 160


def test_subject_without_metadata_in_explicit_work_scope(memory_cfg):
    cfg = memory_cfg
    chat(cfg, 'pool', project='wechat-work', target=None, people=(), meta={'wechat_scope': 'work_aggregate'})
    assert activate(cfg, '交付样板', '', project='wechat-work', subject='林岚')['hits'][0]['id'] == 'pool'
    assert 'related_context' not in activate(cfg, '相关会话', '', project='wechat-work', subject='林岚')


def test_same_sentence_rejects_indirect_claim(memory_cfg):
    card(memory_cfg)
    chat(memory_cfg, body='林岚说叶舟负责交付样板。')
    out = activate(memory_cfg, '交付样板', '', subject='林岚')
    assert not out['hits'] and out['related_context'][0]['use'] == 'participant_only'


def test_older_exact_topic_wins_over_common_terms_before_limit(memory_cfg):
    cfg = memory_cfg
    card(cfg)
    for i in range(35):
        chat(cfg, f'a{i:02}', '其他人负责包装。', age=100 + i, session=10 + i)
    chat(cfg, 'z', '林岚负责陶瓷包装。', age=1800000)
    out = activate(cfg, '包装', '陶瓷包装', subject='林岚')
    assert out['hits'][0]['id'] == 'z' and 'next_step' in out['hits'][0]['matched_by']


def test_snapshot_exclusion_and_optional_failure(memory_cfg, monkeypatch):
    cfg = memory_cfg
    card(cfg)
    chat(cfg)
    sync_index(cfg)
    with open_db(cfg) as conn, pytest.raises(ValueError):
        search.search_memories(cfg, '样板', snapshot=conn, activation_snapshot=conn)
    from personal_memory.index import graph_query

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError('虚构的局部投影错误')

    monkeypatch.setattr(graph_query, 'project_context', fail)
    assert tools.memory_bootstrap(cfg, project=NAME)['current_project']['id'] == 'star'
    assert not tools.memory_search(cfg, '交付样板', project=NAME)['hits']
