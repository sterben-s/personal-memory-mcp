"""虚构导出贯通收割、日梦和一跳召回。另用手写卡独立验证查询与生命周期。"""

import asyncio
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta

from mcp.types import LATEST_PROTOCOL_VERSION

from personal_memory.config import WeChatHarvestConfig
from personal_memory.dream import run_dream
from personal_memory.dream.llm_client import MockLLMClient
from personal_memory.dream.lock import DreamLock
from personal_memory.harvest.base import run_harvest
from personal_memory.harvest.wechat import WeChatSource
from personal_memory.index import open_db, rebuild_index, sync_index
from personal_memory.mcp_server import tools
from personal_memory.mcp_server.activation import activate_memories
from personal_memory.mcp_server.server import create_server
from personal_memory.models import CHINA_TZ
from personal_memory.storage.markdown_io import parse_markdown_file
from personal_memory.storage.repo import upsert_project_note, write_episodic_note_with_bytes


def _graph_rows(cfg):
    with open_db(cfg) as conn:
        return (
            [tuple(row) for row in conn.execute('SELECT * FROM entity_links ORDER BY doc_id,kind,entity_key')],
            [tuple(row) for row in conn.execute('SELECT * FROM document_links ORDER BY src_id,dst_id,link_type')],
        )


def test_wechat_harvest_dream_mcp_and_rebuild(memory_cfg, tmp_path):
    cfg = memory_cfg
    repo = cfg.memory_repo
    target, path = upsert_project_note(repo, '星桥展馆', '场地', '场地已选定。')
    upsert_project_note(repo, '月潮工坊', '材料', '新场地待核。')
    original = path.read_bytes()
    root = tmp_path / '虚构工作导出'
    root.mkdir()
    cfg.harvest.wechat = WeChatHarvestConfig(enabled=True, export_dir=root, work_contacts=['星桥协调组'], self_names=['我'])
    now = datetime.now(CHINA_TZ).replace(microsecond=0)
    event = (now - timedelta(hours=1)).isoformat()
    messages = [dict(contact='星桥协调组', sender=sender, timestamp=event, content=content)
                for sender, content in [('我', '星桥展馆项目，决定周四交付样板。'), ('云舟', '我负责周四交付样板。')]]
    (root / '星桥协调组.json').write_bytes(json.dumps(messages, ensure_ascii=False).encode('utf-8'))
    assert run_harvest(cfg, sources=[WeChatSource()])['written'] == 1
    pending, = (repo / 'inbox/pending').glob('*.md')
    raw, _ = parse_markdown_file(pending, pending.relative_to(repo).as_posix(), 'inbox')
    assert raw.project == 'wechat-work' and raw.extra_meta['wechat_scope'] == 'work_aggregate'
    assert raw.extra_meta['people'] == ['云舟']
    assert tools.memory_search(cfg, '交付样板', project='wechat-work')['hits'][0]['id'] == raw.id

    # 模型只给批内编号和原片号。目标卡号、归属、人员、会话和直接边全部由日梦校验后生成。
    sentence = '云舟负责周四交付样板。'
    reply = dict(episodic_items=[dict(title='星桥展馆项目，样板交接', content='星桥展馆项目。' + sentence,
                                      source_ids=[raw.id], evidence_kind='summary', route_ref='p1')],
                 project_updates=[], core_proposals=[], discarded_count=0,
                 daily_summary='已沟通样板交接。', summary_source_ids=[raw.id])
    client = MockLLMClient([(reply, 80)])
    report = run_dream(cfg, skip_harvest=True, llm_client=client, now=now)
    assert report['status'] == 'success', report['issues']
    (_, prompt), = client.calls
    assert json.loads(prompt)['known_projects'] == [{'ref': 'p1', 'project': target.project, 'aliases': []}]
    assert target.id not in prompt and raw.extra_meta['session_id'] not in prompt
    assert len(report['processed']) == 1 and not pending.exists() and not report['updated']
    rel, = report['created']
    episode, _ = parse_markdown_file(repo / rel, rel, 'episodic')
    assert episode.project == target.project and episode.source_agent == 'dream'
    assert episode.related_ids == [target.id] and episode.extra_meta['route_card_id'] == target.id
    assert episode.extra_meta['source_projects'] == ['wechat-work'] and episode.extra_meta['source_ids'] == [raw.id]
    assert episode.extra_meta['people'] == ['云舟'] and episode.extra_meta['conversation_name'] == '星桥协调组'
    assert episode.extra_meta['session_id'] == raw.extra_meta['session_id']
    assert episode.extra_meta['event_time'] == event and path.read_bytes() == original
    before = _graph_rows(cfg)
    entities, links = before
    assert not any(r[0] == raw.id for r in entities)
    assert {(r[1], r[3], r[4]) for r in entities if r[0] == episode.id} == {
        ('project', target.project, 'work_routed'), ('source_project', 'wechat-work', 'work_routed'),
        ('person', '云舟', 'work_routed'), ('conversation', '星桥协调组', 'work_routed'),
    }
    assert [r[:3] for r in links if r[0] == episode.id] == [(episode.id, target.id, 'related')]
    files = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in repo.rglob('*.md')}
    server = create_server(cfg)

    async def call(name, **arguments):
        result = await server.call_tool(name, arguments)
        assert not result.is_error, result.content
        payload = json.loads(result.content[0].text)
        assert payload == result.structured_content
        limit = {'memory_bootstrap': cfg.search.bootstrap_max_tokens, 'memory_search': cfg.search.search_max_tokens,
                 'memory_read': 6400}[name]
        assert tools._estimate_tokens(payload) <= limit
        assert raw.extra_meta['session_id'] not in str(payload) and 'processed/' not in str(payload)
        return payload

    async def check_graph():
        opening = await call('memory_bootstrap', project=target.project, project_only=True)
        assert opening['current_project']['id'] == target.id and not opening['recent_project_decisions']
        result = await call('memory_search', query='交付样板', project=target.project)
        assert result['hits'] == [] and result['total_returned'] == 0
        for payload, maximum in ((opening, 360), (result, 280)):
            row, = payload['related_context']
            assert row['id'] == episode.id and row['project_id'] == target.id and row['via'] == 'project_related'
            assert row['use'] == 'verify_context' and row['people'] == ['云舟'] and not row['historical']
            base = {k: v for k, v in payload.items() if k != 'related_context'}
            assert tools._estimate_tokens(payload) - tools._estimate_tokens(base) <= maximum
        assert result['related_context'][0]['snippet'] == sentence
        source = await call('memory_search', query='交付样板', project='wechat-work')
        hit, = source['hits']
        assert hit['id'] == episode.id and hit['project'] == target.project and hit['source_projects'] == ['wechat-work']
        person = await call('memory_search', query='交付样板', subject='云舟')
        evidence, = person['hits']
        assert evidence['id'] == episode.id and evidence['use'] == 'verify_context' and evidence['snippet'] == sentence
        assert evidence['match_offset'] == episode.body.index(sentence)
        nav = await call('memory_search', query='参与项目', subject='云舟')
        item, = nav['related_context']
        assert not nav['hits'] and item['id'] == episode.id and item['project'] == target.project
        assert item['use'] == 'participant_only' and 'snippet' not in item
        other = await call('memory_search', query='交付样板', subject='云舟', project='月潮工坊')
        assert not other['hits'] and 'related_context' not in other
        page = await call('memory_read', id_or_path=evidence['id'], offset=evidence['match_offset'])
        assert page['content'][evidence['match_offset'] - page['offset']:].startswith(sentence)
        assert page['entities']['projects'] == [{'project': target.project, 'id': target.id}]
        assert page['source_ids'] == [raw.id] and page['source_status'] == 'declared_unverified'
        assert page['links']['outgoing'][0]['id'] == target.id
        project = await call('memory_read', id_or_path=target.id)
        assert project['entities']['conversations'] == [{'name': '星桥协调组', 'id': episode.id}]
        assert project['links']['backlinks'][0]['id'] == episode.id
        for page in (page, project):
            base = {k: v for k, v in page.items() if k != 'entities'}
            assert tools._estimate_tokens(page) - tools._estimate_tokens(base) <= 240

    asyncio.run(check_graph())
    assert _graph_rows(cfg) == before
    rebuild_index(cfg)
    assert _graph_rows(cfg) == before
    assert files == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in repo.rglob('*.md')}


def _stdio(cfg, tmp_path, episode):
    config = tmp_path / 'graph.toml'
    config.write_text(f'[paths]\nmemory_repo = {json.dumps(cfg.memory_repo.as_posix())}\n', encoding='utf-8')
    env = {**os.environ, 'PERSONAL_MEMORY_CONFIG': str(config)}
    env.pop('PERSONAL_MEMORY_REPO', None)
    args = [('initialize', {'protocolVersion': LATEST_PROTOCOL_VERSION, 'capabilities': {},
                            'clientInfo': {'name': 'graph-test', 'version': '1'}}),
            ('notifications/initialized', {}), ('tools/list', {}),
            ('tools/call', {'name': 'memory_search', 'arguments': {'query': '交付样板', 'project': '星桥展馆'}}),
            ('tools/call', {'name': 'memory_read', 'arguments': {'id_or_path': episode.id}}),
            ('tools/call', {'name': 'memory_proposals', 'arguments': {'action': 'list', 'approve': True}})]
    messages = [dict(jsonrpc='2.0', method=m, params=p, **({} if i == 1 else {'id': i}))
                for i, (m, p) in enumerate(args)]
    with subprocess.Popen([sys.executable, '-B', '-m', 'personal_memory.cli', 'serve'], cwd=tmp_path, env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8') as process:
        try:
            for message in messages:
                process.stdin.write(json.dumps(message) + '\n')
                process.stdin.flush()
                if 'id' not in message:
                    continue
                response = json.loads(process.stdout.readline())
                assert response['id'] == message['id']
                result = response['result']
                if response['id'] == 2:
                    descriptions = {t['name']: t['description'] for t in result['tools']}
                    assert len(descriptions) == 7 and 'related_context' in descriptions['memory_search']
                    assert 'entities' in descriptions['memory_read']
                elif response['id'] in (3, 4):
                    payload = result['structuredContent']
                    assert json.loads(result['content'][0]['text']) == payload
                    if response['id'] == 3:
                        assert payload['related_context'][0]['id'] == episode.id
                    else:
                        assert payload['entities']['people'] == ['林岚']
                elif response['id'] == 5:
                    assert result['isError']
        finally:
            process.stdin.close()
            process.wait(timeout=20)


def test_harvest_route_read_correct_archive_rebuild(memory_cfg, tmp_path, monkeypatch):
    cfg = memory_cfg
    root = tmp_path / '虚构导出'
    root.mkdir()
    cfg.harvest.wechat = WeChatHarvestConfig(enabled=True, export_dir=root, work_contacts=['协调组'], self_names=['我'])
    event = (datetime.now(CHINA_TZ) - timedelta(hours=1)).replace(microsecond=0).isoformat()
    data = [dict(contact='协调组', sender=name, timestamp=event, content=text)
            for name, text in [('我', '星桥展馆项目，决定周四交付样板。'), ('林岚', '我负责交付样板。')]]
    (root / '协调组.json').write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    target, path = upsert_project_note(cfg.memory_repo, '星桥展馆', '布展', '场地已选定。')
    original = path.read_bytes()
    assert run_harvest(cfg, sources=[WeChatSource()])['written'] == 1
    pending, = (cfg.memory_repo / 'inbox/pending').glob('*.md')
    raw, _ = parse_markdown_file(pending, 'inbox/pending/' + pending.name, 'inbox')
    assert tools.memory_search(cfg, '交付样板', project='wechat-work')['hits'][0]['id'] == raw.id
    nav = activate_memories(cfg, '相关会话', '', subject='林岚')
    assert not nav['hits'] and nav['related_context'][0]['unverified_inbox']
    assert not activate_memories(cfg, '交付样板', '', subject='林岚')['hits']
    assert run_harvest(cfg, sources=[WeChatSource()])['written'] == 0
    meta = {k: raw.extra_meta[k] for k in ('session_id', 'conversation_name', 'people', 'event_time', 'wechat_scope')}
    meta.update(route_card_id=target.id, source_projects=['wechat-work'], source_ids=[raw.id], evidence_kind='summary')
    episode, _, _ = write_episodic_note_with_bytes(cfg.memory_repo, '展品安排', '林岚负责周四交付样板。',
                                                   project=target.project, source_agent='dream',
                                                   related_ids=[target.id], extra_meta=meta)
    processed = pending.parent.parent / 'processed' / pending.name
    processed.parent.mkdir(exist_ok=True)
    pending.rename(processed)
    sync_index(cfg)
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in cfg.memory_repo.rglob('*.md')}
    with monkeypatch.context() as patch, DreamLock(cfg.memory_repo, purpose='dream'):
        def forbidden(*args, **kwargs):
            raise AssertionError('查询不能写入或发布')

        for name in ('_snapshot_written', 'atomic_write_text', 'atomic_write_bytes', 'refresh_after_write'):
            patch.setattr(tools, name, forbidden)
        assert tools.memory_bootstrap(cfg, project=target.project)['related_context'][0]['id'] == episode.id
        result = tools.memory_search(cfg, '交付样板', project='wechat-work')
        hit, = result['hits']
        assert hit['id'] == episode.id and hit['project'] == target.project and hit['source_projects'] == ['wechat-work']
        assert 'related_context' not in result
        person, = activate_memories(cfg, '交付样板', '', subject='林岚')['hits']
        page = tools.memory_read(cfg, person['id'], offset=person['match_offset'])
        assert page['source_ids'] == [raw.id] and page['entities']['projects'][0]['id'] == target.id
        assert meta['session_id'] not in str(page) and 'processed/' not in str(page)
        with ProcessPoolExecutor(max_workers=1) as pool:
            blocked = pool.submit(run_harvest, cfg, sources=[WeChatSource()])
            _stdio(cfg, tmp_path, episode)
            assert blocked.result(timeout=20)['status'] == 'locked'
    assert before == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in cfg.memory_repo.rglob('*.md')}
    with open_db(cfg) as conn:
        assert not conn.execute('SELECT 1 FROM entity_links WHERE doc_id=?', (raw.id,)).fetchone()
        assert [tuple(r) for r in conn.execute('SELECT doc_id,hit_count FROM access_stats')] == [(episode.id, 2)]
    new = tools.memory_correct(cfg, episode.id, 'supersede', replacement_content='样板延期至周五。')
    replacement = tools.memory_read(cfg, new['replacement_id'])
    assert replacement['source_status'] == 'manual_correction' and replacement['supersedes'] == [episode.id]
    assert not {'people', 'source_projects', 'conversations'} & replacement.get('entities', {}).keys()
    assert 'related_context' not in tools.memory_bootstrap(cfg, project=target.project)
    tools.memory_correct(cfg, new['replacement_id'], 'archive')
    rebuild_index(cfg)
    assert not tools.memory_search(cfg, '交付样板', project='wechat-work')['hits']
    assert not activate_memories(cfg, '最近沟通', '', subject='林岚')['hits']
    assert tools.memory_deep_recall(cfg, '样板延期', project=target.project)['hits']
    assert path.read_bytes() == original
