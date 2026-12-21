"""只用临时数据。对照组保留相同 v7 索引和主查询过滤，关闭可选一跳投影。"""

import statistics
import time
import tracemalloc
from datetime import datetime
from unittest.mock import patch

import pytest

from personal_memory.index import db, graph_query, indexer, search
from personal_memory.index.entities import entities_for_ids
from personal_memory.index.links import get_document_links
from personal_memory.mcp_server import activation, tools
from personal_memory.models import CHINA_TZ


NOW = datetime(2031, 5, 21, 10, tzinfo=CHINA_TZ)


class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW.astimezone(tz)


def _seed(cfg, count):
    for folder in ('projects', 'episodic', 'archive'):
        (cfg.memory_repo / folder).mkdir()
    for i in range(count):
        project = i if i < 100 else (0 if i < 1100 else i % 100)
        bucket = 'projects' if i < 100 else 'episodic'
        meta = f'project: 展馆{project}\n'
        body = '普通展台设计。'
        if 100 <= i < 1100:
            meta += (f'source_agent: dream\npeople: [林岚]\nconversation_name: 协调组{i % 50}\n'
                     f'session_id: wechat-{i % 50:024x}\nevent_time: "2031-05-20T10:00:00+08:00"\n'
                     'wechat_scope: work_aggregate\nsource_projects: [wechat-work]\nsource_ids: [inb_demo]\n'
                     'related_ids: [d0]\nroute_card_id: d0\nevidence_kind: summary\n')
            body = f'林岚负责交付样板第{i}版。' if i % 100 == 0 else f'林岚负责运输第{i}箱。'
        elif 1100 <= i < 1140:
            meta = 'source_agent: monthly-dream\nsource_projects: [展馆0, 南阁]\n'
        elif i == count - 1:
            body *= 2000
        text = f'---\nid: d{i}\ntitle: 展示\nupdated_at: "2031-05-21T10:00:00+08:00"\n{meta}---\n\n{body}\n'
        (cfg.memory_repo / bucket / f'd{i}.md').write_bytes(text.encode())
    # 冷热同号留下的落选原件每次仍会被原有索引器重新解析，用单独计数与新增成本区分。
    (cfg.memory_repo / 'archive/old.md').write_bytes(b'---\nid: d99\n---\n\nold\n')
    (cfg.memory_repo / 'projects/d99.md').touch()


def _plan(conn, action):
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        result = action()
    finally:
        conn.set_trace_callback(None)
    # SQLite 首次加载 FTS5 会自行读取其配置表，不属于应用发出的图谱查询。
    sql = [s for s in statements if s.lstrip().upper().startswith(('SELECT', 'WITH'))
           and 'documents_fts_config' not in s]
    assert result and 0 < len(sql) <= 12
    plans = [r[3] for statement in sql for r in conn.execute('EXPLAIN QUERY PLAN ' + statement)]
    for detail in plans:
        if detail.startswith('SCAN '):
            assert 'VIRTUAL TABLE' in detail or 'CONSTANT ROW' in detail, (detail, plans)
    return plans


def test_query_plans_and_bounded_reads(memory_cfg):
    cfg = memory_cfg
    _seed(cfg, 180)
    indexer.sync_index(cfg)
    with db.open_db(cfg) as conn, db.transaction(conn, immediate=False):
        project = _plan(conn, lambda: graph_query.project_context(conn, ('展馆0', 'd0'), now=NOW,
                                                                  terms='交付样板', mode='search'))
        person = _plan(conn, lambda: graph_query.person_context(conn, '林岚', project='', tier_filter='', now=NOW,
                                                                probes=[('query', '交付样板', {'交付', '样板'})]))
        single = _plan(conn, lambda: entities_for_ids(conn, ['d100']))
        links = _plan(conn, lambda: get_document_links(conn, 'd0'))
        assert any(d.startswith('SEARCH e ') and 'idx_entity_channel' in d for d in project), project
        assert any(d.startswith('SEARCH e ') and 'idx_entity_lookup' in d for d in person), person
        assert any('USING PRIMARY KEY (doc_id=' in d for d in single)
        assert any('idx_document_links_dst' in d for d in links)


def _elapsed(action):
    start = time.perf_counter()
    action()
    return (time.perf_counter() - start) * 1000


def _measure(action, reporter, name):
    for _ in range(5):
        action()
    samples = [[], []]
    for i in range(30):
        for candidate in (i % 2, 1 - i % 2):
            if candidate:
                samples[1].append(_elapsed(action))
            else:
                with patch.object(graph_query, 'project_context', lambda *a, **kw: []), \
                     patch.object(graph_query, 'person_context', lambda *a, **kw: []), \
                     patch.object(graph_query, 'read_entities', lambda *a, **kw: {}):
                    samples[0].append(_elapsed(action))
    medians = [round(statistics.median(s), 2) for s in samples]
    p95 = [round(sorted(s)[28], 2) for s in samples]
    reporter.write_line(f'{name} 关闭/开启一跳的 p50 {medians} ms，p95 {p95} ms')
    return p95


@pytest.mark.slow
def test_ten_thousand_markdown_hot_paths(memory_cfg, monkeypatch, request):
    cfg = memory_cfg
    cfg.embedding.enabled = False
    monkeypatch.setattr(search, 'datetime', Clock)
    monkeypatch.setattr(tools, 'datetime', Clock)
    reporter = request.config.pluginmanager.getplugin('terminalreporter')
    _seed(cfg, 10000)
    rebuild = lambda: indexer.rebuild_index(cfg)
    assert rebuild()['total'] == 10000
    # 构造与 v6 一致的缺表状态，仅操作本用例的临时 SQLite。
    with db.open_db(cfg) as conn:
        conn.execute('DROP TABLE entity_links')
        conn.execute('PRAGMA user_version=6')
    sync = lambda: indexer.sync_index(cfg)
    cold = _elapsed(sync)
    with db.open_db(cfg) as conn:
        assert conn.execute("SELECT count(*) FROM entity_links WHERE kind='person'").fetchone()[0] == 1000
        assert len(search.project_sources(cfg, conn, '展馆0')) == 40
    rebuilds = [[], []]
    for i in range(2):
        for candidate in (i, 1 - i):
            rebuilds[candidate].append(_elapsed(rebuild))
    reporter.write_line(f'冷迁移回填 {cold:.1f} ms，同版 v7 重建对照/复测 {rebuilds} ms')
    assert statistics.median(rebuilds[1]) <= statistics.median(rebuilds[0]) * 1.2
    original = db.connect_db
    parse = indexer.parse_markdown_file
    sql, parses = [], []

    def trace(config):
        conn = original(config)
        conn.set_trace_callback(sql.append)
        return conn

    def observe(path, rel, bucket):
        parses.append(rel)
        return parse(path, rel, bucket)

    path = cfg.memory_repo / 'episodic/d1200.md'

    def change():
        with path.open('ab') as out:
            out.write(b'x')
        assert sync()['upserted'] == 1

    actions = {
        '无变化同步': sync, '单篇改动': change,
        '开场': lambda: tools.memory_bootstrap(cfg, project='展馆0', project_only=True),
        '普通搜索': lambda: tools.memory_search(cfg, '交付样板', project='展馆0'),
        '人员检索': lambda: activation.activate_memories(cfg, '交付样板', '运输', subject='林岚'),
        '读页': lambda: tools.memory_read(cfg, 'd0'),
    }
    failures = []
    for label, action in actions.items():
        p95 = _measure(action, reporter, label)
        if p95[1] > 1.1 * p95[0] + 5:
            failures.append((label, p95))
        with monkeypatch.context() as ctx:
            ctx.setattr(db, 'connect_db', trace)
            ctx.setattr(indexer, 'parse_markdown_file', observe)
            ctx.setattr(tools, 'parse_markdown_file', observe)
            sql.clear()
            parses.clear()
            tracemalloc.start()
            try:
                result = action()
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            statements = [s for s in sql if not s.startswith('--')]
            graph = [s for s in statements if 'entity_links' in s and s.lstrip().startswith(('WITH', 'SELECT'))]
            reporter.write_line(f'{label} SQL {len(statements)}，含实体表 {len(graph)}，解析 {len(parses)}，Python 峰值 {peak} B')
            assert sum('SELECT id, rel_path, file_mtime_ns, file_size FROM documents' in s for s in statements) == 1
            if label != '单篇改动':
                assert not any('entity_links' in s and s.lstrip().startswith(('INSERT', 'UPDATE', 'DELETE')) for s in sql)
                assert parses == ['archive/old.md'] + (['projects/d0.md'] if label == '读页' else [])
                assert len(graph) <= 12
            if label in ('开场', '普通搜索'):
                assert result['related_context']
            if label == '人员检索':
                assert result['hits']
            if label == '读页':
                assert result['entities']['conversations']
    assert not failures, failures
