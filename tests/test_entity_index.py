"""隔离仓内验证实体来源、迁移原子性和增量投影的一致性。"""

import multiprocessing
import os
import shutil
import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest

from personal_memory.index import indexer, open_db, rebuild_index, sync_index, upsert_document
from personal_memory.models import MemoryDocument
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file, serialize_document


SESSION = 'wechat-0123456789abcdef01234567'


def _card(key='样本', **meta):
    return MemoryDocument(key, f'episodic/{key}.md', 'episodic', key, '虚构正文', project='星桥', extra_meta=meta)


def _save(cfg, doc):
    path = cfg.memory_repo / doc.rel_path
    atomic_write_text(path, serialize_document(doc))
    return path


def _rows(cfg):
    with open_db(cfg) as conn:
        assert not conn.execute('PRAGMA foreign_key_check').fetchall()
        return tuple([tuple(row) for row in conn.execute(f'SELECT * FROM {table} ORDER BY 1,2,3')]
                     for table in ('entity_links', 'document_links'))


def test_legacy_cards_keep_bytes_and_raw_types(memory_cfg, monkeypatch):
    root = memory_cfg.memory_repo / 'episodic'
    root.mkdir()
    texts = ['# 无前言', '---\npeople: [破损\n---\n原文',
             '---\nid: 旧\nproject: 123\npeople: 林岚\nsource_projects: [甲, 9]\n未知: 保留\n---\n旧文',
             '---\nid: 会话\nwechat_contact: 试验组\npeople: [林岚, null, 林岚, 3, 我]\n---\n正文']
    original = {}
    for n, text in enumerate(texts):
        path = root / f'{n}.md'
        path.write_bytes(text.replace('\n', '\r\n').encode('utf-8-sig'))
        original[path] = path.read_bytes(), path.stat().st_mtime_ns
    sync_index(memory_cfg)
    rebuild_index(memory_cfg)
    assert [(r[0], r[1], r[2]) for r in _rows(memory_cfg)[0]] == [
        ('会话', 'conversation', 'doc/会话'), ('会话', 'person', '林岚')]
    assert original == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in original}
    doc, _ = parse_markdown_file(root / '2.md', 'episodic/2.md', 'episodic')
    assert doc.extra_meta['未知'] == '保留' and doc.extra_meta['people'] == '林岚'
    path = _save(memory_cfg, _card(people=['林岚']))
    before = path.read_bytes()
    assert not before.startswith(b'\xef\xbb\xbf') and b'\r' not in before
    with monkeypatch.context() as patch:
        def fail(*args):
            raise OSError('替换中断')
        patch.setattr(os, 'replace', fail)
        with pytest.raises(OSError, match='替换中断'):
            atomic_write_text(path, '不同的内容')
    assert path.read_bytes() == before and not list(root.glob('*.tmp'))


def test_long_projects_and_exact_people_are_not_collapsed(memory_cfg):
    projects = ['同' * 72 + f'  A {i}' for i in range(12)]
    doc = _card(people=[' Ann ', 'Ann', 'ann', '安  宁', '安 宁', '我', '用户', 123, 'A' * 33,
                        '乙', '丙', '丁', '戊', '己'], source_projects=projects + [projects[0]])
    doc.project = projects[1]
    _save(memory_cfg, doc)
    sync_index(memory_cfg)
    rows = _rows(memory_cfg)[0]
    assert [r[2] for r in rows if r[1] == 'project'] == [projects[1]]
    assert [r[2] for r in rows if r[1] == 'source_project'] == sorted(projects)
    assert {r[2] for r in rows if r[1] == 'person'} == {'Ann', 'ann', '安  宁', '安 宁', '乙', '丙', '丁', '戊'}
    from personal_memory.entity_meta import read_entity_meta
    from personal_memory.index.entities import derive_entity_links, entities_for_ids
    assert read_entity_meta(doc).people[:2] == ('Ann', 'ann')
    with open_db(memory_cfg) as conn:
        assert entities_for_ids(conn, []) == {}
        assert entities_for_ids(conn, [doc.id, doc.id])[doc.id] == derive_entity_links(doc)


def _routed():
    doc = _card(wechat_scope='work_aggregate', session_id=SESSION, source_ids=['inb_1'],
                route_card_id='proj_1', evidence_kind='summary', source_projects=['wechat-work'],
                event_time='2030-01-01T08:00:00+08:00', people=['林岚'], conversation_name='联络组')
    return replace(doc, source_agent='dream', related_ids=['proj_1'])


@pytest.mark.parametrize('change', [
    {'source_ids': ['inb_1', False]}, {'source_ids': 'inb_1'}, {'source_ids': []},
    {'source_projects': ['wechat-work', 'wechat-work']}, {'source_projects': ['wechat-work', None]},
    {'related_ids': ['proj_1', 7]}, {'related_ids': ['proj_1', '']}, {'supersedes': '假'},
    {'supersedes': ['旧']}, {'route_card_id': 'proj_2'}, {'session_id': 'wechat-ABC'},
    {'source_agent': 'manual'}, {'evidence_kind': 'inference'}, {'project': 'wechat-personal'},
    {'wechat_scope': ['work_aggregate']}, {'wechat_scope': 'work_direct'}, {'source_ids': ['wxid_invalid']},
    {'source_kind': '未定义'}, {'source_kind': ['backfill']}, {'route_card_id': '样本', 'related_ids': ['样本']},
])
def test_bad_routing_claim_cannot_survive_yaml_filtering(memory_cfg, change):
    doc = _routed()
    doc.extra_meta.update({k: v for k, v in change.items() if not hasattr(doc, k)})
    for key, value in change.items():
        if hasattr(doc, key):
            setattr(doc, key, value)
    _save(memory_cfg, doc)
    sync_index(memory_cfg)
    assert {r[4] for r in _rows(memory_cfg)[0]} == {'unknown'}


def test_unnamed_conversation_keeps_only_a_valid_internal_session_key():
    from personal_memory.index.entities import derive_entity_links

    doc = _routed()
    del doc.extra_meta['conversation_name']
    assert [(e.entity_key, e.label) for e in derive_entity_links(doc) if e.kind == 'conversation'] == [(SESSION, '')]
    del doc.extra_meta['session_id']
    assert not any(e.kind == 'conversation' for e in derive_entity_links(doc))
    doc.extra_meta['session_id'] = 'wechat-invalid'
    assert not any(e.kind == 'conversation' for e in derive_entity_links(doc))


def test_channels_and_event_clock_are_static(memory_cfg):
    doc = _routed()
    _save(memory_cfg, doc)
    sync_index(memory_cfg)
    edges = _rows(memory_cfg)[0]
    assert {r[4:] for r in edges} == {('work_routed', 1893456000, 0)}
    assert edges[0][1:4] == ('conversation', SESSION, '联络组')
    from personal_memory.index.entities import derive_entity_links
    doc.related_ids = []
    del doc.extra_meta['route_card_id'], doc.extra_meta['source_projects']
    for scope, project, expected in [('work_aggregate', 'wechat-work', 'work_pool'),
                                     ('work_direct', '星桥', 'work_direct'), ('personal', 'wechat-personal', 'personal')]:
        doc.project = project
        doc.extra_meta['wechat_scope'] = scope
        assert {e.channel for e in derive_entity_links(doc)} == {expected}
        bad = replace(doc, extra_meta={**doc.extra_meta, 'source_ids': [None]})
        assert {e.channel for e in derive_entity_links(bad)} == {'unknown'}
    for field in ({'event_time': '坏时间'}, {'event_time': ''}, {'event_time_estimated': True},
                  {'event_time_estimated': 'false'}, {'event_time': '2030-01-01T08:00:00+08:65'}):
        bad = replace(doc, extra_meta={**doc.extra_meta, **field, 'source_kind': 'backfill'})
        assert {(e.at_s, e.historical) for e in derive_entity_links(bad)} == {(0, 1)}
    for bucket in ('core', 'daily', 'proposals', 'inbox'):
        assert not derive_entity_links(replace(doc, bucket=bucket, rel_path=f'{bucket}/processed/x.md'))
    inbox = MemoryDocument('inb_1', 'inbox/pending/x.md', 'inbox', '微信会话：联络组', '正文', source_agent='wechat')
    assert derive_entity_links(inbox)[0].entity_key == 'doc/inb_1'
    assert not derive_entity_links(replace(inbox, source_agent='manual'))


def test_untrusted_source_only_claim_is_not_an_ordinary_project_decision(memory_cfg):
    doc = _card(source_projects=['wechat-work'])
    _save(memory_cfg, doc)
    _save(memory_cfg, replace(doc, id='月梦', project='', rel_path='episodic/monthly.md'))
    sync_index(memory_cfg)
    assert {(r[0], r[4]) for r in _rows(memory_cfg)[0]} == {('样本', 'unknown'), ('月梦', 'ordinary')}


def test_incremental_swap_rekey_cold_winner_and_clean_rebuild(memory_cfg, tmp_path):
    cfg = memory_cfg
    a = _card('甲', people=['林岚'], source_projects=['星旧'])
    a.body = '见 [[乙]]'
    b = _card('乙', people=['晓星'])
    pa = _save(cfg, a)
    pb = _save(cfg, b)
    with open_db(cfg) as conn:
        parsed, digest = parse_markdown_file(pa, a.rel_path, a.bucket)
        statements = []
        conn.set_trace_callback(statements.append)
        upsert_document(conn, parsed, digest, pa.stat().st_mtime_ns)
        assert not any('DELETE FROM ENTITY_LINKS' in sql.upper() for sql in statements)
        assert conn.execute('SELECT count(*) FROM entity_links').fetchone()[0] == 3
        conn.execute("INSERT INTO access_stats(doc_id, hit_count) VALUES ('甲', 9)")
    sync_index(cfg)
    assert _rows(cfg)[1][0][:3] == ('甲', '乙', 'wikilink')
    pa.write_bytes(serialize_document(b).encode())
    pb.write_bytes(serialize_document(a).encode())
    sync_index(cfg, full_verify=True)
    pa.unlink()
    sync_index(cfg)
    assert all(r[0] != '乙' for r in _rows(cfg)[0])
    _save(cfg, replace(b, rel_path=a.rel_path))
    sync_index(cfg)
    assert _rows(cfg)[1][0][:3] == ('甲', '乙', 'wikilink')
    _save(cfg, replace(b, id='丙', rel_path=a.rel_path, extra_meta={}))
    sync_index(cfg, full_verify=True)
    assert all(r[0] != '乙' for r in _rows(cfg)[0])
    cold = _save(cfg, replace(a, rel_path='archive/甲.md', extra_meta={'people': ['冷片']}))
    stamp = pb.stat().st_mtime_ns
    os.utime(cold, ns=(stamp, stamp))
    sync_index(cfg)
    assert '冷片' not in {r[2] for r in _rows(cfg)[0]}
    pb.unlink()
    sync_index(cfg)
    assert '冷片' in {r[2] for r in _rows(cfg)[0]}
    cold.rename(pb)
    sync_index(cfg)
    pb.write_bytes(pb.read_bytes().replace('冷片'.encode(), '新片'.encode()))
    os.utime(pb, ns=(stamp, stamp))
    sync_index(cfg, full_verify=True)
    assert '新片' in {r[2] for r in _rows(cfg)[0]}
    a.extra_meta.clear()
    a.project = ''
    a.related_ids = ['丙']
    _save(cfg, replace(a, rel_path=b.rel_path))
    sync_index(cfg)
    expected = _rows(cfg)
    assert expected[0] == [('丙', 'project', '星桥', '星桥', 'ordinary', 0, 0)]
    assert expected[1][0][:3] == ('甲', '丙', 'related')
    routed = _routed()
    routed.extra_meta['source_kind'] = 'backfill'
    routed.body = '参见 [[丙]]'
    _save(cfg, routed)
    sync_index(cfg)
    expected = _rows(cfg)
    assert {r[1] for r in expected[0]} == {'project', 'source_project', 'person', 'conversation'}
    assert {r[2] for r in expected[1]} == {'related', 'wikilink'}
    sync_index(cfg, full_verify=True)
    assert _rows(cfg) == expected
    rebuild_index(cfg)
    assert _rows(cfg) == expected
    with open_db(cfg) as conn:
        assert conn.execute("SELECT hit_count FROM access_stats WHERE doc_id='甲'").fetchone()[0] == 9
    other = replace(cfg, memory_repo=tmp_path / '空库')
    shutil.copytree(cfg.memory_repo / 'episodic', other.memory_repo / 'episodic')
    rebuild_index(other)
    assert _rows(other) == expected


def _upgrade(path, barrier, results):
    barrier.wait(timeout=30)
    with open_db(path) as conn:
        results.put(tuple(conn.execute(f'PRAGMA {key}').fetchone()[0]
                          for key in ('user_version', 'journal_mode', 'foreign_keys', 'busy_timeout')))


def test_v6_ddl_rollback_and_concurrent_upgrade(memory_cfg):
    _save(memory_cfg, _card())
    sync_index(memory_cfg)
    with closing(sqlite3.connect(memory_cfg.db_path, isolation_level=None)) as conn:
        conn.executescript('DROP TABLE IF EXISTS entity_links; PRAGMA user_version=6; CREATE TABLE idx_entity_channel(x);')
        with pytest.raises(sqlite3.OperationalError):
            with open_db(memory_cfg):
                pass
        assert conn.execute('PRAGMA user_version').fetchone()[0] == 6
        assert not conn.execute("SELECT name FROM sqlite_master WHERE name='entity_links'").fetchall()
        assert conn.execute('SELECT file_size FROM documents').fetchone()[0] > 0
        conn.execute('DROP TABLE idx_entity_channel')
    ctx = multiprocessing.get_context('spawn')
    gate, results = ctx.Barrier(3), ctx.Queue()
    workers = [ctx.Process(target=_upgrade, args=(memory_cfg.db_path, gate, results)) for _ in range(3)]
    for process in workers:
        process.start()
    for process in workers:
        process.join(45)
        assert process.exitcode == 0
        assert results.get(timeout=5) == (8, 'wal', 1, 5000)
    assert sync_index(memory_cfg)['upserted'] == 0
    assert len(_rows(memory_cfg)[0]) == 1


def test_changed_after_scan_retries_and_stat_only_replaces_edges(memory_cfg, monkeypatch):
    doc = _card(people=['旧人'])
    path = _save(memory_cfg, doc)
    sync_index(memory_cfg)
    with open_db(memory_cfg) as conn:
        conn.execute('DELETE FROM entity_links')
    stamp = path.stat().st_mtime_ns + 2_000_000_000
    os.utime(path, ns=(stamp, stamp))
    assert sync_index(memory_cfg)['upserted'] == 0
    assert len(_rows(memory_cfg)[0]) == 2
    path.unlink()
    original = indexer._still_current
    def restore(*args):
        monkeypatch.setattr(indexer, '_still_current', original)
        _save(memory_cfg, replace(doc, extra_meta={'people': ['新人']}))
        return original(*args)
    monkeypatch.setattr(indexer, '_still_current', restore)
    sync_index(memory_cfg)
    assert {r[2] for r in _rows(memory_cfg)[0]} == {'星桥', '新人'}
