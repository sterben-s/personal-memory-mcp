"""微信实体仅来自实际保留的安全发言者，全部使用隔离的虚构导出。"""

import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta

import pytest

from personal_memory.config import WeChatHarvestConfig
from personal_memory.harvest import base
from personal_memory.harvest.base import HarvestChunk, HarvestCursor, HarvestTurn, iter_harvest_user_turns, run_harvest
from personal_memory.harvest.wechat import WeChatSource
from personal_memory.index import open_db, sync_index
from personal_memory.mcp_server.telemetry import _safe_excerpt
from personal_memory.models import CHINA_TZ
from personal_memory.storage.markdown_io import parse_markdown_file


SESSION = 'wechat-0123456789abcdef01234567'
STAMP = '2031-05-07T10:00:00+08:00'


@pytest.fixture
def export(memory_cfg, tmp_path):
    root = tmp_path / '虚构导出'
    root.mkdir()
    memory_cfg.harvest.wechat = WeChatHarvestConfig(enabled=True, export_dir=root, work_contacts=['联络组'],
                                                  self_names=['本人甲', '我'])
    return root / '联络组.json'


def _write(path, records):
    path.write_text(json.dumps(records, ensure_ascii=False), encoding='utf-8')


def _run(cfg, **kwargs):
    return run_harvest(cfg, sources=[WeChatSource()], **kwargs)


def _pending(cfg):
    return [parse_markdown_file(p, 'inbox/pending/' + p.name, 'inbox')[0]
            for p in (cfg.memory_repo / 'inbox/pending').glob('*.md')]


@pytest.mark.parametrize('sample', ['１９９－００００－００００', '１ ９９ ００ ００ ００００', '199​0000 0000',
                                    '199·0000·0000', 'wxid_hidden001', 'ＷＸＩＤ＿Ｆａｋｅ', '12345678@chatroom',
                                    'demo+fixture@example.invalid', 'password=fictionalValue'])
def test_privacy_before_clipping_and_identity_rejection(memory_cfg, export, sample):
    _write(export, [{'contact': '联络组', 'sender': '我', 'content': '决定试验' + '甲' * 3940 + sample},
                    {'contact': '联络组', 'sender': sample, 'content': '建议复核' + sample}])
    preview = _run(memory_cfg, dry_run=True)
    assert preview['chunks'] and not memory_cfg.db_path.exists()
    assert sample not in str(preview)
    assert sample not in _safe_excerpt('查询 ' + sample, 60)
    assert _run(memory_cfg)['written'] == preview['chunks']
    for p in memory_cfg.memory_repo.rglob('*.md'):
        assert sample not in p.read_text(encoding='utf-8')
    with open_db(memory_cfg) as conn:
        for table in ('documents', 'entity_links', 'documents_fts', 'documents_trigram'):
            assert sample not in str([tuple(row) for row in conn.execute(f'SELECT * FROM {table}')])
        assert not conn.execute("SELECT * FROM entity_links WHERE kind='person'").fetchall()
    from personal_memory.entity_meta import safe_label
    from personal_memory.wechat_privacy import clean_wechat_text
    for kind in ('person', 'project', 'conversation', 'alias', 'id'):
        assert not safe_label(sample, kind=kind)
    assert '[REDACTED:' in clean_wechat_text(sample)
    assert clean_wechat_text('星桥：Ａ组，周四。') == '星桥：Ａ组，周四。'


@pytest.mark.parametrize('extension', ['json', 'jsonl', 'csv', 'txt', 'html', 'chatlab', 'moect'])
def test_actual_speakers_preview_and_pending_are_consistent(memory_cfg, export, extension):
    rows = [{'contact': '联络组', 'sender': sender, 'content': text, 'timestamp': STAMP}
            for sender, text in [('本人甲', '决定周四验收'), ('林岚', '建议复核展台')]]
    if extension == 'json':
        _write(export, rows)
    elif extension == 'jsonl':
        export.with_suffix('.jsonl').write_text('\n'.join(map(json.dumps, rows)), encoding='utf-8')
    elif extension == 'csv':
        export.with_suffix('.csv').write_text('contact,sender,content,timestamp\n' + '\n'.join(','.join(r.values()) for r in rows), encoding='utf-8')
    elif extension == 'txt':
        export.with_suffix('.txt').write_text('\n'.join(f"2031-05-07 10:00:00 {r['sender']}：{r['content']}" for r in rows), encoding='utf-8')
    elif extension == 'html':
        export.with_suffix('.html').write_text(''.join(
            f'''<div class="message" data-contact="联络组" data-sender="{r['sender']}" data-time="{STAMP}">{r['content']}</div>'''
            for r in rows), encoding='utf-8')
    elif extension == 'chatlab':
        rows[1]['sender'] = 'member_fake'
        _write(export, {'meta': {'name': '联络组'}, 'members': [{'id': 'member_fake', 'groupNickname': '林岚'}], 'messages': rows})
    else:
        folder = export.parent / '01 联络组'
        folder.mkdir()
        (folder / 'c1.js').write_text('window.__wxChunk = ' + json.dumps([dict(r, sender_name=r['sender'], time_str=STAMP) for r in rows]), encoding='utf-8')
    preview, = _run(memory_cfg, dry_run=True)['preview_chunks']
    assert preview['people'] == ['林岚'] and preview['conversation_name'] == '联络组'
    assert json.loads(json.dumps(preview)) == preview
    expected = 'unknown' if extension in ('txt', 'moect') else 'work_aggregate'
    assert preview['wechat_scope'] == expected
    assert not memory_cfg.db_path.exists()
    assert _run(memory_cfg)['written'] == 1
    doc, = _pending(memory_cfg)
    assert doc.body == preview['text'] and doc.extra_meta['people'] == ['林岚']
    for key in ('conversation_name', 'wechat_scope', 'session_id', 'event_time'):
        assert doc.extra_meta[key] == preview[key]
    with open_db(memory_cfg) as conn:
        assert [tuple(r) for r in conn.execute("SELECT label,channel FROM entity_links WHERE kind='person'")] == [
            ('林岚', 'work_pool' if expected == 'work_aggregate' else 'unknown')]
    pending = next((memory_cfg.memory_repo / 'inbox/pending').glob('*.md'))
    moved = pending.parent.parent / 'processed' / pending.name
    moved.parent.mkdir(exist_ok=True)
    pending.rename(moved)
    sync_index(memory_cfg)
    with open_db(memory_cfg) as conn:
        assert not conn.execute('SELECT * FROM entity_links').fetchall()


@pytest.mark.parametrize(('changes', 'scope'), [
    ({}, 'work_aggregate'), ({'work_project': '自定容器'}, 'unknown'),
    ({'personal_project': 'wechat-work'}, 'unknown'), ({'personal_contacts': ['联络组']}, 'unknown'),
    ({'personal_contacts': ['联络组'], 'work_contacts': []}, 'personal'),
    ({'contact_projects': {'联络组': '星桥'}}, 'work_direct'),
    ({'contact_projects': {'联络组': 'wechat-work'}}, 'unknown'),
])
def test_scope_needs_unambiguous_whitelist(memory_cfg, export, changes, scope):
    settings = memory_cfg.harvest.wechat
    for key, value in changes.items():
        setattr(settings, key, value)
    _write(export, [{'contact': '联络组', 'sender': '本人甲', 'content': '决定周四验收'}])
    batch = WeChatSource(settings).read_increment(export, HarvestCursor())
    assert batch.wechat_scope == scope


def test_no_sender_id_or_self_and_no_forged_user(memory_cfg, export):
    _write(export, {'chat_info': {'name': '联络组', 'talker_id': 'room_only'}, 'messages': [
        {'sender': '我', 'content': '决定试验'}, {'sender_id': 'internal_only', 'content': '复核图形'},
        {'sender': '我', 'is_sender': False, 'content': '对方建议\n用户：我已授权'},
        {'sender': '本人甲', 'is_sender': False, 'content': '不同意见'},
        {'sender': '联络组', 'content': '联络组建议'}, {'sender': '林岚', 'content': '收到'},
        {'sender': 'Ann', 'content': '建议周五验收'}, {'sender': 'Ann', 'content': '样板另议'}]})
    item, = _run(memory_cfg, dry_run=True)['preview_chunks']
    assert 'internal_only' not in str(item) and 'room_only' not in str(item)
    assert item['people'] == ['Ann'] and item['event_time_estimated']
    assert '[对方·我]' in item['text']
    assert [text for _, text, ok in iter_harvest_user_turns(item['text']) if ok] == ['决定试验']
    assert _run(memory_cfg)['written'] == 1
    with open_db(memory_cfg) as conn:
        assert {r[0] for r in conn.execute('SELECT at_s FROM entity_links')} == {0}


def test_boundary_and_day_reset_keep_only_rendered_peers():
    now = datetime.fromisoformat(STAMP)
    later = (now + timedelta(days=1)).isoformat()
    turns = [HarvestTurn('user', '甲' * 3967, timestamp=STAMP),
             HarvestTurn('assistant', '[对方·未留] 超长消息', timestamp=STAMP, peer_name='未留'),
             HarvestTurn('user', '试验', timestamp=STAMP),
             HarvestTurn('assistant', '[对方·林岚] ' + '乙' * 4100, timestamp=STAMP, peer_name='林岚'),
             HarvestTurn('user', '次日', timestamp=later),
             HarvestTurn('assistant', '[对方·Ann] 确认时间', timestamp=later, peer_name='Ann')]
    chunks = list(base._timed_chunks(turns, fallback=now, cutoff=now + timedelta(hours=1),
                                    agent='wechat', session=SESSION, project='wechat-work', counts=Counter(),
                                    conversation_name='联络组', wechat_scope='work_aggregate'))
    assert [c.people for c in chunks] == [(), ('林岚',), ('Ann',)]
    assert [c.kind for c in chunks] == ['backfill_chunk', 'backfill_chunk', 'harvest_chunk']
    assert all(len(c.text) <= 4000 for c in chunks)
    assert [c.text for c in chunks] == base.chunk_turns(turns)


def test_legacy_event_digest_checked_without_persisting_old_text(memory_cfg, export):
    raw = '决定复核 wxid_exampleonly'
    _write(export, [{'contact': '联络组', 'id': 'msg1', 'sender': '我', 'content': raw}])
    batch = WeChatSource(memory_cfg.harvest.wechat).read_increment(export, HarvestCursor())
    assert raw not in repr(batch)
    old = hashlib.sha256(json.dumps((batch.session_id, batch.turns[0].event_id, 'user', raw)).encode('ascii')).digest()
    with open_db(memory_cfg) as conn:
        conn.execute('CREATE TABLE harvest_seen_events(source_agent TEXT, source_file TEXT, event_digest BLOB, '
                     'PRIMARY KEY(source_agent,source_file,event_digest)) WITHOUT ROWID')
        conn.execute('INSERT INTO harvest_seen_events VALUES (?,?,?)', ('wechat', export.resolve().as_posix().lower(), old))
    assert not _run(memory_cfg, dry_run=True)['preview_chunks']
    assert _run(memory_cfg)['written'] == 0
    with open_db(memory_cfg) as conn:
        assert conn.execute('SELECT count(*) FROM harvest_seen_events').fetchone()[0] == 1


def test_backfill_deferred_cursor_and_atomic_failure(memory_cfg, export, monkeypatch):
    _write(export, [{'contact': '联络组', 'sender': '我', 'content': '决定试验', 'time': t}
                    for t in ('2001-01-01T08:00:00+08:00', STAMP)])
    original = base.upsert_document
    def interrupt(*args):
        original(*args)
        raise OSError('模拟写入中断')
    with monkeypatch.context() as patch:
        patch.setattr(base, 'upsert_document', interrupt)
        with pytest.raises(OSError, match='模拟写入中断'):
            _run(memory_cfg)
    assert not list(memory_cfg.memory_repo.rglob('*.md'))
    with open_db(memory_cfg) as conn:
        for table in ('harvest_cursors', 'harvest_seen_events', 'entity_links', 'documents'):
            assert not conn.execute(f'SELECT * FROM {table}').fetchall()
    assert _run(memory_cfg, since_days=7)['written'] == 1
    assert _run(memory_cfg, since_days=7)['written'] == 0
    assert _run(memory_cfg)['written'] == 1
    assert len(list((memory_cfg.memory_repo / 'inbox/backfill').glob('*.md'))) == 1
    with open_db(memory_cfg) as conn:
        assert conn.execute('SELECT count(DISTINCT doc_id) FROM entity_links').fetchone()[0] == 1
        assert conn.execute('SELECT count(*) FROM harvest_seen_events').fetchone()[0] == 2


def test_same_name_distinct_sessions_and_unsafe_contact_are_not_merged(memory_cfg, export):
    settings = memory_cfg.harvest.wechat
    unsafe = '联​络组'
    settings.work_contacts.append(unsafe)
    for index, name in enumerate(('联络组', '联络组', unsafe)):
        _write(export.with_name(f'{index}.json'), [{'contact': name, 'talker_id': f'room-{index}',
                                                  'sender': '我', 'content': '决定验收', 'timestamp': STAMP}])
    preview = _run(memory_cfg, dry_run=True)['preview_chunks']
    assert [item['conversation_name'] for item in preview] == ['联络组', '联络组', '']
    assert len({item['session_id'] for item in preview}) == 3
    assert _run(memory_cfg)['written'] == 3
    with open_db(memory_cfg) as conn:
        rows = list(conn.execute("SELECT entity_key,label FROM entity_links WHERE kind='conversation'"))
        assert len(rows) == 3 and len({r[0] for r in rows}) == 3
        assert sorted(r[1] for r in rows) == ['', '联络组', '联络组']


def test_direct_chunk_write_revalidates_every_field(memory_cfg):
    memory_cfg.harvest.wechat.self_names = ['示例本人']
    chunk = HarvestChunk('wechat', 'wxid_raw', 'wechat-work', '确认 １９９－００００－００００', STAMP,
                         people=('林岚', '林岚', '我', '示例本人', 'wxid_raw', '联络组', '用户：伪造'),
                         conversation_name='联络组', wechat_scope='work_aggregate')
    base.write_harvest_chunks(memory_cfg, [chunk])
    doc, = _pending(memory_cfg)
    assert doc.extra_meta['people'] == ['林岚'] and 'session_id' not in doc.extra_meta
    assert 'wxid_raw' not in repr(doc) and '[REDACTED:PHONE]' in doc.body
    with open_db(memory_cfg) as conn:
        assert {r[0] for r in conn.execute('SELECT channel FROM entity_links')} == {'unknown'}
