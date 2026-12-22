"""微信存量迁移只使用临时私仓和合成的会话标识。"""

import hashlib
import json
import multiprocessing
import os
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import pytest

from personal_memory.cli import main
from personal_memory.config import load_config
from personal_memory.dream.lock import DreamLock
from personal_memory.index.db import open_db
from personal_memory.index.indexer import rebuild_index, record_access
from personal_memory.models import MemoryDocument
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file, serialize_document

STAMP = '2026-01-02T03:04:05+08:00'
WORK = '虚构标签甲'
PRIVATE = '虚构标签乙'
BODY = 'SYNTHETIC_BODY_42'
CMD = 'migrate-wechat-meta'


def _session(key):
    return 'wechat-' + hashlib.sha256(key.encode()).hexdigest()[:24]


def _export(root, key, label):
    row = {'talker_id': key, 'contact': label, 'timestamp': STAMP, 'content': BODY, 'is_sender': True}
    (root / 'exports' / f'{key}.json').write_text(json.dumps([row]), encoding='utf-8')


@pytest.fixture
def repo(tmp_path):
    (tmp_path / 'exports').mkdir()
    _export(tmp_path, 'sid-a', WORK)
    _export(tmp_path, 'sid-b', PRIVATE)
    (tmp_path / 'config.toml').write_text(
        f'[harvest.wechat]\nenabled=true\nexport_dir="{(tmp_path / "exports").as_posix()}"\n'
        f'work_contacts=["{WORK}"]\npersonal_contacts=["{PRIVATE}"]\n', encoding='utf-8')
    return tmp_path


def _cfg(repo):
    return load_config(repo / 'config.toml', repo)


def _run(repo, capsys, *args, code=0):
    rc = main(['--repo', str(repo), '--config', str(repo / 'config.toml'), *args, '--json'])
    out, err = capsys.readouterr()
    assert rc == code, (out, err)
    assert not any(value in out + err for value in (WORK, PRIVATE, BODY, str(repo), 'sid-a'))
    return json.loads(out)


def _write(repo, key, area='pending', *, sid='sid-a', project='wechat-work', refs=None, **extra):
    episode = area in ('episodic', 'archive')
    directory = area if episode else f'inbox/{area}'
    path = repo / directory / f'{key}.md'
    meta = {'event_time': STAMP, 'extension': {'unknown': [1, 'abc']}}
    if episode:
        meta.update(source_ids=refs, evidence_kind='summary')
    else:
        meta.update(session_id=_session(sid), kind='backfill_chunk' if area == 'backfill' else 'harvest_chunk')
    doc = MemoryDocument(id=key, rel_path=path.relative_to(repo).as_posix(), bucket=directory.split('/')[0],
                         project=project, source_agent='dream' if episode else 'wechat', body=BODY, title=WORK,
                         created_at=STAMP, updated_at=STAMP, extra_meta={**meta, **extra})
    atomic_write_text(path, serialize_document(doc))
    return path


def _read(repo, path):
    rel = path.relative_to(repo).as_posix()
    return parse_markdown_file(path, rel, rel.split('/')[0])


def _snapshot(root):
    return {p.relative_to(root): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
            for p in root.rglob('*')}


def test_audit_and_dry_run_do_not_touch_wal_files_or_lock(repo, capsys):
    for area in ('pending', 'processed', 'backfill', 'archive', 'episodic'):
        _write(repo, area, area, project='wechat-personal', refs=['processed'])
    db = _cfg(repo).db_path
    db.parent.mkdir()
    with closing(sqlite3.connect(db)) as conn:
        conn.execute('PRAGMA locking_mode=EXCLUSIVE')
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute('CREATE TABLE sentinel(v)')
        assert Path(str(db) + '-wal').exists() and not Path(str(db) + '-shm').exists()
        before = _snapshot(repo)
        audit = _run(repo, capsys, 'wechat-audit')
        assert audit['identities']['work'] == audit['identities']['personal'] == 1
        assert audit['documents']['inbox/pending']['project_mismatch'] == 1
        assert [v['missing_scope'] for v in audit['documents'].values()] == [1] * 5
        assert _run(repo, capsys, CMD)['planned'] == 1
        assert _snapshot(repo) == before


@pytest.mark.parametrize('bad', ['overlap', 'private', 'unlisted', 'missing'])
def test_bad_config_blocks_apply_before_creating_lock(repo, capsys, bad):
    _write(repo, 'fragment')
    path = repo / 'config.toml'
    text = path.read_text(encoding='utf-8')
    if bad == 'overlap':
        text = text.replace(f'personal_contacts=["{PRIVATE}"]', f'personal_contacts=["{WORK}"]')
    else:
        label = {'private': PRIVATE, 'unlisted': '虚构标签丙', 'missing': WORK}[bad]
        text += f'[harvest.wechat.contact_projects]\n"{label}"="synthetic"\n'
    path.write_text(text, encoding='utf-8')
    before = _snapshot(repo)
    assert _run(repo, capsys, 'wechat-audit')['config']['errors']
    assert _run(repo, capsys, CMD, '--apply', code=1)['status'] == 'invalid_config'
    assert before == _snapshot(repo)


@pytest.mark.parametrize('abbreviation', ['--app', '--allow-project', '--include-p', '--include-e'])
def test_write_authorizations_require_explicit_flags(repo, capsys, abbreviation):
    _write(repo, 'a')
    before = _snapshot(repo)
    code = main(['--repo', str(repo), '--config', str(repo / 'config.toml'), CMD, abbreviation])
    capsys.readouterr()
    assert code == 2 and before == _snapshot(repo)


def test_limit_move_scope_and_idempotence(repo, capsys):
    a = _write(repo, 'a', project='wechat-personal', wechat_scope='unknown')
    b = _write(repo, 'b', sid='sid-b', project='wechat-personal')
    c = _write(repo, 'c', 'backfill')
    d = _write(repo, 'd', 'processed')
    assert _run(repo, capsys, CMD, '--limit', '1', '--apply')['changed'] == 1
    doc, _ = _read(repo, a)
    assert doc.project == 'wechat-personal' and doc.extra_meta['wechat_scope'] == 'work_aggregate'
    assert doc.extra_meta['conversation_name'] == WORK and 'people' not in doc.extra_meta
    assert doc.extra_meta['extension'] == {'unknown': [1, 'abc']} and doc.extra_meta['event_time'] == STAMP
    assert doc.id == 'a' and doc.body == BODY
    assert 'wechat_scope' not in _read(repo, b)[0].extra_meta
    assert _run(repo, capsys, CMD, '--apply')['changed'] == 1
    assert _read(repo, b)[0].extra_meta['wechat_scope'] == 'personal'
    assert _run(repo, capsys, CMD, '--apply')['changed'] == 0
    assert _run(repo, capsys, CMD, '--apply', '--allow-project-move')['project_moves'] == 1
    assert _read(repo, a)[0].project == 'wechat-work'
    assert 'wechat_scope' not in _read(repo, c)[0].extra_meta
    assert _run(repo, capsys, CMD, '--scope', 'backfill', '--apply')['changed'] == 1
    assert 'wechat_scope' not in _read(repo, d)[0].extra_meta
    assert _run(repo, capsys, CMD, '--include-processed', '--scope', 'all', '--apply')['changed'] == 1
    assert _read(repo, d)[0].extra_meta['conversation_name'] == WORK
    assert _run(repo, capsys, CMD, '--scope', 'all', '--include-processed', '--apply')['changed'] == 0
    with open_db(_cfg(repo)) as conn:
        assert {r[0] for r in conn.execute('SELECT id FROM documents')} == {'a', 'b'}
        assert {r[0] for r in conn.execute('SELECT doc_id FROM entity_links')} == {'a', 'b'}


def test_moect_manifest_legacy_time_evidence_and_collision(repo, capsys):
    legacy = '虚构旧标签'
    config = repo / 'config.toml'
    config.write_text(config.read_text(encoding='utf-8').replace('/exports"', '/moect"'), encoding='utf-8')

    def export(key, name):
        folder = repo / 'moect' / key / f'0001 {legacy}'
        folder.mkdir(parents=True)
        manifest = {'application': 'Moect', 'version': '2.0.0', 'session': key, 'name': name, 'chunks': ['c000001.js']}
        (folder / 'index.html').write_text('<title>聊天记录</title><script>const manifest='
                                           + json.dumps(manifest) + ';</script>', encoding='utf-8')
        rows = [{'create_time': STAMP, 'text': BODY}]
        (folder / 'c000001.js').write_text('window.__wxChunk=' + json.dumps(rows) + ';', encoding='utf-8')

    export('sid-a', WORK)
    valid = _write(repo, 'legacy', sid=legacy)
    wrong = _write(repo, 'wrong-time', sid=legacy, event_time='2026-01-02T03:04:06+08:00')
    original = wrong.read_bytes()
    result = _run(repo, capsys, CMD, '--apply')
    assert result['changed'] == 1 and result['skipped']['missing_evidence'] == 1
    meta = _read(repo, valid)[0].extra_meta
    assert (meta['session_id'], meta['wechat_scope'], meta['conversation_name']) == (_session(legacy), 'work_aggregate', WORK)
    assert wrong.read_bytes() == original

    export('sid-b', PRIVATE)
    collision = _write(repo, 'collision', sid=legacy)
    original = collision.read_bytes()
    result = _run(repo, capsys, CMD, '--apply')
    assert result['identities']['conflict'] and result['changed'] == 0
    assert collision.read_bytes() == original


def test_no_guessing_from_title_old_project_or_conflicting_export(repo, capsys):
    _write(repo, 'missing', sid='sid-nonexistent')
    _write(repo, 'wrong-time', event_time='2025-12-01T00:00:01+08:00')
    _write(repo, 'estimated', event_time_estimated=True)
    _write(repo, 'conflicting', wechat_scope='personal')
    _write(repo, 'edited', conversation_name='虚构标签丙')
    assert _run(repo, capsys, CMD)['planned'] == 0
    _write(repo, 'ambiguous')
    _export(repo, 'sid-c', WORK)
    assert _run(repo, capsys, CMD, '--apply')['changed'] == 0


def _projection(cfg):
    with open_db(cfg) as conn:
        return [sorted(map(tuple, conn.execute('SELECT ' + query))) for query in (
            'id,rel_path,project,content_sha256,file_size FROM documents', '* FROM entity_links',
            '* FROM access_stats', '* FROM dream_fragment_failures', 'doc_id,title_raw,body_raw FROM documents_trigram')]


def test_failure_keys_follow_normalized_digest_and_rollback_exact_bytes(repo, capsys):
    cfg = _cfg(repo)
    paths = [_write(repo, f'p{n}', wechat_scope='unknown') for n in (1, 2, 3)]
    paths[0].write_bytes(b'\xef\xbb\xbf' + paths[0].read_bytes().replace(b'\n', b'\r\n'))
    original = [p.read_bytes() for p in paths]
    rebuild_index(cfg)
    record_access(cfg, 'p1')
    with open_db(cfg) as conn:
        conn.execute('CREATE TABLE dream_fragment_failures(digest TEXT PRIMARY KEY,attempts INTEGER,reason TEXT,held INTEGER)')
        for n, p in enumerate(paths, 1):
            conn.execute('INSERT INTO dream_fragment_failures VALUES(?,?,?,?)', (_read(repo, p)[1], n, f'r{n}', n == 3))
        conn.commit()
    initial = _projection(cfg)
    result = _run(repo, capsys, CMD, '--apply')
    manifest = repo / result['manifest']
    text = manifest.read_text(encoding='utf-8')
    assert all(secret not in text for secret in (WORK, BODY, 'sid-a', str(repo)))
    assert len(json.loads(text)['files']) == 3
    assert _run(repo, capsys, CMD, '--apply')['changed'] == 0
    migrated = _projection(cfg)
    assert migrated[2] == initial[2]
    assert migrated[3] == sorted((_read(repo, p)[1], n, f'r{n}', int(n == 3)) for n, p in enumerate(paths, 1))
    assert b'\r' not in paths[0].read_bytes() and paths[0].read_bytes().startswith(b'---\n')
    rebuild_index(cfg)
    assert _projection(cfg) == migrated
    before = _snapshot(repo)
    assert _run(repo, capsys, CMD, '--rollback', str(manifest))['planned'] == 3
    assert _snapshot(repo) == before
    assert _run(repo, capsys, CMD, '--rollback', str(manifest), '--apply')['changed'] == 3
    assert [p.read_bytes() for p in paths] == original
    assert _projection(cfg) == initial
    assert _run(repo, capsys, CMD, '--rollback', str(manifest), '--apply')['changed'] == 0


def test_human_change_survives_rollback_and_outside_manifest_is_refused(repo, capsys):
    path = _write(repo, 'manual')
    manifest = _run(repo, capsys, CMD, '--apply')['manifest']
    edited = path.read_bytes() + b'EDIT\n'
    path.write_bytes(edited)
    res = _run(repo, capsys, CMD, '--apply', '--rollback', manifest)
    assert res['conflicts'] == 1 and res['changed'] == 0 and path.read_bytes() == edited
    _run(repo, capsys, CMD, '--apply', '--rollback', '../foreign.json', code=1)


def test_episode_requires_all_originals_and_no_prior_links_or_corrections(repo, capsys):
    a = _write(repo, 'a', 'processed')
    _write(repo, 'b', 'processed')
    _write(repo, 'c', 'processed', sid='sid-b', project='wechat-personal')
    _write(repo, 'd', 'processed', wechat_scope='personal')
    valid = _write(repo, 'good', 'episodic', refs=['a', 'b'])
    bad = [_write(repo, key, 'episodic', refs=refs, **meta) for key, refs, meta in (
        ('mixed', ['a', 'c'], {}), ('conflict', ['a', 'd'], {}), ('missing', ['a', 'absent'], {}),
        ('prior', ['a'], {'related_ids': ['old']}), ('route', ['a'], {'route_card_id': 'old'}),
        ('edited', ['a'], {'evidence_kind': 'manual_correction'}), ('other', ['a'], {'project': 'business'}),
        ('wrong', ['a'], {'session_id': _session('sid-b')}), ('old', ['a'], {'source_projects': ['old']}))]
    bad.append(_write(repo, 'cold', 'archive', refs=['a']))
    originals = {p: p.read_bytes() for p in [a, *bad]}
    cfg = _cfg(repo)
    rebuild_index(cfg)
    assert _run(repo, capsys, CMD, '--apply', '--scope', 'all')['changed'] == 0
    res = _run(repo, capsys, CMD, '--apply', '--include-episodic')
    assert res['changed'] == 1
    doc, _ = _read(repo, valid)
    assert doc.extra_meta['wechat_scope'] == 'work_aggregate' and doc.extra_meta['conversation_name'] == WORK
    assert doc.project == 'wechat-work' and not doc.related_ids and 'route_card_id' not in doc.extra_meta
    assert all(p.read_bytes() == data for p, data in originals.items())
    with open_db(cfg) as conn:
        edges = sorted(map(tuple, conn.execute('SELECT * FROM entity_links')))
    rebuild_index(cfg)
    with open_db(cfg) as conn:
        assert sorted(map(tuple, conn.execute('SELECT * FROM entity_links'))) == edges


def test_processed_and_episode_same_batch_only_accept_own_verified_source_change(repo, capsys):
    source = _write(repo, 's', 'processed')
    card = _write(repo, 'episode', 'episodic', refs=['s'])
    original = [p.read_bytes() for p in (source, card)]
    result = _run(repo, capsys, CMD, '--apply', '--include-processed', '--include-episodic')
    assert result['planned'] == result['changed'] == 2 and result['conflicts'] == 0
    assert _run(repo, capsys, CMD, '--apply', '--rollback', result['manifest'])['changed'] == 2
    assert [p.read_bytes() for p in (source, card)] == original


def test_fallback_without_parallel_apis_and_no_path_identity(repo, capsys, monkeypatch):
    from personal_memory import config
    from personal_memory.harvest import wechat

    monkeypatch.delattr(wechat, 'scan_export_identities', raising=False)
    monkeypatch.delattr(config, 'validate_wechat_config', raising=False)
    _write(repo, 'valid')
    _write(repo, 'path-only', sid=WORK)
    (repo / 'exports' / f'{WORK}.json').write_text(json.dumps([{'timestamp': STAMP}]), encoding='utf-8')
    assert _run(repo, capsys, CMD)['planned'] == 1
    with (repo / 'config.toml').open('a', encoding='utf-8') as f:
        f.write(f'[harvest.wechat.contact_projects]\n"{PRIVATE}"="synthetic"\n')
    assert _run(repo, capsys, CMD, '--apply', code=1)['status'] == 'invalid_config'


def test_unindexed_manual_edit_and_duplicate_id_do_not_overwrite_index(repo, capsys):
    _write(repo, 's', 'processed')
    card = _write(repo, 'card', 'episodic', refs=['s'])
    cfg = _cfg(repo)
    rebuild_index(cfg)
    edited = card.read_bytes() + b'MANUAL_EDIT\n'
    card.write_bytes(edited)
    result = _run(repo, capsys, CMD, '--apply', '--include-episodic')
    assert result['changed'] == 0 and result['conflicts'] == 1
    assert card.read_bytes() == edited
    fragment = _write(repo, 'card')
    result = _run(repo, capsys, CMD, '--apply')
    assert result['changed'] == 0 and result['conflicts'] == 1
    assert 'wechat_scope' not in _read(repo, fragment)[0].extra_meta
    with open_db(cfg) as conn:
        assert conn.execute('SELECT rel_path FROM documents WHERE id="card"').fetchone()[0] == 'episodic/card.md'


def test_processed_duplicate_identity_field_cannot_authorize_an_episode(repo, capsys):
    source = _write(repo, 'duplicate', 'processed')
    source.write_bytes(source.read_bytes().replace(b'session_id:', b'session_id: invalid\nsession_id:'))
    card = _write(repo, 'ambiguous', 'episodic', refs=['duplicate'])
    assert _run(repo, capsys, CMD, '--apply', '--include-episodic')['changed'] == 0
    assert 'wechat_scope' not in _read(repo, card)[0].extra_meta


def test_audit_counts_protected_archive_project_difference_without_writing(repo, capsys):
    _write(repo, 'source', 'processed')
    archived = _write(repo, 'archived', 'archive', refs=['source'], project='wechat-personal')
    original = archived.read_bytes()
    assert _run(repo, capsys, 'wechat-audit')['documents']['archive']['project_mismatch'] == 1
    assert archived.read_bytes() == original


def test_linked_queue_cannot_redirect_an_apply(repo, capsys):
    path = _write(repo, 'untouched', 'backfill')
    original = path.read_bytes()
    link = repo / 'inbox' / 'pending'
    if os.name == 'nt':
        subprocess.run(['cmd.exe', '/d', '/c', 'mklink', '/J', str(link), str(path.parent)],
                       capture_output=True, check=True)
    else:
        link.symlink_to(path.parent, target_is_directory=True)
    try:
        _run(repo, capsys, CMD, '--apply', code=1)
        assert path.read_bytes() == original
    finally:
        if os.name == 'nt':
            link.rmdir()
        else:
            link.unlink()


@pytest.mark.parametrize('move', [False, True])
def test_custom_work_project_cannot_authorize_default_work_route(repo, capsys, move):
    from personal_memory.dream.routing import channel

    with (repo / 'config.toml').open('a', encoding='utf-8') as f:
        f.write('work_project="custom-pool"\n')
    paths = [_write(repo, key, project=project) for key, project in
             [('old', 'wechat-work'), ('other', 'wechat-personal'), ('custom', 'custom-pool')]]
    args = ['--allow-project-move'] if move else []
    originals = [p.read_bytes() for p in paths]
    assert _run(repo, capsys, CMD, *args)['planned'] == 0
    assert _run(repo, capsys, CMD, '--apply', *args)['changed'] == 0
    assert [p.read_bytes() for p in paths] == originals
    for path in paths:
        doc = _read(repo, path)[0]
        assert channel(doc.project, doc) == 'unknown'


def _crash_at_replace(repo, rollback, after):
    from personal_memory.harvest import wechat_migrate

    replace = wechat_migrate.atomic_write_bytes

    def interrupt(path, data):
        if after:
            replace(path, data)
        os._exit(41)

    wechat_migrate.atomic_write_bytes = interrupt
    wechat_migrate.migrate_wechat_meta(_cfg(repo), apply=True, rollback=rollback)


def _interrupt(repo, rollback=None, after=True):
    cfg = _cfg(repo)
    process = multiprocessing.get_context('spawn').Process(target=_crash_at_replace, args=(repo, rollback, after))
    process.start()
    process.join(20)
    assert process.exitcode == 41
    # 模拟共享锁超过陈旧时限，由真实 DreamLock 验证持有进程已退出并回收。
    lock = cfg.index_dir / 'dream.lock'
    state = json.loads(lock.read_text(encoding='utf-8'))
    lock.write_text(json.dumps(dict(state, started_at='2000-01-01T00:00:00+08:00')), encoding='utf-8')
    return repo / 'logs' / 'wechat-migration-pending.json'


def _held_fragment(repo):
    path = _write(repo, 's')
    path.write_bytes(b'\xef\xbb\xbf' + path.read_bytes().replace(b'\n', b'\r\n'))
    cfg = _cfg(repo)
    rebuild_index(cfg)
    with open_db(cfg) as conn:
        conn.execute('CREATE TABLE dream_fragment_failures(digest TEXT PRIMARY KEY, attempts INTEGER, '
                     'reason TEXT, held INTEGER, last_error TEXT)')
        conn.execute('INSERT INTO dream_fragment_failures VALUES(?,3,"pause",1,"synthetic-error")',
                     (_read(repo, path)[1],))
        conn.commit()
    return path


def _failures(cfg):
    with open_db(cfg) as conn:
        return {row[0]: tuple(row)[1:] for row in conn.execute('SELECT * FROM dream_fragment_failures')}


@pytest.mark.parametrize('rollback', [False, True])
@pytest.mark.parametrize('after', [False, True])
def test_interrupted_write_recovers_index_and_held_digest(repo, capsys, rollback, after):
    path = _held_fragment(repo)
    cfg = _cfg(repo)
    manifest = _run(repo, capsys, CMD, '--apply')['manifest'] if rollback else None
    source = _read(repo, path)[1]
    journal = _interrupt(repo, manifest, after)
    entry = json.loads(journal.read_text(encoding='utf-8'))
    target = entry['before_digest' if rollback else 'after_digest']
    doc, digest = _read(repo, path)
    assert digest == (target if after else source)
    assert (doc.extra_meta.get('wechat_scope') == 'work_aggregate') == (after != rollback)
    held = (3, 'pause', 1, 'synthetic-error')
    # 在恢复命令启动之前，从另一个连接验证双键均已提交并保留整行。
    assert _failures(cfg) == {source: held, target: held}
    assert _run(repo, capsys, CMD, '--apply', '--scope', 'backfill')['changed'] == 0
    assert _failures(cfg) == {digest: held}
    with open_db(cfg) as conn:
        assert conn.execute('SELECT content_sha256 FROM documents WHERE id="s"').fetchone()[0] == digest


@pytest.mark.parametrize('damage', ['wrong_source', 'wrong_target', 'missing_source', 'edited_file'])
def test_recovery_refuses_unproven_mapping_without_touching_failures(repo, capsys, damage):
    path = _held_fragment(repo)
    cfg = _cfg(repo)
    source = _read(repo, path)[1]
    journal = _interrupt(repo)
    other = _write(repo, 'unrelated', sid='sid-b')
    unrelated = _read(repo, other)[1]
    with open_db(cfg) as conn:
        conn.execute('INSERT INTO dream_fragment_failures VALUES(?,3,"pause",1,"synthetic-error")', (unrelated,))
        if damage == 'missing_source':
            conn.execute('DELETE FROM dream_fragment_failures WHERE digest=?', (source,))
        conn.commit()
    entry = json.loads(journal.read_text(encoding='utf-8'))
    if damage == 'wrong_source':
        entry.update(before_digest=unrelated, before_sha256=unrelated)
    elif damage == 'wrong_target':
        entry['after_digest'] = unrelated
    elif damage == 'edited_file':
        path.write_bytes(path.read_bytes() + b'EDIT\n')
    journal.write_text(json.dumps(entry), encoding='utf-8')
    before = _failures(cfg), path.read_bytes(), journal.read_bytes()
    _run(repo, capsys, CMD, '--apply', '--scope', 'backfill', code=1)
    assert (_failures(cfg), path.read_bytes(), journal.read_bytes()) == before


@pytest.mark.parametrize('after', [False, True])
def test_sql_guard_recovers_without_external_journal_and_rejects_replay(repo, capsys, after):
    path = _held_fragment(repo)
    cfg = _cfg(repo)
    journal = _interrupt(repo, after=after)
    staged = journal.read_bytes()
    # 模拟双写已提交但尚未写出 JSON，或清理 JSON 后最终事务尚未提交。
    journal.write_bytes(b'{}\n')
    digest = _read(repo, path)[1]
    assert _run(repo, capsys, CMD, '--apply', '--scope', 'backfill')['changed'] == 0
    expected = {digest: (3, 'pause', 1, 'synthetic-error')}
    assert _failures(cfg) == expected
    journal.write_bytes(staged)
    _run(repo, capsys, CMD, '--apply', '--scope', 'backfill', code=1)
    assert _failures(cfg) == expected and journal.read_bytes() == staged


def test_distinct_failure_histories_are_never_merged_or_cleared(repo, capsys):
    path = _write(repo, 'collision')
    cfg = _cfg(repo)
    before = _read(repo, path)[1]
    manifest = _run(repo, capsys, CMD, '--apply')['manifest']
    after = _read(repo, path)[1]
    _run(repo, capsys, CMD, '--apply', '--rollback', manifest)
    rows = [(before, 1, 'a'), (after, 3, 'b')]
    with open_db(cfg) as conn:
        conn.execute('CREATE TABLE dream_fragment_failures(digest TEXT PRIMARY KEY,attempts INTEGER,reason TEXT)')
        conn.executemany('INSERT INTO dream_fragment_failures VALUES(?,?,?)', rows)
        conn.commit()
    result = _run(repo, capsys, CMD, '--apply')
    assert result['conflicts'] == 1 and result['changed'] == 0
    assert _read(repo, path)[1] == before
    with open_db(cfg) as conn:
        assert sorted(map(tuple, conn.execute('SELECT * FROM dream_fragment_failures'))) == sorted(rows)


def test_forged_rollback_digest_cannot_move_an_unrelated_failure(repo, capsys):
    path = _write(repo, 'p')
    manifest = repo / _run(repo, capsys, CMD, '--apply')['manifest']
    current = path.read_bytes()
    batch = json.loads(manifest.read_text(encoding='utf-8'))
    batch['files'][0]['after_digest'] = 'a' * 64
    manifest.write_text(json.dumps(batch), encoding='utf-8')
    _run(repo, capsys, CMD, '--apply', '--rollback', str(manifest), code=1)
    assert path.read_bytes() == current


def test_malformed_frontmatter_does_not_starve_limit_or_leak(repo, capsys):
    bad = _write(repo, 'a')
    bad.write_bytes(bad.read_bytes().replace(b'id: a', b'id: a\nid: a'))
    good = _write(repo, 'b')
    report = _run(repo, capsys, CMD, '--limit', '1', '--apply')
    assert report['changed'] == 1 and report['conflicts'] == 1
    assert 'wechat_scope' not in _read(repo, bad)[0].extra_meta
    assert _read(repo, good)[0].extra_meta['wechat_scope'] == 'work_aggregate'


def test_manual_card_change_reported_by_git_is_protected_even_if_index_was_rebuilt(repo, capsys, monkeypatch):
    from personal_memory.storage import git_ops

    _write(repo, 'source', 'processed')
    card = _write(repo, 'changed', 'episodic', refs=['source'])
    edited = card.read_bytes() + b'EDIT\n'
    card.write_bytes(edited)
    rebuild_index(_cfg(repo))
    # 隔离 Git 工作树状态，测试不创建真实提交或暂存区。
    (repo / '.git').mkdir()
    monkeypatch.setattr(git_ops, 'git_worktree_status', lambda root: {'episodic/changed.md': ' M'})
    result = _run(repo, capsys, CMD, '--apply', '--include-episodic')
    assert result['changed'] == 0 and card.read_bytes() == edited


def test_no_business_reassignment_and_protected_files_and_cursor_unchanged(repo, capsys):
    cfg = _cfg(repo)
    source = _write(repo, 'direct')
    targets = [repo / area / 'fixture.md' for area in ('core', 'proposals', 'projects')]
    for index, path in enumerate(targets):
        atomic_write_text(path, f'---\nid: protect{index}\nproject: synthetic\n---\n{BODY}\n')
    protected = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in targets}
    with (repo / 'config.toml').open('a', encoding='utf-8') as f:
        f.write(f'[harvest.wechat.contact_projects]\n"{WORK}"="synthetic"\n')
    cursor = ('wechat', 'file', 12, 34, 56, STAMP)
    with open_db(cfg) as conn:
        conn.execute('INSERT INTO harvest_cursors VALUES(?,?,?,?,?,?)', cursor)
        conn.commit()
    assert _run(repo, capsys, CMD, '--apply', '--allow-project-move')['project_moves'] == 0
    doc, _ = _read(repo, source)
    assert doc.extra_meta['wechat_scope'] == 'work_direct' and doc.project == 'wechat-work'
    assert all((p.read_bytes(), p.stat().st_mtime_ns) == before for p, before in protected.items())
    with open_db(cfg) as conn:
        assert list(map(tuple, conn.execute('SELECT * FROM harvest_cursors'))) == [cursor]


def _hold_lock(repo, ready, release):
    with DreamLock(repo):
        ready.set()
        release.wait(30)


def test_other_process_lock_blocks_apply_only(repo, capsys):
    path = _write(repo, 'locked')
    context = multiprocessing.get_context('spawn')
    ready, release = context.Event(), context.Event()
    process = context.Process(target=_hold_lock, args=(repo, ready, release))
    process.start()
    try:
        assert ready.wait(15)
        assert _run(repo, capsys, CMD)['planned'] == 1
        assert _run(repo, capsys, CMD, '--apply', code=1)['status'] == 'locked'
        assert 'wechat_scope' not in _read(repo, path)[0].extra_meta
    finally:
        release.set()
        process.join(15)
    assert process.exitcode == 0
