"""使用隔离仓、真实 SQLite 和跨进程锁验证周期任务与投影修复。"""

import json
import multiprocessing
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pytest

from personal_memory import cli
from personal_memory.config import PublishConfig
from personal_memory.dream import DreamLock, MockLLMClient
from personal_memory.dream import monthly, weekly
from personal_memory.dream.llm_client import DeepSeekClient
from personal_memory.index import open_db, sync_index
from personal_memory.index import indexer
from personal_memory.models import CHINA_TZ, MemoryDocument
from personal_memory.storage.git_ops import ensure_git_repo, run_git
from personal_memory.storage.markdown_io import atomic_write_text, serialize_document, sha256_text
from personal_memory.storage.repo import init_memory_repo, upsert_daily_digest_with_bytes


NOW = datetime(2030, 1, 20, 12, tzinfo=CHINA_TZ)
NARRATIVE = '试验小组依次核对了现场约束和可复用的证据，现在仍有部分工作等下一轮检查。' * 10
AUDIT_COLUMNS = ('task_type', 'window_start', 'window_end', 'stage', 'status_code', 'wait_seconds',
                 'estimated_tokens', 'settled_tokens', 'usage_unknown')


def _files(repo):
    return {p.relative_to(repo).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in repo.rglob('*') if p.is_file()}


def _rows(cfg, table):
    with open_db(cfg) as conn:
        return [dict(row) for row in conn.execute(f'SELECT * FROM {table} ORDER BY 1')]


def _card(cfg, name, *, bucket='episodic', status='active'):
    doc = MemoryDocument(name, f'{bucket}/{name}.md', bucket.split('/')[0], '虚构样本', '正文标记-虚构',
                         project='演示计划', status=status, extra_meta={'people': ['样本人物']})
    path = cfg.memory_repo / doc.rel_path
    atomic_write_text(path, serialize_document(doc))
    return path


def _hold_lock(repo, ready, release):
    with DreamLock(repo, purpose='harvest'):
        ready.set()
        assert release.wait(30)


def _replace_file(path, replacement):
    atomic_write_text(Path(path), replacement)


@contextmanager
def _holding_lock(repo):
    ctx = multiprocessing.get_context('spawn')
    ready, release = ctx.Event(), ctx.Event()
    holder = ctx.Process(target=_hold_lock, args=(repo, ready, release))
    holder.start()
    try:
        assert ready.wait(15)
        yield
    finally:
        release.set()
        holder.join(15)
        if holder.is_alive():
            holder.terminate()
            holder.join()
        assert holder.exitcode == 0


def _seed_index(cfg):
    paths = [_card(cfg, 'legacy'), _card(cfg, 'untouched', bucket='archive', status='archived')]
    sync_index(cfg)
    with open_db(cfg) as conn:
        conn.execute("INSERT INTO access_stats(doc_id,hit_count) VALUES('legacy',19)")
        conn.execute("INSERT INTO document_embeddings SELECT id,'fixture',1,x'01020304',content_sha256,'2030-01-01' "
                     "FROM documents WHERE id='legacy'")
        conn.execute("INSERT INTO harvest_cursors(source_agent,source_file,updated_at) VALUES('fixture','fixture','2030-01-01')")
        conn.execute('CREATE TABLE dream_fragment_failures (digest TEXT PRIMARY KEY, attempts INTEGER, reason TEXT)')
        conn.execute("INSERT INTO dream_fragment_failures VALUES('example',3,'fixture')")
    return paths


def test_v7_upgrade_preserves_index_and_accepts_old_daily_insert(memory_cfg):
    _seed_index(memory_cfg)
    tables = ('documents', 'access_stats', 'document_embeddings', 'entity_links', 'dream_fragment_failures', 'harvest_cursors')
    before = {table: _rows(memory_cfg, table) for table in tables}
    with sqlite3.connect(memory_cfg.db_path) as conn:
        cols = {row[1] for row in conn.execute('PRAGMA table_info(dream_runs)')}
        for name in AUDIT_COLUMNS:
            if name in cols:
                conn.execute(f'ALTER TABLE dream_runs DROP COLUMN {name}')
        conn.execute("ALTER TABLE dream_runs ADD COLUMN task_type TEXT NOT NULL DEFAULT 'dream'")
        conn.execute('PRAGMA user_version=7')
        conn.execute("INSERT INTO dream_runs(run_id,started_at,status,tokens_used) VALUES('v7','2030-01-01','success',13)")
    conn.close()
    for _ in range(2):
        with open_db(memory_cfg) as conn:
            assert conn.execute('PRAGMA user_version').fetchone()[0] == 8
    with open_db(memory_cfg) as conn:
        conn.execute("INSERT INTO dream_runs(run_id,started_at,status,tokens_used) VALUES('daily','2030-01-02','partial',7)")
    assert {table: _rows(memory_cfg, table) for table in tables} == before
    for row in _rows(memory_cfg, 'dream_runs'):
        assert row['tokens_used'] == {'v7': 13, 'daily': 7}[row['run_id']]
        assert [row[name] for name in AUDIT_COLUMNS] == ['dream', '', '', '', '', 0, 0, 0, 0]


def test_daily_retry_state_ignores_periodic_audits(memory_cfg):
    from personal_memory.dream.runner import _retry_state

    older = NOW.replace(day=18)
    recent = NOW.replace(day=19)
    with open_db(memory_cfg) as conn:
        conn.executemany("INSERT INTO dream_runs(run_id,started_at,finished_at,status,error_message) "
                         "VALUES(?,?,?,'failed','模型输出未通过校验')",
                         [(key, when.isoformat(), when.isoformat())
                          for key, when in [('older', older), ('recent', recent)]])
    expected = ([recent, older], {})
    assert _retry_state(memory_cfg, False, {}) == expected
    with open_db(memory_cfg) as conn:
        conn.executemany("INSERT INTO dream_runs(run_id,started_at,finished_at,status,task_type,error_message) "
                         "VALUES(?,?,?,?,?,?)",
                         [(task, NOW.isoformat(), NOW.isoformat(), status, task, message)
                          for task, status, message in [('weekly-dream', 'success', ''),
                                                        ('monthly-dream', 'failed', '模型输出未通过校验')]])
    assert _retry_state(memory_cfg, False, {}) == expected


def test_cli_retry_hash_selects_only_requested_pending_fragments(memory_cfg, capsys):
    cfg = memory_cfg
    digests = {}
    for key in ('one', 'two', 'other', 'history'):
        queue = 'backfill' if key == 'history' else 'pending'
        doc = MemoryDocument(key, f'inbox/{queue}/{key}.md', 'inbox', '虚构样本', '用户：试验样品已送达。',
                             project='fictional', source_agent='codex', created_at=NOW.isoformat(),
                             extra_meta={'kind': 'backfill_chunk' if queue == 'backfill' else 'harvest_chunk',
                                         'session_id': f'fixture-{key}'})
        path = cfg.memory_repo / doc.rel_path
        atomic_write_text(path, serialize_document(doc))
        digests[key] = sha256_text(path.read_text(encoding='utf-8'))
    before = _files(cfg.memory_repo)
    args = ['--repo', str(cfg.memory_repo), 'dream', '--dry-run', '--json']
    for key in ('one', 'two', 'one', 'history'):
        args.extend(('--retry-hash', digests[key]))
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['targeted_retry'] and result['retry_candidates'] == 2
    assert sorted([batch['prompt_summary']['fragments'][0]['id'] for batch in result['preview']]) == ['one', 'two']
    assert all(batch['fragment_count'] == 1 and batch['queue'] == 'pending' for batch in result['preview'])
    assert _files(cfg.memory_repo) == before


def test_weekly_cli_records_real_lock_timeout(memory_cfg, capsys):
    with _holding_lock(memory_cfg.memory_repo):
        assert cli.main(['--repo', str(memory_cfg.memory_repo), 'weekly-dream', '--wait-lock', '0.08', '--json']) == 1
        result = json.loads(capsys.readouterr().out)
        assert result['status'] == 'locked'
        row, = _rows(memory_cfg, 'dream_runs')
        assert (row['task_type'], row['status'], row['stage'], row['status_code']) == (
            'weekly-dream', 'locked', 'wait_lock', 'lock_timeout')
        assert row['wait_seconds'] > 0 and row['finished_at']
        assert (row['window_start'], row['window_end']) == (result['window_start'], result['window_end'])


def test_unwritable_audit_uses_atomic_redacted_log_without_business_lock(memory_cfg, monkeypatch):
    cfg = memory_cfg
    cfg.db_path.mkdir(parents=True)
    observed = []
    from personal_memory.storage import markdown_io

    original_replace = markdown_io.os.replace

    def replace_file(source, destination):
        if Path(destination).name.startswith('run-failure-'):
            observed.append((Path(source).parent == Path(destination).parent, Path(source).name.endswith('.tmp')))
        return original_replace(source, destination)

    monkeypatch.setattr(markdown_io.os, 'replace', replace_file)
    result = weekly.run_weekly_dream(cfg, now=NOW)
    assert result['status'] == 'failed' and result['status_code'] == 'audit_unavailable'
    report, = (cfg.memory_repo / 'logs').iterdir()
    assert observed == [(True, True)] and report.name.startswith('run-failure-weekly-dream-')
    assert not (cfg.memory_repo / '.index/dream.guard').exists()
    text = report.read_text(encoding='utf-8')
    assert all(value in text for value in ('weekly-dream', '2030-01-13', '2030-01-19', 'wait_lock', 'audit_unavailable'))
    assert str(cfg.memory_repo) not in text and 'Traceback' not in text


@pytest.mark.parametrize('run', [weekly.run_weekly_dream, monthly.run_monthly_dream])
def test_periodic_dry_run_does_not_even_create_index_or_logs(memory_cfg, run):
    before = list(memory_cfg.memory_repo.rglob('*'))
    result = run(memory_cfg, dry_run=True, now=NOW)
    assert result['status'] == 'dry_run'
    assert list(memory_cfg.memory_repo.rglob('*')) == before


@pytest.mark.parametrize(('name', 'days', 'end', 'first', 'module', 'entry'), [
    ('weekly', 7, '2030-01-10', '2030-01-04', weekly, 'run_weekly_dream'),
    ('monthly', 30, '2030-01-10', '2029-12-12', monthly, 'run_monthly_dream'),
])
def test_cli_historical_report_is_exact_and_idempotent(memory_cfg, capsys, monkeypatch, name, days, end, first, module, entry):
    cfg = memory_cfg
    repo = cfg.memory_repo
    init_memory_repo(cfg, init_git=False)
    _seed_index(cfg)
    _card(cfg, 'report-card', bucket='projects')
    for day in ('2029-12-11', '2029-12-12', '2030-01-03', '2030-01-04', end, '2030-01-11'):
        upsert_daily_digest_with_bytes(repo, day, 'fictional', f'覆盖验证 {day}')
    existing = repo / f'logs/2030-01-20-{name}-dream-report.md'
    atomic_write_text(existing, '正常报告不得覆盖')
    ensure_git_repo(repo)
    run_git(repo, 'add', '--', '.gitattributes', '.gitignore', 'config.toml', 'core', 'daily', 'episodic', 'projects', 'archive')
    run_git(repo, 'commit', '-m', '隔离复盘基线')
    targets = [repo.parent / name for name in ('fake-antigravity.md', 'fake-claude.md', 'fake-codex.md')]
    cfg.publish = PublishConfig(enabled=True, antigravity_rule_file=targets[0],
                                claude_rule_file=targets[1], codex_rule_file=targets[2])
    before = _files(repo)
    vectors = _rows(cfg, 'document_embeddings')
    summary = {f'{name}_narrative': NARRATIVE, 'project_updates': [{'project_id': 'report-card',
                'title': '禁止写入', 'content': '禁止写入'}], 'core_proposals': [{'target_file': 'profile.md'}]}
    client = MockLLMClient([(summary, 67)])
    real_run = getattr(module, entry)
    monkeypatch.setattr(module, entry, lambda _cfg, **kw: real_run(cfg, now=NOW, llm_client=client, **kw))
    args = ['--repo', str(repo), f'{name}-dream', '--days', str(days), '--end-date', end, '--report-only', '--json']
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result['window_start'], result['window_end']) == (first, end)
    assert result['report_path'] == f'logs/{first}_to_{end}-{name}-dream-report.md'
    assert result['changed_paths'] == [] and result['git_commit_sha'] is None and not result['core_proposals']
    prompt = json.loads(client.calls[0][1])
    dates = {row['date'] for row in prompt['daily']}
    assert dates == ({first, end} if name == 'weekly' else {first, '2030-01-03', '2030-01-04', end})
    text = (repo / result['report_path']).read_text(encoding='utf-8')
    assert f'{first} 至 {end}' in text and '仅复盘（历史窗口事后重构）' in text
    assert cli.main(args) == 0
    duplicate = json.loads(capsys.readouterr().out)
    assert duplicate['report_path'] == result['report_path'] and duplicate['model_calls'] == 0
    after = _files(repo)
    assert {key: value for key, value in after.items() if not key.startswith('.index/') and key != result['report_path']} == {
        key: value for key, value in before.items() if not key.startswith('.index/')}
    assert _rows(cfg, 'document_embeddings') == vectors and not any(path.exists() for path in targets)
    row, = [row for row in _rows(cfg, 'dream_runs') if row['status_code'] == 'ok']
    assert row['stage'] == 'report' and row['settled_tokens'] == 67 and row['estimated_tokens'] > 0


@pytest.mark.parametrize('report_only', [False, True])
@pytest.mark.parametrize(('status', 'stage', 'unknown'), [
    ('success', 'preflight', 0), ('partial', 'overview', 0), ('failed', 'apply', 0),
    ('running', 'report', 0), ('failed', 'overview', 1),
])
def test_periodic_replay_blocked_by_audit_even_without_report(memory_cfg, report_only, status, stage, unknown):
    cfg = memory_cfg
    with open_db(cfg) as conn:
        conn.execute('''INSERT INTO dream_runs(run_id,started_at,status,task_type,window_start,window_end,stage,usage_unknown)
                        VALUES('earlier','2030-01-20',?,'weekly-dream','2030-01-13','2030-01-19',?,?)''',
                     (status, stage, unknown))
    before = _files(cfg.memory_repo)
    model = MockLLMClient([])
    preview = weekly.run_weekly_dream(cfg, now=NOW, dry_run=True, report_only=report_only, llm_client=model)
    assert preview['status'] == 'dry_run' and _files(cfg.memory_repo) == before
    result = weekly.run_weekly_dream(cfg, now=NOW, report_only=report_only, llm_client=model)
    assert result['status'] == 'failed' and result['status_code'] == 'unsafe_replay'
    assert not model.calls and not result['report_path'] and not result['changed_paths']
    assert not (cfg.memory_repo / 'logs').exists()
    latest = next(row for row in _rows(cfg, 'dream_runs') if row['run_id'] != 'earlier')
    assert (latest['status_code'], latest['stage']) == ('unsafe_replay', 'preflight')
    assert latest['error_message'] and str(cfg.memory_repo) not in latest['error_message']


def test_periodic_replay_allows_safe_failure_and_other_windows(memory_cfg):
    cfg = memory_cfg
    with open_db(cfg) as conn:
        conn.executemany('''INSERT INTO dream_runs(run_id,started_at,status,task_type,window_start,window_end,stage)
                           VALUES(?,'2030-01-20',?,?,?,?,?)''', [
            ('locked', 'locked', 'weekly-dream', '2030-01-13', '2030-01-19', 'wait_lock'),
            ('rejected', 'failed', 'weekly-dream', '2030-01-13', '2030-01-19', 'validate'),
            ('monthly', 'success', 'monthly-dream', '2030-01-13', '2030-01-19', 'report'),
            ('older', 'success', 'weekly-dream', '2030-01-12', '2030-01-18', 'report'),
        ])
    client = MockLLMClient([({'weekly_narrative': NARRATIVE}, 10)])
    result = weekly.run_weekly_dream(cfg, now=NOW, report_only=True, llm_client=client)
    assert result['status'] == 'success' and len(client.calls) == 1


@pytest.mark.parametrize(('length', 'stage', 'code'), [
    (299, 'validate', 'invalid_output'), (300, 'report', 'ok'),
    (800, 'report', 'ok'), (801, 'validate', 'invalid_output'),
])
def test_narrative_boundaries_and_live_overview_audit(memory_cfg, length, stage, code):
    class InspectAudit(MockLLMClient):
        def complete(self, system_prompt, user_prompt):
            row, = _rows(memory_cfg, 'dream_runs')
            assert (row['status'], row['stage'], row['usage_unknown']) == ('running', 'overview', 1)
            assert row['estimated_tokens'] > 0 and row['settled_tokens'] == 0
            return super().complete(system_prompt, user_prompt)

    client = InspectAudit([({'weekly_narrative': '验' * length, 'project_merges': [],
                             'project_updates': [], 'core_proposals': []}, 11)])
    result = weekly.run_weekly_dream(memory_cfg, now=NOW, llm_client=client)
    row, = _rows(memory_cfg, 'dream_runs')
    assert (row['stage'], row['status_code'], row['settled_tokens'], row['usage_unknown']) == (stage, code, 11, 0)
    assert bool(result['report_path']) == (code == 'ok')


def test_unwritable_reports_are_audited_without_replacing_the_original(memory_cfg):
    logs = memory_cfg.memory_repo / 'logs'
    logs.write_text('虚构占位', encoding='utf-8')
    client = MockLLMClient([({'weekly_narrative': NARRATIVE}, 11)])
    result = weekly.run_weekly_dream(memory_cfg, now=NOW, llm_client=client, report_only=True)
    row, = _rows(memory_cfg, 'dream_runs')
    assert result['status'] == 'failed' and result['report_path'] is None
    assert (row['stage'], row['status_code'], row['settled_tokens']) == ('report', 'data_error', 11)
    assert logs.read_text(encoding='utf-8') == '虚构占位'


def test_unsettled_usage_and_validation_failure_leave_distinct_audit(memory_cfg, monkeypatch):
    cfg = memory_cfg
    monkeypatch.delenv(cfg.dream.api_key_env, raising=False)
    client = DeepSeekClient(cfg, transport=lambda _req, _timeout: b'{"usage":')
    cfg.dream.base_url = 'http://127.0.0.1:1/v1'
    assert weekly.run_weekly_dream(cfg, now=NOW, llm_client=client)['status'] == 'failed'
    assert weekly.run_weekly_dream(cfg, now=NOW, days=8,
                                   llm_client=MockLLMClient([('虚构原文', 21)]))['status'] == 'failed'
    by_stage = {row['stage']: row for row in _rows(cfg, 'dream_runs')}
    unknown, rejected = by_stage['overview'], by_stage['validate']
    assert unknown['usage_unknown'] == 1 and unknown['settled_tokens'] == 0 and unknown['estimated_tokens'] > 0
    assert rejected['usage_unknown'] == 0 and rejected['settled_tokens'] == 21
    assert '虚构原文' not in rejected['error_message'] and str(cfg.memory_repo) not in unknown['error_message']


@pytest.mark.parametrize('has_shm', [False, True])
def test_entity_preview_reads_committed_live_wal_without_checkpointing(memory_cfg, tmp_path, has_shm):
    cfg = memory_cfg
    _card(cfg, 'active', bucket='inbox/pending')
    sync_index(cfg)
    with open_db(cfg) as writer:
        writer.execute('PRAGMA wal_autocheckpoint=0')
        writer.execute("DELETE FROM entity_links WHERE doc_id='active'")
        # 模拟一个尚未 checkpoint 的稳定副本，分别保留和去掉 WAL 共享内存。
        # 活跃连接故意留在原仓，不需要在 Windows 上删除已打开的 shm。
        from dataclasses import replace
        snapshot = replace(cfg, memory_repo=tmp_path / 'wal-snapshot')
        shutil.copytree(cfg.memory_repo / 'inbox', snapshot.memory_repo / 'inbox')
        snapshot.index_dir.mkdir()
        for suffix in ('', '-wal', '-shm') if has_shm else ('', '-wal'):
            source = cfg.db_path.with_name(cfg.db_path.name + suffix)
            shutil.copyfile(source, snapshot.db_path.with_name(snapshot.db_path.name + suffix))
        before = _files(snapshot.index_dir)
        stats = indexer.audit_entity_links(snapshot)
        assert (stats['scanned'], stats['different'], stats['missing']) == (1, 1, 2)
        assert _files(snapshot.index_dir) == before
        original = _files(cfg.index_dir)
        assert indexer.audit_entity_links(cfg)['missing'] == 2
        assert _files(cfg.index_dir) == original


@pytest.mark.skipif(os.name != 'nt' or shutil.which('cscript.exe') is None, reason='Windows Script Host required')
@pytest.mark.parametrize(('arguments', 'python_kind', 'expected', 'recorded'), [
    (['fiction-private-argument'], None, 2, 'unknown'),
    (['weekly-dream', 'fiction-private-argument'], None, 2, 'weekly-dream'),
    (['monthly-dream'], None, 3, 'monthly-dream'),
    (['weekly-dream'], 'broken', 4, 'weekly-dream'),
    (['weekly-dream'], 'child', 3, None),
])
def test_hidden_launcher_records_only_own_startup_failures(tmp_path, arguments, python_kind, expected, recorded):
    project = tmp_path / 'fictional-project'
    scripts = project / 'scripts'
    scripts.mkdir(parents=True)
    wrapper = scripts / 'run_dream_hidden.vbs'
    shutil.copyfile(Path(__file__).resolve().parents[1] / 'scripts' / wrapper.name, wrapper)
    python = project / '.venv/Scripts/python.exe'
    if python_kind:
        python.parent.mkdir(parents=True)
        if python_kind == 'broken':
            python.write_bytes(b'not an executable')
        else:
            shutil.copyfile(sys.executable, python)
            shutil.copyfile(Path(sys.prefix) / 'pyvenv.cfg', python.parent.parent / 'pyvenv.cfg')
            module = project / 'personal_memory/cli.py'
            module.parent.mkdir()
            module.write_text('raise SystemExit(3)\n', encoding='utf-8')
    repo = tmp_path / 'fictional-memory'
    (repo / 'logs').mkdir(parents=True)
    env = os.environ | {'PERSONAL_MEMORY_REPO': str(repo), 'PYTHONPATH': str(project), 'PYTHONDONTWRITEBYTECODE': '1'}
    result = subprocess.run(['cscript.exe', '//B', '//NoLogo', str(wrapper), *arguments], env=env,
                            capture_output=True, timeout=30)
    assert result.returncode == expected
    files = list((repo / 'logs').iterdir())
    if recorded is None:
        assert not files
    else:
        log, = files
        assert log.name.startswith('launcher-failure-') and log.suffix == '.log'
        fields = dict(line.split('=', 1) for line in log.read_text(encoding='ascii').splitlines())
        assert fields.keys() == {'time', 'command', 'exit_code'}
        assert fields['command'] == recorded and fields['exit_code'] == str(expected)
        assert str(tmp_path) not in log.read_text(encoding='ascii') and 'fiction-private-argument' not in log.read_text(encoding='ascii')


def test_entity_command_repairs_only_edge_differences_and_is_repeatable(memory_cfg, capsys):
    cfg = memory_cfg
    _seed_index(cfg)
    untouched = ('documents', 'access_stats', 'dream_fragment_failures', 'harvest_cursors', 'document_embeddings')
    before = {table: _rows(cfg, table) for table in untouched}
    with open_db(cfg) as conn:
        # Simulate a legacy writer that left the documents row with no entity projection.
        conn.execute("DELETE FROM entity_links WHERE doc_id='legacy'")
        conn.execute("INSERT INTO entity_links(doc_id,kind,entity_key,label,channel) "
                     "VALUES('untouched','source_project','虚构多余','虚构多余','ordinary')")
    args = ['--repo', str(cfg.memory_repo), 'repair-entity-links', '--json']
    files_before = _files(cfg.memory_repo)
    with _holding_lock(cfg.memory_repo):
        assert cli.main(args) == 0
        output = capsys.readouterr().out
        preview = json.loads(output)
    files_after = _files(cfg.memory_repo)
    assert {k: v for k, v in files_after.items() if k != '.index/dream.guard'} == files_before
    assert (preview['scanned'], preview['different'], preview['missing'], preview['extra']) == (2, 2, 2, 1)
    assert preview['by_kind'] == {'person': {'missing': 1, 'extra': 0}, 'project': {'missing': 1, 'extra': 0},
                                  'source_project': {'missing': 0, 'extra': 1}}
    assert not any(text in output for text in ('样本人物', '正文标记', 'legacy', '虚构多余'))
    assert cli.main([*args, '--apply']) == 0
    assert json.loads(capsys.readouterr().out)['repaired'] == 2
    assert {table: _rows(cfg, table) for table in untouched} == before
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)['different'] == 0


@pytest.mark.parametrize('change_during_write', [False, True])
def test_entity_repair_skips_original_changed_by_another_process(memory_cfg, monkeypatch, change_during_write):
    cfg = memory_cfg
    path, _ = _seed_index(cfg)
    with open_db(cfg) as conn:
        conn.execute("DELETE FROM entity_links WHERE doc_id='legacy'")
    from personal_memory.dream import lock
    real_lock = lock.DreamLock

    def concurrent_edit():
        changed = path.read_text(encoding='utf-8').replace('样本人物', '更新人物')
        writer = multiprocessing.get_context('spawn').Process(target=_replace_file, args=(path, changed))
        writer.start()
        writer.join(15)
        if writer.is_alive():
            writer.terminate()
            writer.join()
        assert writer.exitcode == 0

    @contextmanager
    def interleave(repo, **kwargs):
        with real_lock(repo, **kwargs):
            concurrent_edit()
            yield

    real_write = indexer.write_entity_projection

    def write_edges(*args, **kwargs):
        real_write(*args, **kwargs)
        concurrent_edit()

    if change_during_write:
        monkeypatch.setattr(indexer, 'write_entity_projection', write_edges)
    else:
        monkeypatch.setattr(lock, 'DreamLock', interleave)
    result = indexer.repair_entity_links(cfg)
    assert result['different'] == 1 and result['skipped'] == 1 and result['repaired'] == 0
    assert '更新人物' in path.read_text(encoding='utf-8')
    assert {r['doc_id'] for r in _rows(cfg, 'entity_links')} == {'untouched'}
