"""隔离仓中的日梦对账、证据、渠道和调度回归。"""

import json
from datetime import datetime

import pytest

from personal_memory.dream import run_dream
from personal_memory.dream import llm_client
from personal_memory.dream.llm_client import MockLLMClient, estimate_prompt_tokens
from personal_memory.dream.prompts import DreamSchemaError, bind_evidence, build_user_prompt, parse_dream_output
from personal_memory.dream.routing import build_catalog
from personal_memory.dream.runner import _make_batch
from personal_memory.index import open_db
from personal_memory.models import CHINA_TZ, MemoryDocument
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file, serialize_document, sha256_text

NOW = datetime(2032, 3, 8, 12, tzinfo=CHINA_TZ)
SESSION = 'wechat-' + 'a' * 24


def source(key='a', text='云帆展馆项目，样品已送达。', *, scope=None, session=SESSION, day=6, history=False, project=None):
    queue = 'backfill' if history else 'pending'
    stamp = f'2032-03-{day:02}T10:00:00+08:00'
    meta = dict(kind='backfill_chunk' if history else 'harvest_chunk', event_time=stamp, session_id=session)
    if scope:
        meta['wechat_scope'] = scope
    return MemoryDocument(key, f'inbox/{queue}/{key}.md', 'inbox', '虚构展馆',
                          '<!-- harvest-turns:v2 -->\n用户：' + text,
                          source_agent='wechat' if scope else 'codex', created_at=stamp, extra_meta=meta,
                          project=project or {'work_aggregate': 'wechat-work', 'personal': 'wechat-personal',
                                              'unknown': 'wechat-personal'}.get(scope, '云帆展馆'))


def save(cfg, doc):
    path = cfg.memory_repo / doc.rel_path
    atomic_write_text(path, serialize_document(doc))
    return path


def result(*ids, **fields):
    return dict(episodic_items=[dict(title='样品', content='样品已送达。', source_ids=list(ids)) | fields],
                project_updates=[], core_proposals=[], discarded_ids=[], discarded_count=0)


def run(cfg, *replies, **options):
    client = MockLLMClient((reply, 41) for reply in replies)
    report = run_dream(cfg, llm_client=client, skip_harvest=True, now=NOW, **options)
    return report, [[f['id'] for f in json.loads(user)['fragments']] for _, user in client.calls]


class _BatchSequenceClient:
    tokens_used = 0

    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.calls = []

    def complete(self, system_prompt, user_prompt):
        prompt = json.loads(user_prompt)
        self.calls.append(prompt)
        outcome = next(self.outcomes)
        self.tokens_used += 41
        if isinstance(outcome, BaseException):
            raise outcome
        return result(*(fragment['id'] for fragment in prompt['fragments']))


def _service_error(message):
    return llm_client._ServiceError(message)


def test_service_json_failure_keeps_batch_and_continues_to_later_batches(memory_cfg):
    paths = [save(memory_cfg, source(key, day=day)) for key, day in zip('abc', (6, 7, 8), strict=True)]
    client = _BatchSequenceClient([
        None,
        _service_error('做梦服务未返回完整的 JSON 内容。'),
        None,
    ])

    report = run_dream(memory_cfg, llm_client=client, skip_harvest=True, now=NOW)

    assert len(client.calls) == 3
    assert report['status'] == 'partial' and report['inbox_consumed'] == 2
    assert not paths[0].exists() and paths[1].exists() and not paths[2].exists()
    with open_db(memory_cfg) as db:
        row = db.execute('SELECT attempts, reason FROM dream_fragment_failures').fetchone()
    assert tuple(row) == (1, 'service_json')
    assert report['failed_batches'][0]['code'] == 'service_json'


@pytest.mark.parametrize(('message', 'batch_count', 'expected_calls'), [
    ('做梦服务无法确认用量，已停止本轮请求。', 3, 1),
    ('做梦服务网络异常。', 3, 1),
    ('HTTP 429 限流', 3, 1),
    ('做梦服务未返回完整的 JSON 内容。', 4, 3),
])
def test_service_failures_stop_before_budget_is_burned(memory_cfg, message, batch_count, expected_calls):
    for index in range(batch_count):
        save(memory_cfg, source(chr(ord('a') + index), day=6 + index))
    error_count = 3 if 'JSON' in message else 1
    client = _BatchSequenceClient([_service_error(message)] * error_count)

    report = run_dream(memory_cfg, llm_client=client, skip_harvest=True, now=NOW)

    assert len(client.calls) == expected_calls
    assert report['status'] == 'failed' and report['inbox_consumed'] == 0
    assert len(report['failed_batches']) == expected_calls


@pytest.mark.parametrize('project_size', [7, 13])
def test_named_project_batches_are_capped_at_six_fragments(memory_cfg, project_size):
    for index in range(project_size):
        save(memory_cfg, source(f'part-{index}', day=6))

    report = run_dream(memory_cfg, dry_run=True, now=NOW)

    assert [batch['fragment_count'] for batch in report['preview']] == [6] * (project_size // 6) + ([project_size % 6] if project_size % 6 else [])


@pytest.mark.parametrize('code', ['wechat_update', 'wechat_link', 'reserved_top', 'discard_overlap',
                                  'preference_evidence', 'wechat_preference', 'personal_claim',
                                  'quote_mismatch', 'temporary_supersession'])
def test_nine_rejections_are_audited_without_consuming_the_source(memory_cfg, code):
    doc = source(text='这次先试纸样。', scope=None if code in ('preference_evidence', 'temporary_supersession') else 'personal')
    path = save(memory_cfg, doc)
    original = path.read_bytes()
    answer = result('a')
    item = answer['episodic_items'][0]
    if code == 'wechat_update':
        answer['project_updates'] = [item.copy()]
    elif code == 'wechat_link':
        item['related_ids'] = ['card']
    elif code == 'reserved_top':
        answer['project'] = doc.project
    elif code == 'discard_overlap':
        answer.update(discarded_ids=['a'], discarded_count=1)
    elif code in ('preference_evidence', 'wechat_preference'):
        item['content'] = '默认选纸样。'
    elif code == 'personal_claim':
        item['tags'] = ['用户偏好纸样']
    elif code == 'quote_mismatch':
        item.update(evidence_kind='user_quote', content='先试纸样。')
    else:
        item['supersedes_ids'] = ['old']
    report, sent = run(memory_cfg, answer)
    assert report['status'] == 'failed' and sent == [['a']]
    assert path.read_bytes() == original and not any(report[k] for k in ('created', 'processed', 'updated', 'daily', 'proposals'))
    with open_db(memory_cfg) as db:
        assert tuple(db.execute('SELECT attempts, reason FROM dream_fragment_failures').fetchone()) == (1, code)
    failure, = report['failed_batches']
    assert (failure['code'], failure['sent'], failure['tokens_used']) == (code, True, 41)
    assert (report['attempted_batches'], report['attempted_fragments']) == (1, 1)
    morning = (memory_cfg.memory_repo / report['report_path']).read_text('utf-8')
    assert code in morning and '这次先试纸样' not in morning


@pytest.mark.parametrize('scope', [None, 'personal', 'unknown', 'work_aggregate', 'work_direct'])
@pytest.mark.parametrize('candidate', [True, False])
def test_actual_prompt_examples_parse_and_obey_local_permissions(scope, candidate):
    doc = source('片1', scope=scope)
    card = MemoryDocument('proj_demo', 'projects/demo.md', 'projects', '展馆', '样品', project='云帆展馆', updated_at=NOW.isoformat())
    directory = build_catalog([(card, '')], now=NOW, excluded=()) if candidate else None
    batch = _make_batch(doc.project, ((doc, ''),), [], {}, catalog=directory)
    system = batch.system_prompt
    assert batch.input_tokens == estimate_prompt_tokens(system, batch.prompt)
    assert '输出顶层禁止' in system and 'project' in system
    examples = [json.loads(line) for line in system.splitlines() if line.startswith('{')]
    assert len(examples) == 3
    routed = scope == 'work_aggregate' and candidate
    assert ('route_ref' in system + batch.prompt) == routed
    assert bool(json.loads(batch.prompt).get('known_projects')) == routed
    if scope:
        assert scope in system and 'supersedes_ids' in system and 'related_ids' in system
    for example in examples:
        parsed = parse_dream_output(example, scoped_project=doc.project, batch_ids=['片1', '片2'], routes=batch.routes)
        assert 'project' not in example
        if scope:
            assert not parsed['core_proposals']
            assert all(not row['supersedes_ids'] and not row.get('related_ids') for row in parsed['episodic_items'])
            bind_evidence(parsed, [doc, source('片2', scope=scope)], routes=batch.routes)
    assert sorted(len(x['discarded_ids']) for x in examples) == [0, 1, 2]
    assert any(x['project_updates'] for x in examples) == (scope in (None, 'work_direct'))
    assert any(x['core_proposals'] for x in examples) == (scope is None)
    assert any('route_ref' in row for x in examples for row in x['episodic_items']) == routed


def test_discard_ids_control_count_and_coverage():
    answer = result('a')
    del answer['discarded_count']
    answer['discarded_ids'] = ['b']
    assert parse_dream_output(answer, batch_ids=['a', 'b'])['discarded_count'] == 1
    for change in [dict(discarded_count=0), dict(discarded_count=True), dict(discarded_count=None),
                   dict(discarded_ids=['b', 'b']), dict(discarded_ids=['a', 'b']), dict(discarded_ids=[]),
                   dict(discarded_ids=['foreign'])]:
        with pytest.raises(DreamSchemaError):
            parse_dream_output(answer | change, batch_ids=['a', 'b'])


def test_channel_batches_and_cross_session_evidence(memory_cfg):
    for key, scope in zip('abcde', ['work_direct', 'personal', 'unknown', 'work_aggregate', None], strict=True):
        save(memory_cfg, source(key, scope=scope, project='云帆展馆' if key != 'd' else 'wechat-work'))
    preview, _ = run(memory_cfg, dry_run=True)
    assert sorted(b['fragment_count'] for b in preview['preview']) == [1] * 5
    for scope in ('personal', 'unknown', 'work_direct', None):
        docs = [source(scope=scope), source('b', scope=scope, session='wechat-' + 'b' * 24)]
        with pytest.raises(DreamSchemaError, match='会话'):
            bind_evidence(parse_dream_output(result('a', 'b'), batch_ids=['a', 'b']), docs)


def test_refs_bind_only_complete_redacted_turns_and_check_lengths():
    text = '我选择纸样。' + '补充说明。' * 130 + '末句保留。'
    doc = source(text=text)
    prompt = json.loads(build_user_prompt(doc.project, [doc], []))
    row, = prompt['user_utterances']
    assert row['ref'] == 'U1' and '…' in row['content']
    answer = result('a', content='U1', evidence_kind='user_quote')
    parsed = parse_dream_output(answer, batch_ids=['a'])
    bind_evidence(parsed, [doc])
    assert parsed['episodic_items'][0]['content'] == text
    for bad in (source(text='字' * 8001), source(text='未完，'), source(text='撤回刚才的说法。')):
        with pytest.raises(DreamSchemaError):
            bind_evidence(parse_dream_output(answer, batch_ids=['a']), [bad])
    for body in ['用户（分片）：我选择纸样。', '助手：我选择纸样。', '用户：<environment_context>说明</environment_context>我选择纸样。']:
        bad = source()
        bad.body = '<!-- harvest-turns:v2 -->\n' + body
        assert not any('ref' in row for row in json.loads(build_user_prompt('', [bad], []))['user_utterances'])
        with pytest.raises(DreamSchemaError):
            bind_evidence(parse_dream_output(answer, batch_ids=['a']), [bad])


def test_proposal_refs_are_paired_distinct_and_local():
    docs = [source(text='我喜欢纸样。'), source('b', '我喜欢纸质样本。', session='second')]
    answer = result('a')
    proposal = dict(title='样品', reason='两次说明', target_file='preferences.md', suggested_markdown='喜欢纸质样本。',
                    source_ids=['a', 'b'], user_quotes=['U1', 'U2'])
    answer['core_proposals'] = [proposal]
    parsed = parse_dream_output(answer, batch_ids=['a', 'b'])
    bind_evidence(parsed, docs)
    assert parsed['core_proposals'][0]['user_quotes'] == ['我喜欢纸样。', '我喜欢纸质样本。']
    for refs in (['U2', 'U1'], ['U1', 'U3'], ['U1', 'U1']):
        with pytest.raises(DreamSchemaError):
            bind_evidence(parse_dream_output(answer | dict(core_proposals=[proposal | dict(user_quotes=refs)]),
                                             batch_ids=['a', 'b']), docs)
    for other in (source('b', '我喜欢纸质样本。'), source('b', '我' + '字' * 400, session='third')):
        with pytest.raises(DreamSchemaError):
            bind_evidence(parse_dream_output(answer, batch_ids=['a', 'b']), [docs[0], other])


@pytest.mark.parametrize('text', ['默认重试次数为 3。', '默认缓存容量为 16 MB。', '默认并发数为 4。', '默认批大小为 8。'])
def test_config_defaults_do_not_hide_personal_claims(text):
    docs = [source(scope='personal')]
    bind_evidence(parse_dream_output(result('a', content=text), batch_ids=['a']), docs)
    for bad in ('用户' + text, text + '默认选纸样。', text + '用户习惯看纸样。', '我默认配置为纸质样本。'):
        with pytest.raises(DreamSchemaError):
            bind_evidence(parse_dream_output(result('a', content=bad), batch_ids=['a']), docs)


@pytest.mark.parametrize('scope', ['personal', None])
@pytest.mark.parametrize('claim', ['默认配置为纸质样本', '默认配置为先发邮件', '系统默认先发邮件。',
                                   '默认设置为纸质样本。', '默认并发数为 3 份纸质样本。',
                                   '默认端口为先发邮件。', '默认编码为纸质样本。', '默认重试次数为 3，默认选纸样。'])
def test_ambiguous_defaults_cannot_use_unrelated_user_turns(scope, claim):
    docs = [source(scope=scope, text='展馆已收到样品。')]
    with pytest.raises(DreamSchemaError, match='默认偏好'):
        bind_evidence(parse_dream_output(result('a', content=claim), batch_ids=['a']), docs)


@pytest.mark.parametrize('text', ['系统默认端口是 8021。', '默认超时为 30 秒。', '默认编码为 UTF-8。',
                                  '默认缓存时长为 30 分钟，默认连接数为 12。'])
def test_concrete_engineering_defaults_pass_without_preference_evidence(text):
    bind_evidence(parse_dream_output(result('a', content=text), batch_ids=['a']), [source(scope='personal')])


def test_backfill_skips_only_fully_held_dates_and_preserves_every_byte(memory_cfg):
    path = save(memory_cfg, source(history=True))
    older = save(memory_cfg, source('b', day=4, history=True))
    original, expected = path.read_bytes(), older.read_bytes()
    bad = result('a') | dict(project='forbidden')
    for _ in range(3):
        report, sent = run(memory_cfg, bad, backfill_days=1)
        assert sent == [['a']] and not report['processed'] and older.read_bytes() == expected
    same = save(memory_cfg, source('c', history=True))
    report, sent = run(memory_cfg, result('c'), backfill_days=1)
    assert sent == [['c']] and not same.exists() and older.exists()
    report, sent = run(memory_cfg, result('b'), backfill_days=1)
    assert sent == [['b']] and report['backfill_consumed'] == 1 and not older.exists()
    assert report['held_count'] == 1 and report['held_fragments'][0]['queue'] == 'backfill'
    assert not report['failed_batches'] and report['rejected_fragments'] == 0
    assert path.read_bytes() == original and (memory_cfg.memory_repo / report['processed'][0]).read_bytes() == expected
    morning = (memory_cfg.memory_repo / report['report_path']).read_text('utf-8').split('## 续跑记录')[-1]
    assert '预先暂停未发送' in morning and '实际尝试：1 批 / 1 片' in morning and '校验退回：0 批 / 0 片' in morning


def test_hash_retry_never_widens_or_duplicates_and_preserves_queues(memory_cfg):
    files = {k: save(memory_cfg, source(k, history=k == 'd')) for k in 'abcd'}
    originals = {k: p.read_bytes() for k, p in files.items()}
    hashes = {k: sha256_text(raw.decode('utf-8-sig')) for k, raw in originals.items()}
    for _ in range(3):
        run(memory_cfg, *([{}] * 3), include_backfill=False)
    fresh = save(memory_cfg, source('e'))
    selected = [hashes[k] for k in 'aabd']
    report, sent = run(memory_cfg, result('a'), {}, retry_hashes=selected, retry_held=True)
    assert sent == [['a'], ['b']] and not report['retry_held']
    assert report['attempted_fragments'] == report['attempted_batches'] == 2
    assert report['rejected_fragments'] == report['rejected_batches'] == 1
    assert not files['a'].exists() and (memory_cfg.memory_repo / report['processed'][0]).read_bytes() == originals['a']
    assert all(files[k].read_bytes() == originals[k] for k in 'bcd') and fresh.exists()
    with open_db(memory_cfg) as db:
        counts = dict(db.execute('SELECT digest, attempts FROM dream_fragment_failures'))
        assert counts[hashes['b']] == 4 and counts[hashes['c']] == 3
    for selection in ([], [hashes['a']], [hashes['b'][:10]]):
        assert run(memory_cfg, retry_hashes=selection)[1] == []


def test_single_retry_cannot_escape_same_session_retraction(memory_cfg):
    path = save(memory_cfg, source(text='我喜欢纸样。'))
    other = save(memory_cfg, source('b', '撤回刚才的说法。'))
    digest = sha256_text(path.read_text('utf-8'))
    report, sent = run(memory_cfg, result('a', content='U1', evidence_kind='user_quote'), retry_hashes=[digest])
    assert sent == [['a']] and '撤回' in report['error_message']
    assert path.exists() and other.exists() and not report['processed']


@pytest.mark.parametrize('session', [SESSION, 'wechat-' + 'b' * 24])
@pytest.mark.parametrize('quote', ['U1', '我喜欢纸样。'])
def test_retry_checks_backfill_retraction_without_sending_it(memory_cfg, session, quote):
    path = save(memory_cfg, source(text='我喜欢纸样。', scope='personal'))
    other = save(memory_cfg, source('b', '撤回刚才的说法。', history=True, day=7, scope='personal', session=session))
    before = path.read_bytes(), other.read_bytes()
    digest = sha256_text(path.read_text('utf-8'))
    report, sent = run(memory_cfg, result('a', content=quote, evidence_kind='user_quote'),
                       retry_hashes=[digest], include_backfill=False, backfill_days=1)
    assert sent == [['a']] and other.read_bytes() == before[1] and not report['backfill_consumed']
    if session == SESSION:
        assert report['status'] == 'failed' and '撤回' in report['error_message']
        assert path.read_bytes() == before[0] and not report['processed'] and not report['created']
    else:
        assert report['status'] == 'success' and report['inbox_consumed'] == 1


@pytest.mark.parametrize('outcome', ['success', 'rejected', 'no_match'])
def test_retry_syncs_only_its_documents_and_never_runs_decay(memory_cfg, monkeypatch, outcome):
    from personal_memory.dream import runner
    from personal_memory.index import sync_index

    path = save(memory_cfg, source())
    sync_index(memory_cfg)
    untouched = save(memory_cfg, source('b', '其他会话的未索引原片。', session='other'))
    digest = sha256_text(path.read_text('utf-8'))

    def forbidden(*args, **kwargs):
        pytest.fail('定向重试触发了全库同步或沉降')

    for name in ('sync_index', 'run_decay', '_decay', 'sync_embeddings_best_effort'):
        monkeypatch.setattr(runner, name, forbidden)
    report, sent = run(memory_cfg, {} if outcome == 'rejected' else result('a'),
                       retry_hashes=[] if outcome == 'no_match' else [digest])
    assert sent == ([] if outcome == 'no_match' else [['a']])
    assert not report['archived'] and untouched.exists()
    with open_db(memory_cfg) as db:
        indexed = {row[0] for row in db.execute('SELECT rel_path FROM documents')}
    if outcome == 'success':
        assert report['status'] == 'success' and len(report['created']) == 1
        assert indexed == set(report['created']) and not path.exists()
    else:
        assert path.exists() and indexed == {'inbox/pending/a.md'}


def test_redacted_ref_survives_storage_but_never_copies_a_secret(memory_cfg):
    path = save(memory_cfg, source(text='我选择纸样。password=fiction-only-value'))
    original = path.read_bytes()
    report, _ = run(memory_cfg, result('a', evidence_kind='user_quote', content='U1'))
    rel, = report['created']
    card, _ = parse_markdown_file(memory_cfg.memory_repo / rel, rel, 'episodic')
    assert 'fiction-only-value' not in card.body and '[REDACTED:SECRET]' in card.body
    assert (memory_cfg.memory_repo / report['processed'][0]).read_bytes() == original


def test_retry_normalizes_bom_and_crlf_and_does_not_harvest(memory_cfg):
    path = save(memory_cfg, source())
    digest = sha256_text(path.read_text('utf-8'))
    original = b'\xef\xbb\xbf' + path.read_bytes().replace(b'\n', b'\r\n')
    path.write_bytes(original)
    client = MockLLMClient([(result('a'), 41)])
    report = run_dream(memory_cfg, now=NOW, llm_client=client, retry_hashes=[digest.upper()],
                       harvest_fn=lambda *args, **kwargs: pytest.fail('定向重试不得收割'))
    assert report['status'] == 'success' and report['attempted_fragments'] == 1
    assert (memory_cfg.memory_repo / report['processed'][0]).read_bytes() == original


def test_tight_budget_is_not_a_validation_failure(memory_cfg):
    path = save(memory_cfg, source(history=True))
    memory_cfg.dream.max_tokens_per_run = 300
    report, sent = run(memory_cfg)
    assert not sent and path.exists() and not report['attempts']
    assert report['rejected_batches'] == report['attempted_batches'] == 0
    assert not report['failed_batches'][0]['sent']
    with open_db(memory_cfg) as db:
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='dream_fragment_failures'").fetchone()
