"""周梦和月梦不能把微信沟通当作合并对象或核心证据。"""

import json
from datetime import date

import pytest

from personal_memory.dream.monthly import _MONTHLY
from personal_memory.dream.prompts import DreamSchemaError
from personal_memory.dream.weekly import _Batch, _Source, _WEEKLY, _episode_plan, _overview_prompt, _stage_a
from personal_memory.models import MemoryDocument
from personal_memory.storage.repo import upsert_daily_digest_with_bytes


def test_wechat_day_stays_marked_after_another_project_appends(memory_cfg):
    repo = memory_cfg.memory_repo
    day = '2031-05-07'
    upsert_daily_digest_with_bytes(repo, day, '星桥', '虚构沟通。', source_ids=['a'], wechat_context=True)
    doc, _, raw = upsert_daily_digest_with_bytes(repo, day, '月潮', '虚构进展。', source_ids=['b'])
    assert doc.extra_meta['wechat_context'] is True
    assert sorted(doc.extra_meta['source_refs'].values()) == [['a'], ['b']]
    assert b'\r' not in raw and not raw.startswith(b'\xef\xbb\xbf')


@pytest.mark.parametrize('period', [_WEEKLY, _MONTHLY])
def test_periodic_never_combines_or_cites_wechat_even_in_forged_batch(memory_cfg, period):
    repo = memory_cfg.memory_repo
    daily = []
    for day, label in [(1, 'wechat-work'), (2, 'wechat-personal'), (3, '星桥'), (4, '月潮')]:
        stamp = date(2031, 5, day)
        doc, _, raw = upsert_daily_digest_with_bytes(repo, stamp.isoformat(), label, f'虚构日志{day}。')
        if day == 3:
            doc.extra_meta['wechat_context'] = True
        daily.append(_Source(doc, raw, stamp))
    episodes = []
    for i, meta in enumerate([{}, {}, {}, {'wechat_scope': 'work_direct'}, {'route_card_id': 'proj_demo'},
                              {'conversation_name': '虚构沟通群'}]):
        doc = MemoryDocument(f'e{i}', f'episodic/e{i}.md', 'episodic', '样例', f'情景{i}', project='星桥', extra_meta=meta)
        episodes.append(_Source(doc, b'', date(2031, 5, 1 + 5 * i)))
    batches = _stage_a(episodes, 30000, '示例工作区', [], period)
    assert [[s.doc.id for s in batch.sources] for batch in batches] == [['e0', 'e1', 'e2']]
    prompt, evidence, count, _ = _overview_prompt(daily, [], [], episodes, [], date(2031, 5, 1),
                                                   date(2031, 5, 31), 30000, period)
    assert [s['id'] for s in json.loads(prompt)['daily']] == [daily[3].doc.id]
    assert count == 3 and set(evidence) == {'e0', 'e1', 'e2', daily[3].doc.id}
    forged = {'merged_episodic': [dict(title='汇总', content='合并', supersedes_ids=['e0', 'e3'])]}
    with pytest.raises(DreamSchemaError):
        _episode_plan(forged, _Batch('星桥', episodes, ''), '2031-05-31', set(), period)
