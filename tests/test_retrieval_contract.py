"""同一隔离仓内核对普通搜索、前瞻和项目开场交付的依据。"""

import pytest

from personal_memory.index.indexer import rebuild_index
from personal_memory.mcp_server import tools
from personal_memory.mcp_server.activation import activate_memories
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file, serialize_document
from personal_memory.storage.repo import write_inbox_note


@pytest.mark.parametrize("agent", ["client", "harvest", "harvest-client", "harvest client"])
def test_explicit_writes_are_visible_regardless_of_source_name(memory_cfg, agent):
    project = "绘本馆"
    topic = "借阅凭据"
    note = tools.memory_write(memory_cfg, "inbox", "新决定", "借阅凭据统一改用电子版。",
                              project=project, source_agent=agent)
    stored, _ = parse_markdown_file(memory_cfg.memory_repo / note["rel_path"], note["rel_path"], "inbox")
    assert stored.source_agent == agent
    ordinary = tools.memory_search(memory_cfg, topic, project=project)
    focused = activate_memories(memory_cfg, "办理借书", topic, project=project)
    opening = tools.memory_bootstrap(memory_cfg, project=project, project_only=True)
    for entries in (focused["hits"], opening["recent_project_decisions"], ordinary["hits"]):
        assert [(entry["id"], entry.get("source_kind")) for entry in entries] == [(note["id"], "explicit_note")]


def test_historical_harvest_name_is_not_promoted_by_kind_alone(memory_cfg):
    doc, path = write_inbox_note(memory_cfg.memory_repo, "借阅凭据", "借阅凭据改用纸质版。",
                                 project="绘本馆", kind="harvest_chunk")
    doc.extra_meta["kind"] = "explicit_note"
    atomic_write_text(path, serialize_document(doc))
    assert not activate_memories(memory_cfg, "借阅凭据", "", project="绘本馆")["hits"]
    assert not tools.memory_bootstrap(memory_cfg, project="绘本馆", project_only=True)["recent_project_decisions"]


@pytest.mark.parametrize("with_correction", [False, True])
def test_rebuilt_index_keeps_current_choice_despite_old_value_question(memory_cfg, with_correction):
    cfg = memory_cfg
    scope = {"project": "档案馆"}
    tools.memory_write(cfg, "episodic", "归档", "归档文件装订用订书钉。", **scope)
    note = tools.memory_write(cfg, "inbox", "更换材料", "归档文件装订以后只用夹条。", **scope)
    if with_correction:
        fixed = tools.memory_correct(cfg, note["id"], "supersede", new_content="改用线装。")
        expected, value = fixed["replacement_id"], "线装"
    else:
        expected, value = note["id"], "夹条"
    tools.memory_write(cfg, "inbox", "特殊情况", "归档文件装订改用胶装。\n这批用完就恢复原样。", **scope)
    tools.memory_write(cfg, "inbox", "其他馆", "归档文件装订只用骑马钉。", project="资料室")
    rebuild_index(cfg)
    question = "归档文件装订还是用订书钉吗"
    replies = [tools.memory_search(cfg, question, **scope), activate_memories(cfg, question, "", **scope),
               activate_memories(cfg, "整理档案", question, **scope)]
    opening = tools.memory_bootstrap(cfg, project_only=True, **scope)
    first = [reply["hits"][0] for reply in replies] + [opening["recent_project_decisions"][0]]
    assert [hit["id"] for hit in first] == [expected] * 4
    for hit in first:
        text = hit["snippet"] if "snippet" in hit else hit["summary"]
        assert value in text and "订书钉" not in text and "胶装" not in text
        if with_correction:
            assert "夹条" not in str(hit)
