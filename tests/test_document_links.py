"""使用临时数据仓测试链接迁移、查找和响应预算。"""

import json
import sqlite3
import struct

from personal_memory.dream.llm_client import MockLLMClient
from personal_memory.dream.runner import run_dream
from personal_memory.index import open_db, sync_index
from personal_memory.mcp_server.tools import _estimate_tokens, memory_read, memory_write
from personal_memory.models import MemoryDocument
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file, serialize_document
from personal_memory.storage.repo import write_inbox_note
from personal_memory.ui.server import build_overview, read_doc


def _note(cfg, key, title=None, body="虚构正文。", **meta):
    rel = meta.pop("rel_path", f"episodic/{key}.md")
    doc = MemoryDocument(key, rel, "episodic", title or key, body, **meta)
    atomic_write_text(cfg.memory_repo / rel, serialize_document(doc))
    return doc


def test_v3_migration_preserves_stats_and_vectors_and_backfills_edges(memory_cfg):
    cfg = memory_cfg
    _note(cfg, "旧卡", "试验旧卡")
    _note(cfg, "新卡", "试验新卡", body="见 [[旧卡]]。")
    sync_index(cfg)
    blob = struct.pack("<f", 1)
    with sqlite3.connect(cfg.db_path) as conn:
        conn.execute("DROP TABLE IF EXISTS document_links")
        conn.execute("PRAGMA user_version = 3")
        conn.execute("INSERT INTO access_stats(doc_id, hit_count) VALUES ('旧卡', 7)")
        conn.execute("""INSERT INTO document_embeddings
                        SELECT id, '虚构模型', 1, ?, content_sha256, updated_at FROM documents WHERE id = '旧卡'""", (blob,))
        old_stats = conn.execute("SELECT rowid, * FROM access_stats").fetchall()
        old_vectors = conn.execute("SELECT rowid, * FROM document_embeddings").fetchall()
    with open_db(cfg) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 6
        assert conn.execute("SELECT DISTINCT file_mtime_ns FROM documents").fetchone()[0] == -1
    assert sync_index(cfg)["upserted"] == 0
    with open_db(cfg) as conn:
        assert [tuple(row) for row in conn.execute("SELECT rowid, * FROM access_stats")] == old_stats
        assert [tuple(row) for row in conn.execute("SELECT rowid, * FROM document_embeddings")] == old_vectors
        assert [tuple(row) for row in conn.execute("SELECT src_id, dst_id, link_type FROM document_links")] == [
            ("新卡", "旧卡", "wikilink"),
        ]


def test_links_resolve_aliases_paths_titles_and_refresh_on_target_change(memory_cfg):
    from personal_memory.index.links import extract_wikilinks, get_document_links

    cfg = memory_cfg
    _note(cfg, "甲", "甲卡", "[[甲]] [[乙#详情|别名]] [[episodic/丙]] [[合并决定]] [[重复标题]]\n"
                            "`[[行内假链接]]` 和 ``含 ` 的 [[多反引号假链接]]``\n"
                            "```md\n[[围栏假链接]]\n```\n~~~\n[[波浪围栏假链接]]\n~~~",
          related_ids=["甲", "乙", "不存在", "乙"], supersedes=["丁", "甲"])
    _note(cfg, "乙", "重复标题", updated_at="2026-06-02T10:00:00+08:00")
    _note(cfg, "丙的编号", "重复标题", rel_path="episodic/丙.md", updated_at="2026-06-03T10:00:00+08:00")
    _note(cfg, "丁", "合并决定", updated_at="2026-06-01T10:00:00+08:00")
    assert extract_wikilinks("[[文档#章节|别名]] `[[忽略]]` \\[[转义]]") == ["文档"]
    sync_index(cfg)
    with open_db(cfg) as conn:
        links = get_document_links(conn, "甲")
        assert [(row["id"], row["link_type"]) for row in links["outgoing"]] == [
            ("丙的编号", "wikilink"), ("乙", "related"), ("丁", "wikilink"),
        ]
        assert [row["id"] for row in links["supersedes"]] == ["丁"]
        assert [row["id"] for row in get_document_links(conn, "乙")["backlinks"]] == ["甲"]
        assert [row["id"] for row in get_document_links(conn, "丁")["superseded_by"]] == ["甲"]
        assert not links["backlinks"] and not links["superseded_by"]
    (cfg.memory_repo / "episodic/丁.md").unlink()
    _note(cfg, "戊", "合并决定")
    sync_index(cfg)
    with open_db(cfg) as conn:
        links = get_document_links(conn, "甲")
        assert {row["id"] for row in links["outgoing"]} == {"丙的编号", "乙", "戊"}
        assert links["supersedes"] == []


def test_mcp_read_adds_compact_links_without_using_body_budget(memory_cfg, monkeypatch):
    from personal_memory.mcp_server import tools

    cfg = memory_cfg
    targets = [_note(cfg, f"参考{n}", "虚构参考标题" * 4) for n in range(6)]
    body = "保留原始材料供后续核对。" * 45
    note = memory_write(cfg, "episodic", "合并说明", body,
                        related_ids=[f" {targets[0].id} ", "", targets[0].id, *(doc.id for doc in targets[1:])])
    doc, _ = parse_markdown_file(cfg.memory_repo / note["rel_path"], note["rel_path"], "episodic")
    assert doc.related_ids == [target.id for target in targets]
    full = memory_read(cfg, note["id"])
    assert len(full["links"]["outgoing"]) == 6 and full["content"] == body
    assert set(full["links"]["outgoing"][0]) == {"id", "rel_path", "title", "link_type"}
    capped = {**full, "links": {**full["links"], "outgoing": full["links"]["outgoing"][:1]}}
    budget = _estimate_tokens(capped)
    monkeypatch.setattr(tools, "_READ_MAX_TOKENS", budget)
    clipped = memory_read(cfg, note["id"])
    assert _estimate_tokens(clipped) <= budget
    assert clipped["content"] == body and clipped["links"] == capped["links"]


def test_mcp_read_does_not_clip_emoji_body_even_without_links(memory_cfg):
    body = "🙂" * 3000
    note = _note(memory_cfg, "表情正文", body=body)
    payload = memory_read(memory_cfg, note.id)
    assert payload["content"] == body
    assert not any(payload.get("links", {}).values())


def test_mcp_read_preserves_oversized_legacy_title(memory_cfg):
    title = "虚构旧标题" * 1400
    note = _note(memory_cfg, "旧标题", title, "旧正文完整保留。")
    payload = memory_read(memory_cfg, note.id)
    assert payload["title"] == title and payload["content"] == "旧正文完整保留。"
    assert not any(payload.get("links", {}).values())


def test_wikilinks_ignore_fences_nested_in_quotes_and_lists():
    from personal_memory.index.links import extract_wikilinks

    body = (
        "> > ~~~md\n> > [[双层引用里的代码]]\n> > ~~~\n> > [[双层引用里的正文]]\n\n"
        "- 四层列表\n  - 子项\n    - ```md\n      [[列表里的代码]]\n      ```\n      [[列表里的正文]]\n\n"
        "> - ~~~\n>   [[引用列表里的代码]]\n>   ~~~\n>   [[引用列表里的正文]]\n\n"
        "- > ```md\n  > [[列表引用里的代码]]\n  > ```\n  > [[列表引用里的正文]]\n\n"
        "> ```md\n> [[没有闭合的引用代码]]\n\n[[引用外的正文]]"
    )
    assert extract_wikilinks(body) == [
        "双层引用里的正文", "列表里的正文", "引用列表里的正文", "列表引用里的正文", "引用外的正文",
    ]


def test_wikilink_after_blank_paragraph_is_not_swallowed_by_backticks():
    from personal_memory.index.links import extract_wikilinks

    text = "这段只有一个 `\n\n[[下一段真链接]] 和 `正常行内代码`\n\n> 另一个 `\n>\n> [[引用新段真链接]] 和 `行内`"
    assert extract_wikilinks(text) == ["下一段真链接", "引用新段真链接"]


def test_batch_upsert_refreshes_only_affected_edges(memory_cfg):
    from personal_memory.index import transaction, upsert_document
    from personal_memory.index.links import get_document_links

    cfg = memory_cfg
    _note(cfg, "无关目标")
    _note(cfg, "无关来源", body="见 [[无关目标]]。")
    _note(cfg, "先存在的引用", body="见 [[后写标题]]，另见 [[重名标题]]。", related_ids=["后写目标"])
    _note(cfg, "原先唯一", title="重名标题")
    sync_index(cfg)
    with open_db(cfg) as conn:
        conn.execute("CREATE TEMP TABLE deleted_link_sources(src_id TEXT)")
        conn.execute("""CREATE TEMP TRIGGER track_link_deletions AFTER DELETE ON document_links
                         BEGIN INSERT INTO deleted_link_sources VALUES (old.src_id); END""")
        with transaction(conn):
            for key, title, body in [("后写目标", "后写标题", "另见 [[无关目标]]。"),
                                     ("新增重名", "重名标题", "虚构正文。")]:
                doc = _note(cfg, key, title, body)
                path = cfg.memory_repo / doc.rel_path
                parsed, digest = parse_markdown_file(path, doc.rel_path, doc.bucket)
                upsert_document(conn, parsed, digest, path.stat().st_mtime_ns)
        assert conn.execute("SELECT COUNT(*) FROM deleted_link_sources WHERE src_id = '无关来源'").fetchone()[0] == 0
        assert [row["id"] for row in get_document_links(conn, "先存在的引用")["outgoing"]] == ["后写目标"]
        assert [row["id"] for row in get_document_links(conn, "后写目标")["outgoing"]] == ["无关目标"]


def test_sync_refreshes_affected_sources_once_after_batch(memory_cfg):
    from personal_memory.index.links import get_document_links

    cfg = memory_cfg
    _note(cfg, "unrelated", body="[[stable]]")
    _note(cfg, "stable")
    _note(cfg, "source", body="[[改名]] [[重名]]", related_ids=["added"], supersedes=["removed"])
    _note(cfg, "first", title="重名")
    _note(cfg, "removed")
    sync_index(cfg)
    with open_db(cfg) as conn:
        conn.execute("CREATE TEMP TABLE old_edges(src TEXT, dst TEXT)")
        conn.execute("""CREATE TEMP TRIGGER track_edges AFTER DELETE ON document_links
                        BEGIN INSERT INTO old_edges VALUES (old.src_id, old.dst_id); END""")
        (cfg.memory_repo / "episodic/removed.md").unlink()
        _note(cfg, "added", title="改名")
        _note(cfg, "second", title="重名")
        sync_index(cfg, conn=conn)
        assert [tuple(r) for r in conn.execute("SELECT * FROM old_edges ORDER BY dst")] == [
            ("source", "first"), ("source", "removed"),
        ]
        assert [r["id"] for r in get_document_links(conn, "source")["outgoing"]] == ["added"]
        assert [r["id"] for r in get_document_links(conn, "added")["backlinks"]] == ["source"]
        assert not get_document_links(conn, "source")["supersedes"]


def test_daily_dream_admits_only_related_ids_in_prompt_and_still_in_repo(memory_cfg):
    cfg = memory_cfg
    kept = _note(cfg, "现场记录", "现场记录", project="展馆")
    removed = _note(cfg, "临时卡", "临时卡", project="展馆")
    _note(cfg, "外部项目卡", "外部项目卡", project="演练")
    source, _ = write_inbox_note(cfg.memory_repo, "整理展馆", "已核对展馆的现场记录。", project="展馆")

    class RemovingClient(MockLLMClient):
        def complete(self, system_prompt, user_prompt):
            assert kept.id in {item["id"] for item in json.loads(user_prompt)["active_memories"]}
            (cfg.memory_repo / removed.rel_path).unlink()
            return super().complete(system_prompt, user_prompt)

    response = {"project_updates": [], "core_proposals": [], "discarded_count": 0,
                "episodic_items": [{"title": "现场检查结论", "content": "虚构结论。", "project": "展馆",
                                   "source_ids": [source.id],
                                   "related_ids": [kept.id, kept.id, removed.id, "外部项目卡", "模型编造"]}]}
    report = run_dream(cfg, skip_harvest=True, llm_client=RemovingClient([(response, 20)]))
    assert report["status"] == "success", report
    rel, = report["created"]
    doc, _ = parse_markdown_file(cfg.memory_repo / rel, rel, "episodic")
    assert doc.related_ids == [kept.id]


def test_ui_detail_and_overview_include_additive_fields(memory_cfg):
    cfg = memory_cfg
    a = _note(cfg, "展馆图", "展馆图")
    b = _note(cfg, "展馆说明", "路线说明", body="见 [[展馆图]]。")
    doc = read_doc(cfg, b.rel_path)["doc"]
    assert doc["relations"]["related"] == []
    assert doc["links"]["outgoing"] == [{"id": a.id, "rel_path": a.rel_path, "title": a.title,
                                           "bucket": "episodic", "status": "active", "link_type": "wikilink"}]
    assert build_overview(cfg)["embedding"] == {"enabled": False, "provider": "local",
        "model": "BAAI/bge-small-zh-v1.5", "embedded_count": 0, "total_docs": 2}
