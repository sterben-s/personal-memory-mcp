"""验证中文双路召回、索引一致性与冷层隔离。"""

import math
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from personal_memory.config import AppConfig
from personal_memory.index import (
    build_fts_query,
    count_pending_proposals,
    delete_document,
    get_access_stats,
    get_document_row,
    list_active_projects,
    list_core_documents,
    open_db,
    rebuild_index,
    record_access,
    search_memories,
    sync_index,
    tokenize_text,
    transaction,
    upsert_document,
)
from personal_memory.index import indexer
from personal_memory.models import MemoryDocument
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file, serialize_document
from personal_memory.storage.repo import append_core_proposal, reactivate_archived_doc


def _write_doc(
    cfg: AppConfig, doc_id: str, title: str, body: str, *, bucket: str = "episodic", **meta
) -> Path:
    """按测试指定的层级写入独立 Markdown 文档。"""
    directory = "inbox/pending" if bucket == "inbox" else bucket
    doc = MemoryDocument(doc_id, f"{directory}/{doc_id}.md", bucket, title, body, **meta)
    path = cfg.memory_repo / doc.rel_path
    atomic_write_text(path, serialize_document(doc))
    return path


@pytest.fixture
def search_corpus(memory_cfg: AppConfig) -> AppConfig:
    """准备二十篇中英混合活跃文档与额外的隔离样本。"""
    notes = [
        ("labels", "终端标签打印离线队列", "仓库标签打印使用持久化队列，断网后等待重试。"),
        ("market", "样品选品", "按售出率测试需求，建立 Excel SKU 复盘表。"),
        ("speech", "语音识别 paraformer-v2", "转录录音并输出 ASR 时间戳。"),
        ("sqlite", "SQLite WAL 并发", "数据库事务并行，设置 busy_timeout。"),
        ("quote", "访客口令", '终端记录产品代号 Lantern"Gate 用于版本核对。'),
        ("image", "图片压缩", "WebP 缩略图压缩与透明通道对照。"),
        ("fonts", "字体排版", "通过 CSS 变量配置标题行距。"),
        ("sheet", "工时统计", "在 Excel 中识别标准工时异常。"),
        ("backup", "按日备份", "使用 rsync 保存差量快照。"),
        ("assets", "素材许可", "归档 Creative Commons 授权凭据。"),
        ("network", "连通测试", "通过 IPv6 检查路由配置。"),
        ("forms", "无障碍表单", "使用 ARIA 关联输入框提示。"),
        ("calendar", "日历同步", "导出 iCalendar 事件并校验时区。"),
        ("printing", "纸张设置", "输出 PDF 稿并检查页边距。"),
        ("compressed", "归档文件", "使用 ZIP 容器集中保存交付件。"),
        ("location", "馆内定位", "通过 GNSS 和地图样本检查终端。"),
        ("billing", "开票规则", "导入 CSV 批量核对报销条目。"),
        ("publish", "静态发布", "使用 HTTP 缓存头核对资源更新。"),
        ("diagram", "流程图校对", "修改 Mermaid 节点描述与连接线。"),
        ("capture", "视频录制", "使用 FFmpeg 切除开头空白片段。"),
    ]
    for doc_id, title, body in notes:
        _write_doc(memory_cfg, doc_id, title, body)
    _write_doc(memory_cfg, "cold", "终端标签打印离线队列", "冷层独有：纸鸢巡检预案。",
               bucket="archive", tier="cold", status="archived", salience=1.0)
    _write_doc(memory_cfg, "stale", "终端标签打印离线队列", "已被替代的巡检预案。", status="superseded")
    _write_doc(memory_cfg, "processed", "终端标签打印离线队列", "已处理。", bucket="inbox/processed")
    return memory_cfg


@pytest.mark.parametrize(
    ("query", "expected_id"),
    [
        ("标签打印", "labels"),
        ("离线队列", "labels"),
        ("样品选品", "market"),
        ("选品", "market"),
        ("paraformer-v2", "speech"),
        ("raform", "speech"),
        ("SQLite WAL", "sqlite"),
        ("QLite W", "sqlite"),
        ('tern"Ga', "quote"),
    ],
)
def test_top_three_chinese_and_substrings(search_corpus: AppConfig, query: str, expected_id: str) -> None:
    """每项代表性查询均命中目标，活跃检索只返回允许的层级和状态。"""
    search_corpus.search.snippet_max_chars = 18
    hits = search_memories(search_corpus, query, top_k=3)
    assert expected_id in [hit.id for hit in hits]
    assert len(hits) <= 3
    assert all(hit.bucket != "archive" and hit.status == "active" for hit in hits)
    assert all(hit.id != "processed" and len(hit.snippet) <= 18 and "\n" not in hit.snippet for hit in hits)


def test_match_excerpt_prefers_tail_phrase_over_early_keyword(memory_cfg: AppConfig) -> None:
    body = "先讨论交付。\n\n" + "旧版背景。" * 1400 + "\n\n更正后采用离线交付，现场无法联网。"
    _write_doc(memory_cfg, "tail", "交付记录", body)
    memory_cfg.search.snippet_max_chars = 20
    hit, = search_memories(memory_cfg, "离线交付")
    assert "离线交付" in hit.snippet and "现场" in hit.matched_excerpt
    assert hit.match_offset == body.index("离线交付") and hit.match_reason == "正文段落"
    assert len(hit.snippet) <= 20 and hit.matched_excerpt in body
    assert hit.to_dict()["match_offset"] == hit.match_offset


@pytest.mark.parametrize(("query", "reason"), [("灯塔", "标题"), ("静态路由", "标签"), ("ute42", "正文段落")])
def test_match_source_and_substring_anchor(memory_cfg: AppConfig, query: str, reason: str) -> None:
    body = "起始说明。\n\n" + "旧版。" * 120 + "Route42 已停用。"
    _write_doc(memory_cfg, "sources", "灯塔", body, tags=["静态路由"])
    hit, = search_memories(memory_cfg, query)
    assert hit.match_reason == reason and hit.updated_at
    if reason == "正文段落":
        assert hit.match_offset == body.index(query) and query in hit.snippet
    else:
        assert hit.match_offset == 0 and hit.snippet.startswith("起始说明")


def test_exact_project_follows_valid_merge_chain_only(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    for name, target in (("old", "middle"), ("middle", "main"), ("loop", "loop"), ("wrong", "main")):
        _write_doc(cfg, name, "旧名", "港区记录", bucket="projects", project=name, status="superseded",
                   extra_meta={"superseded_by": "other" if name == "wrong" else target,
                               "superseded_by_path": f"projects/{target}.md"})
    _write_doc(cfg, "main", "主卡", "港区记录", bucket="projects", project="main")
    _write_doc(cfg, "decision", "本地决定", "港区记录", project="old")
    _write_doc(cfg, "outside", "主项目内部", "港区记录", project="main")
    hits = search_memories(cfg, "港区记录", project="old", exact_project=True)
    assert {hit.id for hit in hits} == {"main", "decision"}
    assert [hit.id for hit in search_memories(cfg, "港区记录", bucket="projects", project="old",
                                               exact_project=True)] == ["main"]
    _write_doc(cfg, "custom", "同名旧卡", "港区记录", bucket="projects", project="Main", status="superseded")
    for name in ("wrong", "loop", "Main"):
        assert not search_memories(cfg, "港区记录", project=name, exact_project=True)


def test_exact_project_includes_only_declared_monthly_sources(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    names = ["Alpha Lab", "甲" * 55]
    _write_doc(cfg, "merged", "月度归纳", "共同航线", extra_meta={"source_projects": names})
    _write_doc(cfg, "plain", "无归属", "共同航线")
    _write_doc(cfg, "malformed", "错误元数据", "共同航线", extra_meta={"source_projects": names[0]})
    _write_doc(cfg, "other", "另一项目", "共同航线", project="beta", extra_meta={"source_projects": names})
    for project in names:
        hit, = search_memories(cfg, "共同航线", project=project, exact_project=True)
        assert hit.id == "merged" and hit.project == "" and hit.to_dict()["source_projects"] == names
    for project in ("Alpha", "alpha-lab", names[1][:-1]):
        assert not search_memories(cfg, "共同航线", project=project, exact_project=True)
    assert not search_memories(cfg, "共同航线", project=names[0], exact_project=True, only_archive=True)


def test_monthly_sources_use_legacy_slug_only_if_exact_identity_absent(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    _write_doc(cfg, "merged", "月梦合并", "港区复盘", source_agent="monthly-dream",
               extra_meta={"source_projects": ["mixed-project", "zeta"]})
    _write_doc(cfg, "similar", "其他项目", "港区复盘", extra_meta={"source_projects": ["mixed-project-2"]})
    for name in ("mixed-project", " Mixed Project "):
        hit, = search_memories(cfg, "港区复盘", project=name, exact_project=True)
        assert hit.id == "merged" and hit.to_dict()["source_projects"] == ["mixed-project", "zeta"]
    _write_doc(cfg, "exact", "独立决定", "港区复盘", project="Mixed Project")
    hit, = search_memories(cfg, "港区复盘", project="Mixed Project", exact_project=True)
    assert hit.id == "exact"
    assert not search_memories(cfg, "港区复盘", project="Mixed" + " " * 50 + "Project", exact_project=True)


def test_tokenizer_and_fts_phrase_escaping() -> None:
    """技术标识符保留原词和组成词，连接符与引号按字面匹配。"""
    tokens = tokenize_text("的 我 在：打印 paraformer-v2 memory_db！")
    assert {"打印", "paraformer-v2", "paraformer", "v2", "memory_db", "memory", "db"} <= set(tokens)
    assert set(tokens).isdisjoint({"的", "我", "在", "：", "！"})
    assert build_fts_query(['x" OR y', 'x" OR y', "SQLite"], "AND") == '"x"" OR y" AND "SQLite"'


@pytest.mark.parametrize("query", ["raform", "QLite W", 'tern"Ga'])
def test_substrings_require_trigram(search_corpus: AppConfig, query: str) -> None:
    """确认子串样本无主路命中，验证命中确实来自 trigram。"""
    sync_index(search_corpus)
    with open_db(search_corpus) as conn:
        expression = build_fts_query(tokenize_text(query), "OR")
        assert conn.execute("SELECT doc_id FROM documents_fts WHERE documents_fts MATCH ?", (expression,)).fetchall() == []
    assert search_memories(search_corpus, query, top_k=3)


def test_archive_scope_and_tier_filter(search_corpus: AppConfig) -> None:
    """默认隔离归档，独搜冷层及联合检索均遵守层级过滤。"""
    query = "终端标签打印离线队列"
    assert not search_memories(search_corpus, "纸鸢巡检预案")
    default_ids = {hit.id for hit in search_memories(search_corpus, query)}
    assert "labels" in default_ids
    assert default_ids.isdisjoint({"cold", "stale", "processed"})
    assert not search_memories(search_corpus, query, tier_filter="cold")
    assert [hit.id for hit in search_memories(search_corpus, query, only_archive=True)] == ["cold"]
    assert not search_memories(search_corpus, query, only_archive=True, tier_filter="warm")
    assert [hit.id for hit in search_memories(search_corpus, query, include_archive=True, tier_filter="cold")] == ["cold"]
    combined = {hit.id for hit in search_memories(search_corpus, query, include_archive=True)}
    assert {"labels", "cold"} <= combined
    assert "stale" not in combined


def test_and_then_or_and_rrf_score(memory_cfg: AppConfig) -> None:
    """先计 AND 排名，再补 OR 候选，按双路排名与业务公式计分。"""
    path = _write_doc(memory_cfg, "dual", "北岸 星际", "两项均有。", project="space", salience=0.8)
    _write_doc(memory_cfg, "north", "北岸", "独立记录。")
    _write_doc(memory_cfg, "space", "星际", "独立记录。")
    _write_doc(memory_cfg, "control", "南山", "无关记录。")
    sync_index(memory_cfg)
    original = path.read_bytes()
    assert record_access(memory_cfg, "dual") == 1
    assert record_access(memory_cfg, "dual") == 2

    hits = search_memories(memory_cfg, "北岸 星际", top_k=3, project="space")
    assert hits[0].id == "dual" and hits[0].hit_count == 2
    assert {hit.id for hit in hits} == {"dual", "north", "space"}
    expected = (1.0 / 61 + 0.7 / 61) * (1 + 0.15 * 0.8 + 0.15 + 0.05 * math.log1p(2))
    assert hits[0].score == pytest.approx(expected)
    assert path.read_bytes() == original


def test_short_query_like_uses_literal_wildcards(memory_cfg: AppConfig) -> None:
    """短查询回退时按字面匹配百分号、下划线及中文子串。"""
    _write_doc(memory_cfg, "short", "潮汐站", "保留 %_ 标记。")
    _write_doc(memory_cfg, "other", "常规记录", "其他标记。")
    _write_doc(memory_cfg, "cold", "潮汐站", "归档 %_ 标记。", bucket="archive", status="archived")
    assert [hit.id for hit in search_memories(memory_cfg, "%_")] == ["short"]
    assert [hit.id for hit in search_memories(memory_cfg, "汐站")] == ["short"]
    assert [hit.id for hit in search_memories(memory_cfg, "%_", only_archive=True)] == ["cold"]


def test_lazy_sync_skips_reads_and_tracks_manual_edits(
    memory_cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同步跳过未变文件，检出编辑、同时间戳变更和删除。"""
    path = _write_doc(memory_cfg, "manual", "初稿", "原始词 firstMarker。")
    assert [hit.id for hit in search_memories(memory_cfg, "firstMarker")] == ["manual"]
    assert record_access(memory_cfg, "manual") == 1

    reads: list[Path] = []

    def observe_parse(file: Path, rel_path: str, bucket: str) -> tuple[MemoryDocument, str]:
        reads.append(file)
        return parse_markdown_file(file, rel_path, bucket)

    monkeypatch.setattr(indexer, "parse_markdown_file", observe_parse)
    assert sync_index(memory_cfg) == {"scanned": 1, "upserted": 0, "unchanged": 1, "deleted": 0, "total": 1}
    assert reads == []

    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    assert sync_index(memory_cfg)["upserted"] == 0
    assert reads == [path]
    assert sync_index(memory_cfg)["upserted"] == 0
    assert reads == [path]

    def replace_marker(old: str, new: str, *, keep_mtime: bool = False) -> None:
        text = path.read_text(encoding="utf-8")
        previous = path.stat()
        atomic_write_text(path, text.replace(old, new))
        bump = 0 if keep_mtime else 2_000_000_000
        os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns + bump))

    replace_marker("firstMarker", "secondMarker")
    assert [hit.id for hit in search_memories(memory_cfg, "secondMarker")] == ["manual"]
    assert not search_memories(memory_cfg, "firstMarker")
    assert reads == [path, path]

    replace_marker("secondMarker", "longerManualMarker", keep_mtime=True)
    assert [hit.id for hit in search_memories(memory_cfg, "longerManualMarker")] == ["manual"]
    assert reads == [path, path, path]

    # 时间和大小都没变，仍需完整校验才能发现等长替换。
    replace_marker("longerManualMarker", "thirdMarker       ", keep_mtime=True)
    assert not search_memories(memory_cfg, "thirdMarker")
    assert reads == [path, path, path]
    assert sync_index(memory_cfg, full_verify=True)["upserted"] == 1
    assert [hit.id for hit in search_memories(memory_cfg, "thirdMarker")] == ["manual"]
    with open_db(memory_cfg) as conn:
        assert get_access_stats(conn, "manual")["hit_count"] == 1

    path.unlink()
    assert sync_index(memory_cfg)["deleted"] == 1
    assert not search_memories(memory_cfg, "thirdMarker")
    with open_db(memory_cfg) as conn:
        assert get_document_row(conn, "manual") is None
        assert get_access_stats(conn, "manual") is None
        for table in ("documents_fts", "documents_trigram"):
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0


@pytest.mark.parametrize("operation", ["rebuild", "sync", "search"])
def test_index_accepts_invalid_frontmatter(
    memory_cfg: AppConfig, capfdbinary: pytest.CaptureFixture[bytes], operation: str
) -> None:
    """损坏头部按默认值入库，其他记忆与损坏文件的正文均可检索。"""
    _write_doc(memory_cfg, "healthy", "正常记录", "使用 HealthyMarker 定位。")
    broken = _write_doc(memory_cfg, "broken", "修改前标题", "原正文使用 PreviousMarker。")
    assert sync_index(memory_cfg)["total"] == 2
    rel_path = "episodic/broken.md"
    before_edit = broken.stat()
    body = "# 可检索正文\n\n使用 RecoveredMarker 定位。"
    atomic_write_text(broken, f'---\ntitle: "IgnoredHeaderMarker\n---\n\n{body}')
    os.utime(broken, ns=(before_edit.st_atime_ns, before_edit.st_mtime_ns + 2_000_000_000))
    original = (broken.read_bytes(), broken.stat().st_mtime_ns)

    if operation == "rebuild":
        assert rebuild_index(memory_cfg)["upserted"] == 2
    elif operation == "sync":
        assert sync_index(memory_cfg)["upserted"] == 1
    else:
        assert [hit.id for hit in search_memories(memory_cfg, "HealthyMarker")] == ["healthy"]

    captured = capfdbinary.readouterr()
    assert captured.out == b""
    assert rel_path.encode("utf-8") in captured.err
    assert b"Traceback" not in captured.err and b"IgnoredHeaderMarker" not in captured.err
    with open_db(memory_cfg) as conn:
        row = get_document_row(conn, rel_path)
        assert (row["title"], row["body"], row["tier"], row["status"]) == ("可检索正文", body, "warm", "active")
        doc_id = row["id"]
    assert [hit.id for hit in search_memories(memory_cfg, "HealthyMarker")] == ["healthy"]
    assert [hit.id for hit in search_memories(memory_cfg, "RecoveredMarker")] == [doc_id]
    assert not search_memories(memory_cfg, "IgnoredHeaderMarker")
    assert not search_memories(memory_cfg, "PreviousMarker")
    assert capfdbinary.readouterr() == (b"", b"")
    assert (broken.read_bytes(), broken.stat().st_mtime_ns) == original


def test_scan_outside_lock_rechecks_changes_and_deletions(memory_cfg, monkeypatch):
    cfg = memory_cfg
    removed = _write_doc(cfg, "returned", "手工恢复", "最早版本")
    _write_doc(cfg, "changing", "待改", "最早版本")
    sync_index(cfg)
    record_access(cfg, "returned")
    removed.unlink()
    _write_doc(cfg, "changing", "初改", "MiddleMarker")
    scan = indexer.iter_indexable_stats
    scans = []
    with open_db(cfg) as conn:
        def observe(root):
            scans.append(conn.in_transaction)
            yield from scan(root)

        def before_lock(sql):
            if sql == "BEGIN IMMEDIATE":
                conn.set_trace_callback(None)
                _write_doc(cfg, "returned", "重建", "ReturnedMarker")
                _write_doc(cfg, "changing", "终稿", "FinalVersionMarker")
                _write_doc(cfg, "concurrent", "并发新增", "ConcurrentMarker")
                sync_index(cfg)
                record_access(cfg, "concurrent")

        monkeypatch.setattr(indexer, "iter_indexable_stats", observe)
        conn.set_trace_callback(before_lock)
        sync_index(cfg, conn=conn)
        assert scans and not any(scans)
        assert get_document_row(conn, "changing")["body"] == "FinalVersionMarker"
        assert get_document_row(conn, "returned")["body"] == "ReturnedMarker"
        assert get_access_stats(conn, "returned")["hit_count"] == 1
        assert get_access_stats(conn, "concurrent")["hit_count"] == 1


def test_rebuild_preserves_concurrent_addition_after_enumeration(memory_cfg, monkeypatch):
    cfg = memory_cfg
    _write_doc(cfg, "original", "初稿", "旧正文")
    sync_index(cfg)
    scan = indexer.iter_indexable_stats

    def add_after_scan(root):
        yield from scan(root)
        monkeypatch.setattr(indexer, "iter_indexable_stats", scan)
        _write_doc(cfg, "new", "并发新增", "FreshMarker")
        sync_index(cfg)
        record_access(cfg, "new")

    monkeypatch.setattr(indexer, "iter_indexable_stats", add_after_scan)
    assert rebuild_index(cfg)["total"] == 2
    with open_db(cfg) as conn:
        assert get_document_row(conn, "new")["body"] == "FreshMarker"
        assert get_access_stats(conn, "new")["hit_count"] == 1


def test_unchanged_duplicate_id_keeps_winner_without_writing(memory_cfg):
    cfg = memory_cfg
    _write_doc(cfg, "shared", "热卡", "热层正文")
    _write_doc(cfg, "shared", "冷卡", "冷层正文", bucket="archive", tier="cold", status="archived")
    sync_index(cfg)
    with open_db(cfg) as conn:
        winner = get_document_row(conn, "shared")["rel_path"]
        statements = []
        conn.set_trace_callback(statements.append)
        assert sync_index(cfg, conn=conn) == {"scanned": 2, "upserted": 0, "unchanged": 1, "deleted": 0, "total": 1}
        assert "BEGIN IMMEDIATE" not in statements
        assert get_document_row(conn, "shared")["rel_path"] == winner
    (cfg.memory_repo / winner).unlink()
    assert sync_index(cfg)["upserted"] == 1
    with open_db(cfg) as conn:
        assert get_document_row(conn, "shared")["rel_path"] != winner


def test_manual_size_change_after_direct_upsert_is_visible(memory_cfg):
    cfg = memory_cfg
    path = _write_doc(cfg, "manual", "原稿", "TideMarker")
    info = path.stat()
    doc, digest = parse_markdown_file(path, "episodic/manual.md", "episodic")
    with open_db(cfg) as conn:
        upsert_document(conn, doc, digest, info.st_mtime_ns)
    _write_doc(cfg, "manual", "改长正文", "EditedTideMarker")
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    assert [h.id for h in search_memories(cfg, "EditedTideMarker")] == ["manual"]


def test_rebuild_avoids_per_document_fts_deletes_and_keeps_stats(memory_cfg, monkeypatch):
    from personal_memory.index import db
    from personal_memory.index.links import get_document_links

    cfg = memory_cfg
    _write_doc(cfg, "a", "航标", "旧版资料")
    _write_doc(cfg, "b", "海图", "参见 [[航标]]", supersedes=["a"])
    sync_index(cfg)
    record_access(cfg, "a", reactivated=True)
    _write_doc(cfg, "a", "航标", "离线队列 paraformer-v2")
    statements = []
    connect = db.connect_db

    def trace_connect(config):
        conn = connect(config)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(db, "connect_db", trace_connect)
    assert rebuild_index(cfg)["upserted"] == 2
    deletes = [s.lower() for s in statements if s.lower().startswith(("delete from documents_fts ",
                                                                       "delete from documents_trigram "))]
    assert not [s for s in deletes if "where" in s]
    with open_db(cfg) as conn:
        for table, query in (("documents_fts", "paraformer"), ("documents_trigram", "raform")):
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 2
            assert [r[0] for r in conn.execute(f"SELECT doc_id FROM {table} WHERE {table} MATCH ?", (query,))] == ["a"]
        stats = get_access_stats(conn, "a")
        assert stats["hit_count"] == 1 and stats["reactivated_at"]
        for key, groups, other in (("a", ("backlinks", "superseded_by"), "b"), ("b", ("outgoing", "supersedes"), "a")):
            links = get_document_links(conn, key)
            for group in groups:
                assert [row["id"] for row in links[group]] == [other]
        doc, digest = parse_markdown_file(_write_doc(cfg, "a", "航标", "最新版"), "episodic/a.md", "episodic")
        upsert_document(conn, doc, digest, (cfg.memory_repo / doc.rel_path).stat().st_mtime_ns)
        for table, query in (("documents_fts", "paraformer"), ("documents_trigram", "raform")):
            assert not conn.execute(f"SELECT doc_id FROM {table} WHERE {table} MATCH ?", (query,)).fetchall()
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 2


def test_rebuild_and_archive_move_preserve_stats(memory_cfg: AppConfig) -> None:
    """唤醒和库内重建保留同 ID 统计，删除派生库后可完整重建检索。"""
    path = _write_doc(memory_cfg, "old", "离线口述", "旧资料采用 voiceCache。", bucket="archive",
                      tier="cold", status="archived")
    assert rebuild_index(memory_cfg)["total"] == 1
    assert record_access(memory_cfg, "old") == 1
    doc, _ = parse_markdown_file(path, "archive/old.md", "archive")
    reactivate_archived_doc(memory_cfg.memory_repo, doc)
    assert sync_index(memory_cfg)["upserted"] == 1
    assert not search_memories(memory_cfg, "voiceCache", only_archive=True)
    assert record_access(memory_cfg, "old", reactivated=True) == 2
    assert record_access(memory_cfg, "old") == 3

    with open_db(memory_cfg) as conn:
        row = get_document_row(conn, r"episodic\old.md")
        assert (row["id"], row["bucket"], row["tier"]) == ("old", "episodic", "warm")
        assert get_access_stats(conn, "old")["reactivated_at"] is not None
        conn.execute("DELETE FROM documents_fts")
    assert rebuild_index(memory_cfg)["upserted"] == 1
    hit, = search_memories(memory_cfg, "voiceCache")
    assert (hit.id, hit.hit_count) == ("old", 3)

    memory_cfg.db_path.unlink()
    assert rebuild_index(memory_cfg)["total"] == 1
    restored, = search_memories(memory_cfg, "voiceCache")
    assert (restored.id, restored.bucket, restored.snippet, restored.hit_count) == (hit.id, hit.bucket, hit.snippet, 0)


def test_connection_transactions_and_query_helpers(memory_cfg: AppConfig) -> None:
    """连接强制配置 SQLite 参数，并支持事务组合与下游查询。"""
    _write_doc(memory_cfg, "core", "核心说明", "常用规则。", bucket="core", tier="hot")
    _write_doc(memory_cfg, "project", "项目背景", "配置资料。", bucket="projects", project="guide")
    _write_doc(memory_cfg, "retired", "旧项目", "停用资料。", bucket="projects", status="superseded")
    assert sync_index(memory_cfg)["total"] == 3
    with open_db(memory_cfg) as conn:
        for pragma, expected in {"journal_mode": "wal", "synchronous": 1, "busy_timeout": 5000, "foreign_keys": 1}.items():
            assert conn.execute(f"PRAGMA {pragma}").fetchone()[0] == expected
        assert [row["id"] for row in list_core_documents(conn)] == ["core"]
        assert [row["project"] for row in list_active_projects(conn)] == ["guide"]
        assert record_access(conn, "core") == 1
        doc = MemoryDocument("core", "core/core.md", "core", "暂存修改", "正文。")
        with pytest.raises(RuntimeError, match="撤销"), transaction(conn):
            upsert_document(conn, doc, "digest", 0)
            assert get_document_row(conn, "core")["title"] == "暂存修改"
            assert record_access(conn, "core") == 2
            raise RuntimeError("撤销")
        assert get_access_stats(conn, "core")["hit_count"] == 1
        assert get_document_row(conn, "core")["title"] == "核心说明"
        delete_document(conn, "core")
        assert get_access_stats(conn, "core") is None
        assert get_document_row(conn, "core") is None
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")

    assert count_pending_proposals(memory_cfg.memory_repo) == 0
    path = append_core_proposal(memory_cfg.memory_repo, "甲", "第一条。")
    append_core_proposal(memory_cfg.memory_repo, "乙", "第二条。")
    assert count_pending_proposals(memory_cfg.memory_repo) == 2
    text = path.read_text(encoding="utf-8").replace("`pending`", "`approved`", 1)
    atomic_write_text(path, text)
    assert count_pending_proposals(memory_cfg.memory_repo) == 1


@pytest.mark.slow
def test_index_writes_from_four_processes(memory_cfg: AppConfig) -> None:
    """独立子进程并发初始化并写入真实 Markdown 与 SQLite，访问计数无丢失。"""
    _write_doc(memory_cfg, "shared", "共享记录", "每个子进程都会访问。")
    program = """
import sys
from pathlib import Path
from personal_memory.config import AppConfig
from personal_memory.index import record_access, search_memories
from personal_memory.storage.repo import write_inbox_note

cfg = AppConfig(memory_repo=Path(sys.argv[1]))
for n in range(5):
    marker = f'term{sys.argv[2]}num{n}'
    doc, _ = write_inbox_note(cfg.memory_repo, marker, marker)
    assert any(hit.id == doc.id for hit in search_memories(cfg, marker))
    record_access(cfg, 'shared')
"""

    def run_worker(number: int) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", program, str(memory_cfg.memory_repo), str(number)],
            capture_output=True, encoding="utf-8", errors="replace", timeout=45,
        )

    with ThreadPoolExecutor(max_workers=4) as workers:
        for result in workers.map(run_worker, range(4)):
            assert result.returncode == 0, result.stderr
    assert sync_index(memory_cfg)["total"] == 21
    assert len(list((memory_cfg.memory_repo / "inbox" / "pending").glob("*.md"))) == 20
    with open_db(memory_cfg) as conn:
        assert get_access_stats(conn, "shared")["hit_count"] == 20
