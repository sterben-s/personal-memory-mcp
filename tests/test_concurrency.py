"""验证四个独立进程并发执行 Phase 1 记忆工具。"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import time
from multiprocessing.synchronize import Barrier
from pathlib import Path

import pytest

from personal_memory.config import AppConfig
from personal_memory.dream.lock import DreamLock, DreamLockError
from personal_memory.index import open_db, search_memories, sync_index, transaction
from personal_memory.mcp_server.tools import memory_correct, memory_proposals, memory_read, memory_search, memory_write
from personal_memory.storage.markdown_io import parse_markdown_file, serialize_document
from personal_memory.storage.repo import init_memory_repo

pytestmark = pytest.mark.slow

_AGENTS = ("antigravity", "claude-code", "codex", "claude-desktop")
_WRITES_PER_AGENT = 50
_SEED_PATH = "core/preferences.md"


def _sample(agent: str, number: int) -> tuple[str, str, str]:
    """生成唯一查询词和带中文、引号及 CRLF 的写入样本。"""
    marker = f"t6{agent.replace('-', '')}{number:02d}"
    return marker, f'并发记录："{marker}"', f'编号: "{marker}"\r\n\r\n来源：{agent}。'


def _run_client(repo: Path, output: Path, agent: str, seed_id: str, seed_body: str, start: Barrier) -> None:
    """等待所有客户端就绪，再调用真实记忆工具并记录成功结果。"""
    os.environ["PERSONAL_MEMORY_AGENT"] = agent
    os.environ.pop("PERSONAL_MEMORY_CONFIG", None)
    os.environ.pop("PERSONAL_MEMORY_REPO", None)
    cfg = AppConfig(memory_repo=repo, workspace_root=repo.parent)
    writes: list[tuple[str, str]] = []
    searches: list[str] = []
    reads: list[int] = []

    start.wait()
    for number in range(_WRITES_PER_AGENT):
        marker, title, body = _sample(agent, number)
        written = memory_write(cfg, target="inbox", title=title, content=body)
        assert written["status"] == "ok", written
        writes.append((written["id"], written["rel_path"]))
        if number % 2 == 0:
            result = memory_search(cfg, marker, top_k=1)
            assert result["total_returned"] == 1, result
            hit, = result["hits"]
            assert (hit["id"], hit["rel_path"], hit["bucket"]) == (written["id"], written["rel_path"], "inbox")
            searches.append(hit["id"])
        else:
            # 四个进程读取同一份活跃文档，集中竞争同一条访问统计记录。
            result = memory_read(cfg, seed_id)
            assert (result["id"], result["rel_path"], result["content"]) == (seed_id, _SEED_PATH, seed_body)
            assert not result["reactivated"], result
            reads.append(result["hit_count"])

    report = {"pid": os.getpid(), "writes": writes, "searches": searches, "reads": reads}
    output.write_text(json.dumps(report), encoding="utf-8", newline="\n")


def _hold_index_writer(cfg, ready, release):
    with open_db(cfg) as conn, transaction(conn):
        conn.execute("UPDATE documents SET title = '未提交'")
        ready.set()
        assert release.wait(30)


def test_unchanged_sync_and_search_do_not_wait_for_another_writer(memory_cfg):
    cfg = memory_cfg
    card = memory_write(cfg, "episodic", "航道", "海图 NauticalMarker")
    sync_index(cfg)
    ctx = multiprocessing.get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()
    writer = ctx.Process(target=_hold_index_writer, args=(cfg, ready, release))
    writer.start()
    try:
        assert ready.wait(15)
        with open_db(cfg) as conn:
            conn.execute("PRAGMA busy_timeout = 0")
            assert sync_index(cfg, conn=conn)["unchanged"] == 1
            assert not conn.in_transaction and conn.total_changes == 0
        hit, = search_memories(cfg, "NauticalMarker")
        assert (hit.id, hit.title) == (card["id"], "航道")
    finally:
        release.set()
        writer.join(10)
        if writer.is_alive():
            writer.terminate()
            writer.join()
    assert writer.exitcode == 0


def _hold_web_lock(repo, ready, release) -> None:
    with DreamLock(repo, purpose="harvest"):
        ready.set()
        assert release.wait(30)


def test_mcp_writes_respect_another_process_lock_except_inbox(memory_cfg: AppConfig) -> None:
    cfg = memory_cfg
    repo = cfg.memory_repo
    init_memory_repo(cfg, init_git=False)
    card = memory_write(cfg, "project", "港区", "原文", project="port")
    cold = memory_write(cfg, "episodic", "冷卡", "历史")
    memory_correct(cfg, cold["id"], "archive")
    memory_write(cfg, "core", "待审批", "临时样例")
    ctx = multiprocessing.get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()
    holder = ctx.Process(target=_hold_web_lock, args=(repo, ready, release))
    holder.start()
    try:
        assert ready.wait(15)
        assert memory_write(cfg, "inbox", "并发", "独立文件")["status"] == "ok"
        before = {path: path.read_bytes() for path in repo.rglob("*.md")}
        proposal, = memory_proposals(cfg, "list")["proposals"]
        for target in ("project", "episodic", "core"):
            with pytest.raises(DreamLockError, match="重试"):
                memory_write(cfg, target, "并发", "不可覆盖", project="port")
        with pytest.raises(DreamLockError, match="重试"):
            memory_correct(cfg, card["id"], "archive")
        for action in ("approve", "reject"):
            with pytest.raises(DreamLockError, match="重试"):
                memory_proposals(cfg, action, proposal["proposal_id"])
        assert memory_read(cfg, cold["id"])["archived"]
        with pytest.raises(DreamLockError, match="重试"):
            memory_read(cfg, cold["id"], restore=True)
        assert before == {path: path.read_bytes() for path in repo.rglob("*.md")}
    finally:
        release.set()
        holder.join(10)
        if holder.is_alive():
            holder.terminate()
            holder.join()
    assert holder.exitcode == 0
    assert memory_write(cfg, "project", "更新", "锁已释放", project="port")["id"] == card["id"]


def test_t6_four_processes_write_search_and_read(memory_cfg: AppConfig, tmp_path: Path) -> None:
    """四进程同时执行 200 次写入、100 次搜索、100 次读取，结束后交叉核对数据。"""
    cfg = memory_cfg
    repo = cfg.memory_repo
    init_memory_repo(cfg, init_git=False)
    sync_index(cfg)
    seed_path = repo / _SEED_PATH
    seed, _ = parse_markdown_file(seed_path, _SEED_PATH, "core")
    before_read = (seed_path.read_bytes(), seed_path.stat().st_mtime_ns)

    ctx = multiprocessing.get_context("spawn")
    start = ctx.Barrier(len(_AGENTS) + 1, timeout=30)
    reports = {agent: tmp_path / f"{agent}.json" for agent in _AGENTS}
    workers = []
    try:
        for agent, output in reports.items():
            process = ctx.Process(
                name=agent, target=_run_client,
                args=(repo, output, agent, seed.id, seed.body, start),
            )
            process.start()
            workers.append(process)
        start.wait()
        started = time.perf_counter()
        deadline = started + 60
        for process in workers:
            process.join(timeout=max(0, deadline - time.perf_counter()))
        exits = {process.name: process.exitcode for process in workers}
        assert exits == dict.fromkeys(_AGENTS, 0), exits
        elapsed = time.perf_counter() - started
        worker_pids = {process.pid for process in workers}
    finally:
        for process in workers:
            if process.is_alive():
                process.terminate()
        for process in workers:
            process.join()
            process.close()

    # 以子进程成功返回的 ID 和路径为准，核对待处理目录与 SQLite 主表。
    expected_paths: set[str] = set()
    expected_rows: dict[str, tuple] = {}
    read_counts: list[int] = []
    search_count = 0
    reported_pids: set[int] = set()
    for agent, path in reports.items():
        report = json.loads(path.read_text(encoding="utf-8"))
        reported_pids.add(report["pid"])
        assert len(report["writes"]) == 50
        assert len(report["searches"]) == len(report["reads"]) == 25
        assert report["searches"] == [doc_id for doc_id, _ in report["writes"][::2]]
        search_count += len(report["searches"])
        read_counts.extend(report["reads"])
        for number, (doc_id, rel_path) in enumerate(report["writes"]):
            assert doc_id not in expected_rows and rel_path not in expected_paths
            expected_paths.add(rel_path)
            _, title, body = _sample(agent, number)
            note_path = repo / rel_path
            raw = note_path.read_bytes()
            assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw and raw.endswith(b"\n"), rel_path
            raw.decode("utf-8", errors="strict")
            note, digest = parse_markdown_file(note_path, rel_path, "inbox")
            assert (note.id, note.source_agent, note.title, note.body) == (
                doc_id, agent, title, body.replace("\r\n", "\n"),
            ), rel_path
            assert serialize_document(note).encode("utf-8") == raw, rel_path
            assert digest == hashlib.sha256(raw).hexdigest(), rel_path
            expected_rows[doc_id] = (rel_path, agent, title, note.body, digest, note_path.stat().st_mtime_ns)

    assert reported_pids == worker_pids and os.getpid() not in reported_pids and len(reported_pids) == 4
    pending = repo / "inbox" / "pending"
    disk_paths = {path.relative_to(repo).as_posix() for path in pending.rglob("*.md") if path.is_file()}
    assert disk_paths == expected_paths and len(disk_paths) == 200
    assert not list(repo.rglob("*.tmp"))
    assert search_count == len(read_counts) == 100
    assert sorted(read_counts) == list(range(1, len(read_counts) + 1))
    assert (seed_path.read_bytes(), seed_path.stat().st_mtime_ns) == before_read

    with open_db(cfg) as conn:
        inbox_rows = {
            row[0]: tuple(row)[1:]
            for row in conn.execute(
                "SELECT id, rel_path, source_agent, title, body, content_sha256, file_mtime_ns "
                "FROM documents WHERE bucket = 'inbox'"
            )
        }
        stats = dict(conn.execute("SELECT doc_id, hit_count FROM access_stats"))
    assert inbox_rows == expected_rows and len(inbox_rows) == 200
    assert stats == {seed.id: len(read_counts)}
    print(
        f"T6 并发耗时 {elapsed:.2f}s，进程 {len(reported_pids)}，写入 {len(expected_rows)}，"
        f"搜索 {search_count}，读取 {len(read_counts)}，Markdown {len(disk_paths)}，"
        f"inbox 索引 {len(inbox_rows)}，访问统计 {sum(stats.values())}"
    )
