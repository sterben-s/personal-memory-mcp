"""只用临时仓和虚构 FastEmbed，检查写后单卡更新及并发失效。"""

import multiprocessing
import sys
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Event
from types import SimpleNamespace

import pytest

from personal_memory.index import embeddings, open_db, transaction
from personal_memory.mcp_server.tools import memory_correct, memory_search, memory_write
from personal_memory.ui.server import correct_doc


@pytest.fixture
def local(memory_cfg, tmp_path, monkeypatch):
    cfg = memory_cfg
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "model.onnx").touch()
    cfg.embedding.cache_dir = cache
    cfg.embedding.model = "fixture"
    cfg.embedding.enabled = True
    calls = []

    class Model:
        def __init__(self, model_name, cache_dir, *, local_files_only):
            assert local_files_only is True and model_name == "fixture"
            assert cache_dir == str(cache)

        def embed(self, texts):
            for text in texts:
                calls.append(text)
                yield SimpleNamespace(tolist=lambda: [1, 0] if "停车" in text or text == "泊位" else [0, 1])

    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=Model))
    yield cfg, Model, calls
    _drain()


def _drain():
    embeddings._REFRESH_POOL.submit(lambda: None).result(timeout=5)


def _vectors(cfg):
    with open_db(cfg) as conn:
        return {row[0] for row in conn.execute("""
            SELECT d.id FROM documents d JOIN document_embeddings e ON e.doc_id = d.id
            WHERE e.content_sha256 = d.content_sha256
        """)}


@pytest.mark.parametrize("target", ["inbox", "episodic", "project"])
def test_write_embeds_only_new_card_and_search_never_backfills(local, target):
    cfg, _, calls = local
    cfg.embedding.enabled = False
    memory_write(cfg, "episodic", "缺口", "停车旧资料")
    cfg.embedding.enabled = True
    note = memory_write(cfg, target, "交通", "停车说明", project="north")
    assert note.get("embedding_status") in ("ready", "queued")
    _drain()
    assert _vectors(cfg) == {note["id"]}
    assert [hit["id"] for hit in memory_search(cfg, "泊位")["hits"]] == [note["id"]]
    assert len([text for text in calls if "停车" in text]) == 1


@pytest.mark.parametrize("web", [False, True])
@pytest.mark.parametrize("target", ["episodic", "project"])
def test_correct_indexes_replacement_only_and_preserves_snapshot(local, target, web, monkeypatch):
    cfg, _, calls = local
    old = memory_write(cfg, target, "交通", "步行入场", project="north")
    assert old.get("embedding_status") in ("ready", "queued")
    _drain()
    assert _vectors(cfg) == {old["id"]}
    calls.clear()
    if web:
        (cfg.memory_repo / ".git").mkdir()
        monkeypatch.setattr("personal_memory.ui.server.git_worktree_status", lambda repo: {})
        frozen = {}
        background = SimpleNamespace(queue_snapshot=lambda msg, blobs, publish: frozen.update(blobs))
        result = correct_doc(cfg, old["id"], {"content": "停车说明"}, background=background)
        new_id = result["doc_id"]
        assert set(frozen) == {old["rel_path"], result["rel_path"]}
        assert all((cfg.memory_repo / rel).read_bytes() == data for rel, data in frozen.items())
    else:
        result = memory_correct(cfg, old["id"], "supersede", new_content="停车说明")
        new_id = result["replacement_id"]
    assert result.get("embedding_status") in ("ready", "queued")
    _drain()
    assert (new_id == old["id"]) == (target == "project")
    assert _vectors(cfg) == {new_id}
    assert len(calls) == 1 and "停车说明" in calls[0]
    assert [hit["id"] for hit in memory_search(cfg, "泊位")["hits"]] == [new_id]
    calls.clear()
    memory_correct(cfg, new_id, "archive")
    _drain()
    assert not calls and not _vectors(cfg)


def test_no_remote_download_or_proposal_embedding(local):
    cfg, _, calls = local
    cfg.embedding.enabled = False
    assert embeddings.cached_local_backend(cfg) is None
    cfg.embedding.enabled = True
    memory_write(cfg, "core", "申请", "停车说明")
    cfg.embedding.provider = "openai-compatible"
    assert embeddings.cached_local_backend(cfg) is None
    assert memory_write(cfg, "inbox", "远端", "未外发")["embedding_status"] == "skipped"
    cfg.embedding.provider = "local"
    cfg.embedding.cache_dir /= "missing"
    assert embeddings.cached_local_backend(cfg) is None
    assert memory_write(cfg, "inbox", "未缓存", "未下载")["embedding_status"] == "deferred"
    _drain()
    assert not calls and not cfg.embedding.cache_dir.exists()


def test_failure_keeps_text_and_full_sync_can_retry(local, monkeypatch, caplog):
    cfg, model, _ = local

    def fail(*args):
        raise ValueError("不可记录的私密正文")

    with monkeypatch.context() as patch:
        patch.setattr(model, "embed", fail)
        note = memory_write(cfg, "episodic", "交通", "停车说明")
        assert note.get("embedding_status") in ("deferred", "queued")
        _drain()
    assert "不可记录" not in caplog.text
    assert not _vectors(cfg)
    assert memory_search(cfg, "停车说明")["hits"][0]["id"] == note["id"]
    assert embeddings.sync_embeddings(cfg, backend=embeddings.cached_local_backend(cfg))["embedded"] == 1
    assert _vectors(cfg) == {note["id"]}


def test_queued_project_edits_only_embed_latest_version_once(local):
    cfg, _, calls = local
    release = Event()
    embeddings._REFRESH_POOL.submit(release.wait, 5)
    try:
        card = memory_write(cfg, "project", "交通", "步行入场", project="north")
        result = memory_correct(cfg, card["id"], "supersede", new_content="停车说明")
        assert card["embedding_status"] == result["embedding_status"] == "queued"
    finally:
        release.set()
    _drain()
    assert _vectors(cfg) == {card["id"]}
    assert len([text for text in calls if "停车说明" in text]) == 1


def _archive(cfg, doc_id):
    cfg.embedding.enabled = False
    memory_correct(cfg, doc_id, "archive")


def test_explicit_sync_can_wait_for_concurrent_background_load(local, monkeypatch):
    cfg, model, _ = local
    started, release, probing = Event(), Event(), Event()
    original = model.__init__

    def slow(*args, **kwargs):
        started.set()
        assert release.wait(5)
        original(*args, **kwargs)

    def create_backend(config):
        probing.set()
        return embeddings.cached_local_backend(config)

    monkeypatch.setattr(model, "__init__", slow)
    monkeypatch.setattr(embeddings, "create_embedding_backend", create_backend)
    with ThreadPoolExecutor(1) as pool:
        try:
            note = memory_write(cfg, "episodic", "交通", "停车说明")
            assert started.wait(2)
            sync = pool.submit(embeddings.sync_embeddings, cfg)
            assert probing.wait(2)
            wait([sync], timeout=0.1)
        finally:
            release.set()
        assert sync.result(timeout=5)["total_docs"] == 1
    _drain()
    assert _vectors(cfg) == {note["id"]}


@pytest.mark.parametrize("change", ["archive", "model", "dimension", "file"])
def test_slow_load_releases_writer_and_drops_stale_work(local, monkeypatch, change):
    cfg, model, _ = local
    started, release = Event(), Event()
    original = model.__init__

    def slow(*args, **kwargs):
        started.set()
        assert release.wait(10)
        original(*args, **kwargs)

    monkeypatch.setattr(model, "__init__", slow)
    # 保留一条可用向量，让并发检索实际走到加载模型的分支。
    cfg.embedding.enabled = False
    seed = memory_write(cfg, "episodic", "步行", "步行入场")
    cfg.embedding.enabled = True
    with open_db(cfg) as conn:
        conn.execute("INSERT INTO embedding_cache_profile VALUES (1, 'local:fixture', 2)")
        conn.execute("""INSERT INTO document_embeddings(doc_id, model_name, dim, vector_blob, content_sha256, updated_at)
                        SELECT id, 'local:fixture', 2, zeroblob(8), content_sha256, '' FROM documents""")
    with ThreadPoolExecutor(1) as pool:
        try:
            result = pool.submit(memory_write, cfg, "episodic", "交通", "停车说明").result(2)
            assert result.get("embedding_status") == "queued"
            assert started.wait(2)
            assert not (cfg.index_dir / "dream.lock").exists()
            hits = pool.submit(memory_search, cfg, "停车说明").result(2)["hits"]
            assert hits[0]["id"] == result["id"]
            if change == "archive":
                process = multiprocessing.get_context("spawn").Process(target=_archive, args=(cfg, result["id"]))
                process.start()
                process.join(6)
                assert process.exitcode == 0
            elif change == "file":
                (cfg.memory_repo / result["rel_path"]).write_text("手工改动", encoding="utf-8")
            else:
                with open_db(cfg) as conn, transaction(conn):
                    if change == "model":
                        conn.execute("UPDATE embedding_cache_profile SET model_key = 'local:other'")
                    else:
                        conn.execute("UPDATE embedding_cache_profile SET dim = 3")
        finally:
            release.set()
    _drain()
    assert _vectors(cfg) == {seed["id"]}
    with open_db(cfg) as conn:
        assert conn.execute("SELECT count(*) FROM document_embeddings").fetchone()[0] == 1
