"""使用虚构记忆验证向量同步、混合召回和命令行。"""

import builtins
import json
import os
import struct
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import pytest

from personal_memory.cli import main
from personal_memory.config import load_config
from personal_memory.index import open_db, search_memories
from personal_memory.mcp_server.tools import memory_write
from personal_memory.storage.markdown_io import atomic_write_text, parse_markdown_file, serialize_document


class FixtureBackend:
    model_name = "虚构向量模型"

    def __init__(self):
        self.batches = []

    def embed_documents(self, texts):
        self.batches.append(texts)
        return [[3, 0] if "停车" in text else [0, 4] for text in texts]

    def embed_query(self, text):
        return [2, 0]


@pytest.fixture
def backend(memory_cfg):
    return FixtureBackend()


def test_embedding_config_defaults_and_opt_in(memory_cfg, tmp_path, monkeypatch):
    config = tmp_path / "fixture.toml"
    config.write_text("[search]\n", encoding="utf-8")
    defaults = load_config(config, memory_cfg.memory_repo).embedding
    assert defaults.enabled is False
    assert defaults.model == "BAAI/bge-small-zh-v1.5"
    config.write_text(
        '[embedding]\nenabled = true\nprovider = "openai-compatible"\nmodel = "虚构向量模型"\n'
        'api_key_env = "PM_FIXTURE_EMBED_KEY"\ncache_dir = "~/fixture-cache"\nmin_score = 0.4\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("PM_FIXTURE_EMBED_KEY", "测试占位值")
    cfg = load_config(config, memory_cfg.memory_repo)
    assert cfg.embedding.enabled and cfg.embedding.provider == "openai-compatible"
    assert cfg.embedding.model == "虚构向量模型" and cfg.embedding.min_score == 0.4
    assert cfg.embedding.cache_dir.name == "fixture-cache"
    assert cfg.resolve_embedding_api_key() == "测试占位值"


def test_sync_embeddings_incremental_force_change_and_orphan(memory_cfg, backend):
    from personal_memory.index.embeddings import sync_embeddings

    cfg = memory_cfg
    cfg.embedding.model = backend.model_name
    a = memory_write(cfg, "episodic", "停车引导", "车位提示。", tags=["车位"])
    b = memory_write(cfg, "episodic", "设备巡检", "核对仪表。")
    path_a, path_b = (cfg.memory_repo / row["rel_path"] for row in (a, b))
    originals = path_a.read_bytes(), path_b.read_bytes()
    assert sync_embeddings(cfg, backend=backend) == {
        "model": backend.model_name, "total_docs": 2, "embedded": 2, "skipped": 0, "removed": 0,
    }
    assert any("标签: 车位" in text for text in backend.batches[0])
    assert sync_embeddings(cfg, backend=backend)["skipped"] == 2
    assert len(backend.batches) == 1
    with open_db(cfg) as conn:
        dim, blob = conn.execute("SELECT dim, vector_blob FROM document_embeddings WHERE doc_id = ?", (a["id"],)).fetchone()
        assert dim == 2 and blob == struct.pack("<ff", 1, 0)
    assert originals == (path_a.read_bytes(), path_b.read_bytes())

    changed, _ = parse_markdown_file(path_a, a["rel_path"], "episodic")
    changed.body += "更新车位说明。"
    atomic_write_text(path_a, serialize_document(changed))
    path_b.unlink()
    stats = sync_embeddings(cfg, backend=backend)
    assert (stats["embedded"], stats["removed"], stats["total_docs"]) == (1, 1, 1)
    assert len(backend.batches[-1]) == 1 and "更新车位说明" in backend.batches[-1][0]
    assert sync_embeddings(cfg, force=True, backend=backend)["embedded"] == 1
    backend.model_name = "另一个虚构模型"
    cfg.embedding.model = backend.model_name
    assert sync_embeddings(cfg, backend=backend)["embedded"] == 1
    with open_db(cfg) as conn:
        assert [tuple(row) for row in conn.execute("SELECT doc_id, model_name FROM document_embeddings")] == [
            (a["id"], f"local:{backend.model_name}"),
        ]


def test_semantic_only_recall_and_scope(memory_cfg, backend):
    from personal_memory.index.embeddings import sync_embeddings

    cfg = memory_cfg
    cfg.embedding.model = backend.model_name
    note = memory_write(cfg, "episodic", "停车引导", "车位提示。", project="会展")
    memory_write(cfg, "episodic", "巡检", "核对仪表。", project="会展")
    sync_embeddings(cfg, backend=backend)
    assert search_memories(cfg, "泊车导航") == []
    hits = search_memories(cfg, "泊车导航", project="会展", tier_filter="warm", bucket="episodic", embedding_backend=backend)
    assert [hit.id for hit in hits] == [note["id"]]
    assert search_memories(cfg, "泊车导航", project="展馆", embedding_backend=backend) == []
    assert search_memories(cfg, "泊车导航", only_archive=True, embedding_backend=backend) == []


def test_three_ranks_contribute_to_rrf_and_backend_failure_preserves_fts(memory_cfg, backend):
    from personal_memory.index.embeddings import sync_embeddings

    cfg = memory_cfg
    cfg.embedding.model = backend.model_name
    note = memory_write(cfg, "episodic", "停车导航", "说明停车入口。")
    sync_embeddings(cfg, backend=backend)
    baseline, = search_memories(cfg, "停车导航")
    hybrid, = search_memories(cfg, "停车导航", embedding_backend=backend)
    assert hybrid.id == baseline.id == note["id"]
    assert baseline.score == pytest.approx((1 + 0.7) / 61 * 1.09)
    assert hybrid.score == pytest.approx((1 + 0.7 + 1) / 61 * 1.09)
    cfg.embedding.rrf_k = 10
    cfg.embedding.vector_weight = 2
    weighted, = search_memories(cfg, "停车导航", embedding_backend=backend)
    assert weighted.score == pytest.approx(((1 + 0.7) / 61 + 2 / 11) * 1.09)

    class Unavailable(FixtureBackend):
        def embed_query(self, text):
            raise TimeoutError("模拟超时")

    assert search_memories(cfg, "停车导航", embedding_backend=Unavailable()) == [baseline]


def test_short_literal_beats_unrelated_semantic_match(memory_cfg, backend):
    from personal_memory.index.embeddings import sync_embeddings

    cfg = memory_cfg
    literal = memory_write(cfg, "episodic", "通配符说明", "按原样保留 %_ 。")
    semantic = memory_write(cfg, "episodic", "停车提示", "停车许可。")
    sync_embeddings(cfg, backend=backend)
    hits = search_memories(cfg, "%_", top_k=2, embedding_backend=backend)
    assert [hit.id for hit in hits] == [literal["id"], semantic["id"]]
    assert search_memories(cfg, "%_", top_k=1, embedding_backend=backend)[0].id == literal["id"]


def test_switching_provider_invalidates_same_name_vectors(memory_cfg, backend):
    from personal_memory.index.embeddings import get_embedding_stats, sync_embeddings

    cfg = memory_cfg
    cfg.embedding.model = backend.model_name
    memory_write(cfg, "episodic", "停车说明", "车位资料。")
    sync_embeddings(cfg, backend=backend)
    cfg.embedding.provider = "openai-compatible"
    with open_db(cfg) as conn:
        assert get_embedding_stats(conn, cfg)["embedded_count"] == 0
    assert search_memories(cfg, "泊车导航", embedding_backend=backend) == []
    assert sync_embeddings(cfg, backend=backend)["embedded"] == 1
    with open_db(cfg) as conn:
        assert get_embedding_stats(conn, cfg)["embedded_count"] == 1
        assert conn.execute("SELECT COUNT(*) FROM document_embeddings").fetchone()[0] == 1


def test_dimension_change_rebuilds_even_without_markdown_changes(memory_cfg, backend):
    from personal_memory.index.embeddings import get_embedding_stats, sync_embeddings

    class WiderBackend(FixtureBackend):
        def embed_documents(self, texts):
            return [row + [0.0] for row in super().embed_documents(texts)]

        def embed_query(self, text):
            return [2, 0, 0]

    cfg = memory_cfg
    cfg.embedding.model = backend.model_name
    cfg.embedding.batch_size = 1
    note = memory_write(cfg, "episodic", "停车引导", "车位提示。")
    memory_write(cfg, "episodic", "设备巡检", "核对仪表。")
    sync_embeddings(cfg, backend=backend)
    widened = WiderBackend()
    assert sync_embeddings(cfg, backend=widened)["embedded"] == 2
    assert sync_embeddings(cfg, backend=widened)["skipped"] == 2
    hits = search_memories(cfg, "泊车导航", embedding_backend=widened)
    assert [hit.id for hit in hits] == [note["id"]]
    with open_db(cfg) as conn:
        assert get_embedding_stats(conn, cfg)["embedded_count"] == 2
        conn.execute("UPDATE document_embeddings SET dim = 2, vector_blob = ? WHERE doc_id = ?",
                     (struct.pack("<ff", 1, 0), note["id"]))
        assert get_embedding_stats(conn, cfg)["embedded_count"] < 2
    assert sync_embeddings(cfg, backend=widened)["embedded"] == 1
    with open_db(cfg) as conn:
        assert [tuple(row) for row in conn.execute("SELECT DISTINCT dim, length(vector_blob) FROM document_embeddings")] == [(3, 12)]


def test_embed_cli_builds_and_forces_refresh(memory_cfg, backend, tmp_path, monkeypatch, capsys):
    from personal_memory.index import embeddings

    cfg = memory_cfg
    config = tmp_path / "fixture.toml"
    config.write_text('[embedding]\nenabled = true\nmodel = "虚构向量模型"\n', encoding="utf-8")
    memory_write(cfg, "episodic", "停车引导", "车位提示。")
    monkeypatch.setattr(embeddings, "create_embedding_backend", lambda cfg: backend)
    args = ["--repo", str(cfg.memory_repo), "--config", str(config), "embed", "--json"]
    for extra, expected in (([], 1), ([], 0), (["--force"], 1)):
        assert main([*args, *extra]) == 0
        assert json.loads(capsys.readouterr().out)["embedded"] == expected


def test_local_backend_loads_once_and_passes_e5_prefixes(monkeypatch, tmp_path):
    from personal_memory.index.embeddings import LocalFastEmbedBackend

    seen = []
    instances = []
    model = "虚构/e5-small"

    class TextEmbedding:
        def __init__(self, model_name, cache_dir):
            instances.append((model_name, cache_dir))

        def embed(self, texts):
            seen.extend(texts)
            return [SimpleNamespace(tolist=lambda: [1.0, 0.0]) for _ in texts]

    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=TextEmbedding))
    one = LocalFastEmbedBackend(model, tmp_path)
    two = LocalFastEmbedBackend(model, tmp_path)
    assert not instances
    assert one.embed_documents(["虚构记忆"]) == [[1.0, 0.0]]
    assert two.embed_query("虚构查询") == [1.0, 0.0]
    assert instances == [(model, str(tmp_path))]
    assert seen == ["passage: 虚构记忆", "query: 虚构查询"]


@pytest.mark.parametrize("cache_value, relative_cache", [
    (None, ".cache/personal-memory/fastembed"),
    ('cache_dir = ""', ".cache/personal-memory/fastembed"),
    ('cache_dir = "~/指定缓存"', "指定缓存"),
])
@pytest.mark.parametrize("warning_value", [None, "0"])
def test_local_model_uses_persistent_cache_before_import(
    memory_cfg, tmp_path, monkeypatch, cache_value, relative_cache, warning_value,
):
    from personal_memory.index.embeddings import create_embedding_backend

    home = tmp_path / "虚构主目录"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    flag = "HF_HUB_DISABLE_SYMLINKS_WARNING"
    if warning_value is None:
        monkeypatch.delenv(flag, raising=False)
    else:
        monkeypatch.setenv(flag, warning_value)
    config = tmp_path / "cache.toml"
    config.write_text(f"[embedding]\n{cache_value or ''}\n", encoding="utf-8")
    cfg = load_config(config, memory_cfg.memory_repo)
    expected = home / relative_cache
    import_module = builtins.__import__

    class TextEmbedding:
        def __init__(self, model_name, cache_dir):
            assert model_name == "BAAI/bge-small-zh-v1.5"
            assert cache_dir == str(expected)
            assert Path(cache_dir).is_dir()

        def embed(self, texts):
            assert texts == ["虚构查询"]
            return [SimpleNamespace(tolist=lambda: [1.0, 0.0])]

    def checked_import(name, *args, **kwargs):
        if name == "fastembed":
            assert os.environ.get(flag) == ("1" if warning_value is None else warning_value)
            return SimpleNamespace(TextEmbedding=TextEmbedding)
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    engine = create_embedding_backend(cfg)
    assert not expected.exists()
    assert os.environ.get(flag) == warning_value
    assert engine.embed_query("虚构查询") == [1.0, 0.0]


def test_openai_compatible_posts_to_embeddings_and_restores_input_order():
    from personal_memory.index.embeddings import OpenAICompatibleEmbeddingBackend

    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, self.headers["Authorization"], payload))
            rows = [{"index": i, "embedding": [i + 1.0, 0.0]} for i in range(len(payload["input"]))]
            body = json.dumps({"data": rows[::-1]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_port}/v1/"
            service = OpenAICompatibleEmbeddingBackend("虚构模型", endpoint, "fixture-key", 2)
            assert service.embed_documents(["一号卡", "二号卡"]) == [[1, 0], [2, 0]]
        finally:
            server.shutdown()
            thread.join()
    assert received == [("/v1/embeddings", "Bearer fixture-key", {"model": "虚构模型", "input": ["一号卡", "二号卡"]})]


def test_cosine_scores_can_use_only_standard_library(monkeypatch):
    from personal_memory.index.embeddings import cosine_scores

    monkeypatch.setitem(sys.modules, "numpy", None)
    rows = [("向北", struct.pack("<ff", 0, 1)), ("向东", struct.pack("<ff", 1, 0)), ("错误维度", b"1234")]
    assert list(cosine_scores([2, 0], iter(rows))) == [("向北", 0), ("向东", 1)]


@pytest.mark.parametrize("period", ["daily", "weekly", "monthly"])
def test_dream_embedding_failure_does_not_change_success(memory_cfg, monkeypatch, period):
    from personal_memory.dream.llm_client import MockLLMClient
    from personal_memory.dream.monthly import run_monthly_dream
    from personal_memory.dream.runner import run_dream
    from personal_memory.dream.weekly import run_weekly_dream
    from personal_memory.index import embeddings

    cfg = memory_cfg
    from personal_memory.storage.repo import init_memory_repo

    cfg.embedding.enabled = True
    init_memory_repo(cfg, init_git=False)
    memory_write(cfg, "episodic", "停车提示", "虚构记忆。")
    calls = []

    def unavailable(config):
        calls.append(config)
        raise TimeoutError("模拟向量服务超时")

    monkeypatch.setattr(embeddings, "create_embedding_backend", unavailable)
    if period == "daily":
        result = run_dream(cfg, skip_harvest=True, skip_llm=True)
    else:
        run = run_weekly_dream if period == "weekly" else run_monthly_dream
        response = {f"{period}_narrative": "装配和验收均使用虚构材料。" * 32,
                    "project_merges": [], "project_updates": [], "core_proposals": []}
        client = MockLLMClient([(response, 20)])
        result = run(cfg, llm_client=client)
    assert result["status"] == "success", result
    assert (cfg.memory_repo / result["report_path"]).is_file()
    assert calls == [cfg]
