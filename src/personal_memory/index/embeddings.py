"""可选向量后端、派生索引同步和余弦计算。"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import sys
from array import array
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from itertools import batched
from pathlib import Path
from threading import Lock
from typing import Any, Protocol
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from personal_memory.config import AppConfig
from personal_memory.harvest.redactor import redact_text
from personal_memory.index.db import open_db, transaction
from personal_memory.index.indexer import sync_index
from personal_memory.models import now_iso
from personal_memory.storage.markdown_io import sha256_text

_LOG = logging.getLogger(__name__)
_CUSTOM_E5_MODEL = "intfloat/multilingual-e5-small"
_LOCAL_MODELS: dict[tuple[str, str], Any] = {}
_LOCAL_LOCK = Lock()
_WARMUP_LOCK = Lock()
_REFRESH_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="memory-embedding")
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


class EmbeddingBackend(Protocol):
    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class LocalFastEmbedBackend:
    """仅在首次推理时加载 FastEmbed 与模型，同配置的实例共用模型。"""

    def __init__(self, model_name: str, cache_dir: Path | None = None, *, local_files_only: bool = False) -> None:
        self.model_name = model_name
        self.local_files_only = local_files_only
        self.cache_dir = str((cache_dir or Path.home() / ".cache" / "personal-memory" / "fastembed").resolve())

    def _model(self, *, wait: bool = False) -> Any:
        key = (self.model_name, self.cache_dir)
        if key in _LOCAL_MODELS:
            return _LOCAL_MODELS[key]
        # 首次加载期间普通检索可直接回退到词法，避免在只读快照里等待模型。
        if not _LOCAL_LOCK.acquire(blocking=wait):
            raise RuntimeError("本地向量模型正在加载。")
        try:
            if key not in _LOCAL_MODELS:
                os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
                try:
                    from fastembed import TextEmbedding
                except ImportError:
                    raise RuntimeError("本地向量后端不可用，请安装 embed 可选依赖。") from None
                # 兼容显式配置旧 E5 模型的用户，即便 FastEmbed 没有内置此模型。
                if self.model_name == _CUSTOM_E5_MODEL and not any(
                    row["model"] == _CUSTOM_E5_MODEL for row in TextEmbedding.list_supported_models()
                ):
                    from fastembed.common.model_description import ModelSource, PoolingType

                    TextEmbedding.add_custom_model(
                        model=_CUSTOM_E5_MODEL, pooling=PoolingType.MEAN, normalization=True,
                        sources=ModelSource(hf=_CUSTOM_E5_MODEL), dim=384, model_file="onnx/model.onnx",
                    )
                if not self.local_files_only:
                    Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
                options = {"local_files_only": True} if self.local_files_only else {}
                _LOCAL_MODELS[key] = TextEmbedding(model_name=self.model_name, cache_dir=self.cache_dir, **options)
            return _LOCAL_MODELS[key]
        finally:
            _LOCAL_LOCK.release()

    def _embed(self, texts: list[str], prefix: str) -> list[list[float]]:
        if not texts:
            return []
        if "e5" in self.model_name.casefold():
            texts = [prefix + text for text in texts]
        return [vector.tolist() for vector in self._model().embed(texts)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "passage: ")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query: ")[0]


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class OpenAICompatibleEmbeddingBackend:
    """经标准库调用 OpenAI 兼容接口，不重定向正文或凭据。"""

    def __init__(self, model_name: str, base_url: str, api_key: str | None = None, timeout_seconds: int = 30) -> None:
        try:
            parsed = urlsplit(base_url)
            host, port = parsed.hostname, parsed.port
            local = host in _LOOPBACK
            authority = ("[::1]" if host == "::1" else host) if port is None else f"{('[::1]' if host == '::1' else host)}:{port}"
            allowed = (bool(host) and (parsed.scheme == "https" or (
                parsed.scheme == "http" and local and parsed.netloc.lower() == authority
            )) and parsed.username is None and parsed.password is None and port != 0
                and not any(c in "?#\\" or c.isspace() or ord(c) < 32 or ord(c) == 127 for c in base_url))
        except ValueError:
            allowed = False
        if not allowed:
            raise ValueError("向量服务地址无效：请使用 HTTPS 或本机回环 HTTP，且不要在地址中附带凭据。")
        self.model_name = model_name
        self._url = base_url.rstrip("/") + "/embeddings"
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._opener = build_opener(_NoRedirect(), *([ProxyHandler({})] if local else []))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        body = json.dumps({"model": self.model_name, "input": [redact_text(text)[0] for text in texts]},
                          ensure_ascii=False).encode("utf-8")
        try:
            request = Request(self._url, data=body, headers=headers, method="POST")
            with self._opener.open(request, timeout=self._timeout) as response:
                payload = json.load(response)
        except (OSError, ValueError):
            raise RuntimeError("向量服务请求失败，请检查地址、认证及服务状态。") from None
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list) or len(data) != len(texts):
            raise ValueError("向量服务返回的条数与输入不符。")
        vectors: dict[int, list[float]] = {}
        for item in data:
            index = item.get("index") if isinstance(item, dict) else None
            if type(index) is not int or not 0 <= index < len(texts) or index in vectors:
                raise ValueError("向量服务返回的索引无效。")
            vector = item.get("embedding")
            if not isinstance(vector, list):
                raise ValueError("向量服务未返回有效的向量。")
            vectors[index] = vector
        return [vectors[index] for index in range(len(texts))]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def create_embedding_backend(cfg: AppConfig) -> EmbeddingBackend:
    settings = cfg.embedding
    if settings.provider == "local":
        return LocalFastEmbedBackend(settings.model, settings.cache_dir)
    if settings.provider == "openai-compatible":
        return OpenAICompatibleEmbeddingBackend(settings.model, settings.base_url,
                                                cfg.resolve_embedding_api_key(), settings.timeout_seconds)
    raise ValueError("向量服务类型无效，请使用 local 或 openai-compatible。")


def cached_local_backend(cfg: AppConfig) -> EmbeddingBackend | None:
    """只复用本地模型。目录仅作快筛，具体模型是否完整由 FastEmbed 离线加载时确认。"""
    settings = cfg.embedding
    if not settings.enabled or settings.provider != "local":
        return None
    try:
        backend = LocalFastEmbedBackend(settings.model, settings.cache_dir, local_files_only=True)
        if (backend.model_name, backend.cache_dir) in _LOCAL_MODELS or any(Path(backend.cache_dir).iterdir()):
            return backend
    except OSError:
        pass
    return None


def activation_backend(cfg: AppConfig) -> EmbeddingBackend | None:
    """冷加载复用单卡工作线程，首轮超时可先用文字，后续请求复用缓存。"""
    backend = cached_local_backend(cfg)
    if not isinstance(backend, LocalFastEmbedBackend):
        return backend
    if (backend.model_name, backend.cache_dir) in _LOCAL_MODELS:
        return backend
    if not _WARMUP_LOCK.acquire(blocking=False):
        return None
    try:
        try:
            warmup = _REFRESH_POOL.submit(backend._model, wait=True)
        except BaseException:
            _WARMUP_LOCK.release()
            raise
        warmup.add_done_callback(lambda _: _WARMUP_LOCK.release())
        warmup.result(timeout=0.6)
    except TimeoutError:
        return None
    except Exception as exc:
        _LOG.warning("本地语义模型暂不可用（%s），先用文字检索。", type(exc).__name__)
        return None
    return backend


def _normalize(values: Sequence[float]) -> array:
    if not values or any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError("向量必须是非空有限数值数组。")
    scale = max(map(abs, values))
    if not scale:
        raise ValueError("无法归一化全零向量。")
    scaled = [value / scale for value in values]
    norm = math.hypot(*scaled)
    return array("f", (value / norm for value in scaled))


def _vector_blob(values: Sequence[float]) -> tuple[int, bytes]:
    vector = _normalize(values)
    if sys.byteorder != "little":
        vector.byteswap()
    return len(vector), vector.tobytes()


def cosine_scores(query: Sequence[float], embeddings: Iterator[tuple[Any, bytes]]) -> Iterator[tuple[Any, float]]:
    """对已归一化的小端 float32 文档向量分批点积。"""
    unit_query = _normalize(query)
    try:
        import numpy as np
    except ImportError:
        np = None
    compatible = ((item, blob) for item, blob in embeddings if len(blob) == 4 * len(unit_query))
    if np is not None:
        q = np.asarray(unit_query, dtype=np.float32)
        for rows in batched(compatible, 256):
            matrix = np.frombuffer(b"".join(blob for _, blob in rows), dtype="<f4").reshape(-1, len(q))
            for (item, _), score in zip(rows, matrix @ q, strict=True):
                yield item, float(score)
    else:
        for item, blob in compatible:
            vector = array("f")
            vector.frombytes(blob)
            if sys.byteorder != "little":
                vector.byteswap()
            yield item, math.fsum(a * b for a, b in zip(vector, unit_query, strict=True))


def embedding_model_key(cfg: AppConfig, backend: EmbeddingBackend | None = None) -> str:
    """相同模型名在不同后端之间不共享缓存。"""
    model = backend.model_name if backend is not None else cfg.embedding.model
    return f"{cfg.embedding.provider}:{model}"


# 统计和检索遵循同一份已确认的缓存身份与维度。
USABLE_VECTOR = """e.dim > 0 AND typeof(e.vector_blob) = 'blob' AND length(e.vector_blob) = 4 * e.dim
    AND EXISTS (SELECT 1 FROM embedding_cache_profile AS p WHERE p.singleton = 1
                AND p.model_key = e.model_name AND p.dim = e.dim)"""


def _document_text(row: sqlite3.Row, limit: int) -> str:
    title, tags, summary, body = row[:4]
    return f"{title}\n标签: {' '.join(json.loads(tags))}\n{summary}\n{body}"[:limit]


def _store_vector(conn: sqlite3.Connection, doc_id: str, digest: str, model_key: str,
                  dim: int, blob: bytes, timestamp: str) -> int:
    return conn.execute("""
        INSERT INTO document_embeddings(doc_id, model_name, dim, vector_blob, content_sha256, updated_at)
        SELECT id, ?, ?, ?, content_sha256, ? FROM documents WHERE id = ? AND content_sha256 = ?
        AND EXISTS (SELECT 1 FROM embedding_cache_profile WHERE singleton = 1 AND model_key = ? AND dim = ?)
        ON CONFLICT(doc_id) DO UPDATE SET model_name = excluded.model_name, dim = excluded.dim,
            vector_blob = excluded.vector_blob, content_sha256 = excluded.content_sha256,
            updated_at = excluded.updated_at
    """, (model_key, dim, blob, timestamp, doc_id, digest, model_key, dim)).rowcount


def _refresh_one(cfg: AppConfig, doc_id: str, backend: EmbeddingBackend) -> str:
    """只处理已提交的活跃卡。模型切换和全库清理由显式同步负责。"""
    key = embedding_model_key(cfg, backend)
    limit = cfg.embedding.max_chars
    with open_db(cfg) as conn:
        row = conn.execute("""
            SELECT title, tags_json, summary, substr(body, 1, ?), content_sha256, rel_path
            FROM documents WHERE id = ? AND status = 'active' AND bucket IN ('inbox', 'episodic', 'projects')
        """, (limit, doc_id)).fetchone()
        if row is None or limit < 1:
            return "skipped"
        digest, rel = row[4:]
        profile = conn.execute("SELECT model_key, dim FROM embedding_cache_profile WHERE singleton = 1").fetchone()
        if profile and profile[0] != key:
            return "deferred"
        # 同一项目连续更正时，先出队的任务可能已经补齐最新版本。
        if conn.execute(f"""SELECT 1 FROM document_embeddings e
                             WHERE e.doc_id = ? AND e.content_sha256 = ? AND e.model_name = ?
                             AND {USABLE_VECTOR}""", (doc_id, digest, key)).fetchone():
            return "ready"
        if isinstance(backend, LocalFastEmbedBackend):
            backend._model(wait=True)
        expected = profile[1] if profile else len(_normalize(backend.embed_query("向量维度检查")))
        vector, = backend.embed_documents([_document_text(row, limit)])
        dim, blob = _vector_blob(vector)
        if dim != expected:
            return "deferred"

        # 手工编辑可能还未进入 SQLite。仅核验这一份原件，事务中再检查索引和缓存身份。
        root = cfg.memory_repo.resolve()
        path = root / rel
        if path.resolve() != path or not path.is_relative_to(root) or sha256_text(path.read_text(encoding="utf-8-sig")) != digest:
            return "skipped"
        with transaction(conn):
            if not conn.execute("""SELECT 1 FROM documents WHERE id = ? AND content_sha256 = ?
                                   AND rel_path = ? AND status = 'active'""", (doc_id, digest, rel)).fetchone():
                return "skipped"
            if profile is None:
                conn.execute("INSERT OR IGNORE INTO embedding_cache_profile(singleton, model_key, dim) VALUES (1, ?, ?)",
                             (key, dim))
            return "ready" if _store_vector(conn, doc_id, digest, key, dim, blob, now_iso()) else "deferred"


def _try_refresh(cfg: AppConfig, doc_id: str, backend: EmbeddingBackend) -> str:
    try:
        return _refresh_one(cfg, doc_id, backend)
    except Exception as exc:
        _LOG.warning("单卡向量更新失败（%s），保留文字索引，等待常规同步。", type(exc).__name__)
        return "deferred"


def refresh_after_write(cfg: AppConfig, doc_id: str) -> dict[str, str]:
    """在写锁和事务结束后调用。只短等热模型，慢任务继续在后台完成。"""
    if not cfg.embedding.enabled:
        return {}
    if cfg.embedding.provider != "local":
        return {"embedding_status": "skipped"}
    try:
        backend = cached_local_backend(cfg)
        if backend is None:
            return {"embedding_status": "deferred"}
        snapshot = replace(cfg, embedding=replace(cfg.embedding))
        task = _REFRESH_POOL.submit(_try_refresh, snapshot, doc_id, backend)
        try:
            status = task.result(timeout=0.03)
        except TimeoutError:
            status = "queued"
    except Exception as exc:
        _LOG.warning("单卡向量更新未启动（%s），等待常规同步。", type(exc).__name__)
        status = "deferred"
    return {"embedding_status": status}


def sync_embeddings(
    cfg: AppConfig, conn: sqlite3.Connection | None = None, *, force: bool = False,
    backend: EmbeddingBackend | None = None,
) -> dict[str, Any]:
    """增量更新向量，推理不持写锁，旧推理结果不得覆盖已更新的文档。"""
    settings = cfg.embedding
    if settings.batch_size < 1 or settings.max_chars < 1:
        raise ValueError("向量的批次大小和输入字符数必须大于零。")
    model = backend.model_name if backend is not None else settings.model
    model_key = embedding_model_key(cfg, backend)
    with (open_db(cfg) if conn is None else nullcontext(conn)) as conn:
        with transaction(conn):
            before = conn.execute("SELECT COUNT(*) FROM document_embeddings").fetchone()[0]
            index_stats = sync_index(cfg, conn=conn)
            conn.execute("DELETE FROM document_embeddings WHERE doc_id NOT IN (SELECT id FROM documents)")
            removed = before - conn.execute("SELECT COUNT(*) FROM document_embeddings").fetchone()[0]
        total = index_stats["total"]
        if not total:
            return {"model": model, "total_docs": 0, "embedded": 0, "skipped": 0, "removed": removed}

        # 使用固定的非私有查询探测维度，即便 Markdown 未变也能识别服务升级。
        backend = backend if backend is not None else create_embedding_backend(cfg)
        if isinstance(backend, LocalFastEmbedBackend):
            backend._model(wait=True)
        expected_dim = len(_normalize(backend.embed_query("向量维度检查")))
        with transaction(conn):
            conn.execute("""
                INSERT INTO embedding_cache_profile (singleton, model_key, dim) VALUES (1, ?, ?)
                ON CONFLICT(singleton) DO UPDATE SET model_key = excluded.model_key, dim = excluded.dim
            """, (model_key, expected_dim))
            removed += conn.execute("""
                DELETE FROM document_embeddings WHERE model_name != ? OR dim != ?
                    OR typeof(vector_blob) != 'blob' OR length(vector_blob) != 4 * dim
            """, (model_key, expected_dim)).rowcount
            total = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            pending = conn.execute("""
                SELECT d.id, d.content_sha256 FROM documents AS d
                LEFT JOIN document_embeddings AS e ON e.doc_id = d.id
                    AND e.model_name = ? AND e.dim = ? AND e.content_sha256 = d.content_sha256
                WHERE ? OR e.doc_id IS NULL ORDER BY d.id
            """, (model_key, expected_dim, force)).fetchall()

        embedded = 0
        for batch in batched(pending, settings.batch_size):
            captured = []
            for doc_id, digest in batch:
                row = conn.execute("""
                    SELECT title, tags_json, summary, substr(body, 1, ?) FROM documents
                    WHERE id = ? AND content_sha256 = ?
                """, (settings.max_chars, doc_id, digest)).fetchone()
                if row is not None:
                    captured.append((doc_id, digest, _document_text(row, settings.max_chars)))
            if not captured:
                continue
            vectors = backend.embed_documents([text for _, _, text in captured])
            if len(vectors) != len(captured):
                raise ValueError("向量后端返回的条数与输入不符。")
            packed = [_vector_blob(vector) for vector in vectors]
            if any(dim != expected_dim for dim, _ in packed):
                raise ValueError("文档向量与查询向量的维度不一致。")
            with transaction(conn):
                timestamp = now_iso()
                for (doc_id, digest, _), (dim, blob) in zip(captured, packed, strict=True):
                    embedded += _store_vector(conn, doc_id, digest, model_key, dim, blob, timestamp)
        return {"model": model, "total_docs": total, "embedded": embedded, "skipped": total - len(pending),
                "removed": removed}


def get_embedding_stats(conn: sqlite3.Connection, cfg: AppConfig) -> dict[str, Any]:
    """统计当前模型仍有效的向量覆盖率，不初始化模型或调用服务。"""
    settings = cfg.embedding
    total, matched = conn.execute(f"""
        SELECT COUNT(*), COUNT(e.doc_id) FROM documents AS d
        LEFT JOIN document_embeddings AS e ON e.doc_id = d.id
            AND e.model_name = ? AND e.content_sha256 = d.content_sha256 AND {USABLE_VECTOR}
    """, (embedding_model_key(cfg),)).fetchone()
    return {"enabled": settings.enabled, "provider": settings.provider, "model": settings.model,
            "embedded_count": matched, "total_docs": total}


def sync_embeddings_best_effort(cfg: AppConfig) -> None:
    """成功落盘后补齐向量；失败只记不含正文和凭据的告警。"""
    if cfg.embedding.enabled:
        try:
            sync_embeddings(cfg)
        except Exception as exc:
            _LOG.warning("向量索引未能同步（%s），已保留做梦结果。", type(exc).__name__)
