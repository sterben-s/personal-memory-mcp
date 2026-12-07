"""个人记忆的 SQLite 索引及检索接口。"""

from personal_memory.index.db import connect_db, open_db, transaction
from personal_memory.index.indexer import (
    count_pending_proposals,
    delete_document,
    get_access_stats,
    get_document_row,
    list_active_projects,
    list_core_documents,
    rebuild_index,
    record_access,
    sync_index,
    upsert_document,
)
from personal_memory.index.search import search_memories
from personal_memory.index.tokenizer import build_fts_query, segment_for_fts, tokenize_text
from personal_memory.models import SearchHit

__all__ = [
    "SearchHit",
    "build_fts_query",
    "connect_db",
    "count_pending_proposals",
    "delete_document",
    "get_access_stats",
    "get_document_row",
    "list_active_projects",
    "list_core_documents",
    "open_db",
    "rebuild_index",
    "record_access",
    "search_memories",
    "segment_for_fts",
    "sync_index",
    "tokenize_text",
    "transaction",
    "upsert_document",
]
