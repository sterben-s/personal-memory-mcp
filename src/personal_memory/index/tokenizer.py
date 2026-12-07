"""中文搜索分词与 FTS5 查询词元转义。"""

from __future__ import annotations

import logging
import re
from typing import Literal

import jieba

jieba.setLogLevel(logging.WARNING)

__all__ = ["tokenize_text", "segment_for_fts", "build_fts_query"]

_STOP_WORDS = frozenset("的了在是我有和与及或也就都而着地得把被这那你他她它们")
_TECH_IDENTIFIER = re.compile(r"[a-zA-Z0-9]+(?:[-_]+[a-zA-Z0-9]+)+")
_TECH_SEPARATOR = re.compile(r"[-_]+")


def tokenize_text(text: str) -> list[str]:
    """按搜索模式切分文本，保留技术标识符及其组成词。"""
    tokens: list[str] = []
    start = 0
    for match in _TECH_IDENTIFIER.finditer(text):
        tokens.extend(jieba.cut_for_search(text[start:match.start()]))
        identifier = match.group()
        tokens.append(identifier)
        tokens.extend(_TECH_SEPARATOR.split(identifier))
        start = match.end()
    tokens.extend(jieba.cut_for_search(text[start:]))
    return [token for token in tokens if token not in _STOP_WORDS and any(c.isalnum() for c in token)]


def segment_for_fts(text: str) -> str:
    """以单空格拼接分词结果，作为全文索引的输入。"""
    return " ".join(tokenize_text(text))


def build_fts_query(tokens: list[str], mode: Literal["AND", "OR"]) -> str:
    """去重并逐项加引号，构造只含指定连接符的 FTS5 表达式。"""
    if mode not in ("AND", "OR"):
        raise ValueError(f"不支持的 FTS5 连接符：{mode}")
    cleaned = dict.fromkeys(token.replace("\x00", " ").strip() for token in tokens)
    quoted = ['"' + token.replace('"', '""') + '"' for token in cleaned if token]
    return f" {mode} ".join(quoted)
