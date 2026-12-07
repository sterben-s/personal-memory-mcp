"""验证 Markdown 的编码、往返解析和原子替换。"""

import hashlib
import os
from dataclasses import replace
from pathlib import Path

import pytest

from personal_memory.models import MemoryDocument
from personal_memory.storage.markdown_io import (
    atomic_write_text,
    parse_markdown_file,
    serialize_document,
    slugify_filename,
)


def test_utf8_lf_and_lossless_round_trip(tmp_path: Path) -> None:
    """中文、冒号、单双引号与多行正文在换行规范化后保持不变。"""
    doc = MemoryDocument(
        id="round-trip",
        rel_path="episodic/round-trip.md",
        bucket="episodic",
        title='中文标题：他说: "保留"，我说: \'可以\'',
        body='第一行: "中文"\r\n\r\n> 第二行: \'原样保留\'\r末行',
        tier="hot",
        pinned=True,
        salience=0.875,
        project="编码测试",
        source_agent="manual",
        tags=["中文", '版本: "甲"', "yes"],
        supersedes=["旧记录"],
        related_ids=["相关记录"],
        valid_until="2026-12-01T16:30:00+08:00",
        created_at="2026-12-01T09:00:00+08:00",
        updated_at="2026-12-01T09:30:00+08:00",
        extra_meta={"details": {"引号": '甲: "乙"', "enabled": True}},
    )
    path = tmp_path / doc.rel_path
    serialized = serialize_document(doc)
    atomic_write_text(path, "﻿" + serialized.replace("\n", "\r\n").rstrip("\r\n"))
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in raw
    assert raw.decode("utf-8") == serialized
    assert raw.endswith(b"\n") and not raw.endswith(b"\n\n")

    parsed, digest = parse_markdown_file(path, doc.rel_path, doc.bucket)
    assert parsed == replace(doc, body='第一行: "中文"\n\n> 第二行: \'原样保留\'\n末行')
    assert digest == hashlib.sha256(raw).hexdigest()
    assert serialize_document(parsed).encode("utf-8") == raw


@pytest.mark.parametrize(("raw_date", "expected"), [
    ("2028-02-29", "2028-02-29"), ("2026-02-29", ""), ("2099-03-40", ""), ("null", ""),
])
def test_frontmatter_valid_until_accepts_yaml_dates_and_ignores_invalid_values(tmp_path, raw_date, expected):
    rel = "episodic/样例.md"
    path = tmp_path / rel
    original = atomic_write_text(path, f"---\nid: example\nvalid_until: {raw_date}\n---\n\n正文。")
    doc, _ = parse_markdown_file(path, rel, "episodic")
    assert (doc.id, doc.body, doc.valid_until) == ("example", "正文。", expected)
    assert path.read_bytes() == original


def test_invalid_frontmatter_uses_defaults_and_warns_on_stderr(
    tmp_path: Path, capfdbinary: pytest.CaptureFixture[bytes]
) -> None:
    """忽略无法解析的元数据，保留正文、哈希和磁盘原件。"""
    rel_path = "episodic/broken.md"
    path = tmp_path / rel_path
    body = "# 正文标题\n\n正文可读。"
    atomic_write_text(path, f'---\nid: broken-declared-id\nproject: ignored\ntitle: "未闭合\n---\n\n{body}')
    original = path.read_bytes()
    mtime = path.stat().st_mtime_ns

    doc, digest = parse_markdown_file(path, rel_path, "episodic")
    captured = capfdbinary.readouterr()
    assert captured.out == b""
    warning = captured.err.decode("utf-8")
    assert rel_path in warning and "YAML Frontmatter" in warning
    assert "未闭合" not in warning and "Traceback" not in warning
    expected_id = f"doc_{hashlib.sha1(rel_path.encode('utf-8')).hexdigest()[:12]}"
    assert (doc.id, doc.title, doc.body) == (expected_id, "正文标题", body)
    assert (doc.tier, doc.status, doc.project, doc.tags) == ("warm", "active", "", [])
    assert doc.extra_meta == {"frontmatter_error": True}
    assert "frontmatter_error:" not in serialize_document(doc)
    assert digest == hashlib.sha256(original).hexdigest()
    assert (path.read_bytes(), path.stat().st_mtime_ns) == (original, mtime)


def test_write_replaces_from_staged_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """替换时旧目标仍可读，且同目录暂存文件已写入完整规范化内容。"""
    path = tmp_path / "atomic.md"
    path.write_bytes(b"old\n")
    real_fsync = os.fsync
    real_replace = os.replace
    operations: list[str] = []
    expected = "新内容: \"甲\"\n第二行\n".encode("utf-8")

    def observe_fsync(fd: int) -> None:
        operations.append("fsync")
        real_fsync(fd)

    def observe_replace(source: Path, destination: Path) -> None:
        operations.append("replace")
        assert source.parent == destination.parent == tmp_path
        assert source.name.startswith(f".{path.name}.") and source.suffix == ".tmp"
        assert source.read_bytes() == expected
        assert destination.read_bytes() == b"old\n"
        real_replace(source, destination)

    monkeypatch.setattr(os, "fsync", observe_fsync)
    monkeypatch.setattr(os, "replace", observe_replace)
    atomic_write_text(path, '﻿新内容: "甲"\r\n第二行')
    assert operations == ["fsync", "replace"]
    assert path.read_bytes() == expected
    assert list(tmp_path.iterdir()) == [path]


def test_replace_failure_keeps_target_and_cleans_temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """替换失败时保留原文件并清理已写入的暂存文件。"""
    path = tmp_path / "atomic.md"
    path.write_bytes(b"old\n")

    def fail_replace(source: Path, destination: Path) -> None:
        assert source.is_file() and destination == path
        raise OSError("模拟替换失败")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="模拟替换失败"):
        atomic_write_text(path, "新内容")
    assert path.read_bytes() == b"old\n"
    assert list(tmp_path.iterdir()) == [path]


def test_windows_reserved_device_names() -> None:
    """所有设计列出的设备名均被净化，并覆盖大小写及首尾空格。"""
    reserved = ["CON", "prn", "AuX", "NUL"]
    reserved.extend(f"{prefix}{n}" for prefix in ("COM", "LPT") for n in range(1, 10))
    for name in reserved:
        assert slugify_filename(f"  {name}  ") == f"doc-{name}"


def test_windows_invalid_characters_and_length() -> None:
    """过滤非法字符、控制字符、末尾点与空格，保留合法中文。"""
    assert slugify_filename('项<>:"/\\|?*\x00\x1f目 . ') == "项-目"
    assert slugify_filename("\x01.*?") == "untitled"
    assert slugify_filename("长" * 60) == "长" * 48
    assert slugify_filename("研发-检索", max_len=3) == "研发"
