"""T9 验证六类模拟凭据的脱敏、正常文本保留及入箱前拦截。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from personal_memory.config import AppConfig
from personal_memory.harvest.base import HarvestChunk, write_harvest_chunks
from personal_memory.harvest.redactor import redact_text
from personal_memory.index import open_db


PEM_BEGIN = "-----BEGIN"

CASES = [
    ("API_KEY", "OpenAI sk-" + "Q7az_9x-" * 3, "OpenAI [REDACTED:API_KEY]"),
    ("API_KEY", "DeepSeek sk-" + "A" * 32, "DeepSeek [REDACTED:API_KEY]"),
    ("API_KEY", "Anthropic sk-ant-" + "B_1" * 8, "Anthropic [REDACTED:API_KEY]"),
    *[("GITHUB_TOKEN", f"{prefix}_" + "A7" * 12, "[REDACTED:GITHUB_TOKEN]")
      for prefix in ("ghp", "gho", "ghu", "ghs", "ghr")],
    ("GITHUB_TOKEN", "_".join(("github", "pat", "")) + "A_b_02" * 4, "[REDACTED:GITHUB_TOKEN]"),
    ("TOKEN", "AKIA" + "AB12" * 4, "[REDACTED:TOKEN]"),
    ("TOKEN", "Bearer\t" + "AA.x-y_0" * 3, "[REDACTED:TOKEN]"),
    ("TOKEN", "bearer    " + "f4" * 10, "[REDACTED:TOKEN]"),
    ("TOKEN", "Bearer test+AA/bB~Cc.dD_eE==", "[REDACTED:TOKEN]"),
    *[("PRIVATE_KEY", f"{PEM_BEGIN} {kind}PRIVATE KEY-----\r\nFIXTURE-ONLY\nsecond-line\n-----END {kind}PRIVATE KEY-----",
       "[REDACTED:PRIVATE_KEY]") for kind in ("", "RSA ", "EC ", "OPENSSH ", "ENCRYPTED ")],
    ("SECRET", "PASSWORD = fixture-42", "PASSWORD = [REDACTED:SECRET]"),
    ("SECRET", "passwd: 'fixture with spaces'", "passwd: '[REDACTED:SECRET]'"),
    ("SECRET", '"pwd": "fixture\\\"only"', '"pwd": "[REDACTED:SECRET]"'),
    ("SECRET", "client-secret: fixture", "client-secret: [REDACTED:SECRET]"),
    ("SECRET", "apiKey=`fixture-42`", "apiKey=`[REDACTED:SECRET]`"),
    ("SECRET", "ACCESS_TOKEN: fixture-42", "ACCESS_TOKEN: [REDACTED:SECRET]"),
    ("CONN_URI", "postgresql+psycopg://fixture-user:fixture%40pass@localhost:5432/test", "[REDACTED:CONN_URI]"),
    ("CONN_URI", "`redis://fixture-user:simple-test@127.0.0.1:6379/0`", "`[REDACTED:CONN_URI]`"),
    ("CONN_URI", '"mongodb+srv://fixture:fake-key@example.invalid/demo"', '"[REDACTED:CONN_URI]"'),
]


@pytest.mark.parametrize(("category", "original", "expected"), CASES)
def test_t9_redacts_each_credential(category: str, original: str, expected: str) -> None:
    """逐种核对精确替换文本、计数和二次脱敏幂等。"""
    assert redact_text(original) == (expected, {category: 1})
    assert redact_text(expected) == (expected, {})


def test_t9_mixed_input_contains_no_fixture_secrets() -> None:
    """同一条批量输入涵盖六类凭据，输出中没有原始明文。"""
    text = "\n".join(original for _, original, _ in CASES)
    masked, counts = redact_text(text)
    assert counts == Counter(category for category, _, _ in CASES)
    assert masked == "\n".join(expected for _, _, expected in CASES)
    assert not any(original in masked for _, original, _ in CASES)
    assert "FIXTURE-ONLY" not in masked and "second-line" not in masked
    assert "fixture%40pass" not in masked and "fixture-42" not in masked


def test_t9_container_inside_assignment_is_redacted_as_a_unit() -> None:
    """整段密钥优先于外层 secret 赋值，避免漏掉 PEM 的后续各行。"""
    value = f'secret="{PEM_BEGIN} PRIVATE KEY-----\nfixture-private-payload\n-----END PRIVATE KEY-----"'
    assert redact_text(value) == ('secret="[REDACTED:PRIVATE_KEY]"', {"PRIVATE_KEY": 1})


@pytest.mark.parametrize("quote", ['"', "'", "`"])
def test_quoted_pem_with_trailing_secret_is_fully_redacted(quote: str) -> None:
    """同一引号值内的 PEM、明文残尾和换行一并清除。"""
    raw = (f"password={quote}{PEM_BEGIN} PRIVATE KEY-----\nfixture-body\n-----END PRIVATE KEY-----"
           f"\nfixture secret tail{quote}\n下一个字段保留")
    expected = f"password={quote}[REDACTED:SECRET]{quote}\n下一个字段保留"
    assert redact_text(raw) == (expected, {"PRIVATE_KEY": 1, "SECRET": 1})
    assert redact_text(expected) == (expected, {})


@pytest.mark.parametrize("text", [
    "本地检索使用 SQLite WAL 与分词索引。建议先用两份技术笔记验证查询表现。",
    "文档 https://example.invalid:8443/docs?mode=demo，仓库 ssh://git@example.invalid/project.git",
    "`access_token_cache`、`DEFAULT_PASSWORD_LENGTH`、`notpassword = fixture_name`、`password = short`。",
    "示意：sk-short、" + "ghp" + "_example、Bearer demo、AKIAshort。",
])
def test_t9_keeps_non_secret_text(text: str) -> None:
    """正常中文、无密码 URL 和普通代码标识符不受影响。"""
    assert redact_text(text) == (text, {})


@pytest.mark.parametrize("legacy_flag", [True, False])
def test_t9_harvest_writes_only_redacted_text(
    memory_cfg: AppConfig, capsys: pytest.CaptureFixture[str], legacy_flag: bool,
) -> None:
    """脱敏不能被旧配置关闭，Markdown、SQLite 和预览都不保留明文。"""
    cfg = memory_cfg
    cfg.harvest.redact_secrets = legacy_flag
    secret = "sk-" + "A7b_" * 6
    chunk = HarvestChunk("fixture", "session-1", "demo", f"用户误贴 {secret}")
    dry = write_harvest_chunks(cfg, [chunk], dry_run=True)
    assert dry == {"chunks": 1, "written": 0, "redactions": {"API_KEY": 1}}
    assert not list(cfg.memory_repo.iterdir())
    result = write_harvest_chunks(cfg, [chunk])
    assert result == {"chunks": 1, "written": 1, "redactions": {"API_KEY": 1}}
    output = capsys.readouterr()
    assert not output.out and secret not in output.err
    assert ("harvest.redact_secrets=false" in output.err) is not legacy_flag
    paths: list[Path] = list((cfg.memory_repo / "inbox" / "pending").glob("*.md"))
    assert len(paths) == 1
    saved = paths[0].read_text(encoding="utf-8")
    assert secret not in saved and "[REDACTED:API_KEY]" in saved
    assert "kind: harvest_chunk" in saved and "session_id: session-1" in saved
    with open_db(cfg) as conn:
        assert conn.execute("SELECT body FROM documents").fetchone()[0] == "用户误贴 [REDACTED:API_KEY]"
