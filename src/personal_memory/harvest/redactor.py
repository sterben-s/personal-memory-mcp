"""本地纯文本凭据脱敏，不读取文件或访问网络。"""

from __future__ import annotations

import re
from collections import Counter

# 优先处理整段凭据，避免内部键名或令牌被单独替换后留下其余明文。
_CONTAINERS = re.compile(
    r"(?P<PRIVATE_KEY>-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----)"
    r"|(?P<CONN_URI>(?<![a-zA-Z0-9+.-])[a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@]+:[^/\s@]+@[^\s\"'`<>]+)"
)
_RULES = re.compile(
    r"(?P<API_KEY>sk-(?:ant-)?[A-Za-z0-9_-]{16,})"
    r"|(?P<GITHUB_TOKEN>(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github[_]pat[_][A-Za-z0-9_]{20,})"
    r"|(?P<TOKEN>AKIA[0-9A-Z]{16}|(?i:\bBearer)\s+[A-Za-z0-9._~+/\-]{16,}=*)"
    r"|(?P<SECRET>(?P<key>(?<![^\W_])(?i:password|passwd|pwd|secret|api[_-]?key|access[_-]?token)"
    r"[\"'`]?[ \t]*[:=]\s*)"
    r"(?P<value>\"(?:\\[\s\S]|[^\"\\]){6,}\"|'(?:\\[\s\S]|[^'\\]){6,}'|`[^`]{6,}`"
    r"|[\"'`]?[^\s\"'`,;]{6,}))"
)
_REDACTED = re.compile(r"\[REDACTED:(?:API_KEY|GITHUB_TOKEN|TOKEN|PRIVATE_KEY|SECRET|CONN_URI)\]")


def redact_text(text: str) -> tuple[str, dict[str, int]]:
    """替换六类凭据，返回处理后的正文和非零分类计数。"""
    counts: Counter[str] = Counter()

    def replace(match: re.Match[str]) -> str:
        """直接替换整段凭据，赋值场景保留键名和分隔符。"""
        category = match.lastgroup
        assert category is not None
        marker = f"[REDACTED:{category}]"
        if category != "SECRET":
            counts[category] += 1
            return marker
        value = match["value"]
        opener = value[0] if value[0] in "\"'`" else ""
        closer = opener if opener and value.endswith(opener) else ""
        inner = value[len(opener):len(value) - len(closer)]
        # 只有完整值已是占位符才跳过，前缀占位符后面仍可能有凭据。
        if _REDACTED.fullmatch(inner):
            return match[0]
        counts[category] += 1
        return f"{match['key']}{opener}{marker}{closer}"

    text = _CONTAINERS.sub(replace, text)
    return _RULES.sub(replace, text), dict(counts)
