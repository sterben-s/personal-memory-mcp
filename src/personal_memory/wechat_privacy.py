"""微信正文与身份的本地脱敏。旧版数字规则也用于重放时计算兼容摘要。"""

from __future__ import annotations

import re
import unicodedata


_NUMBER_SPACE = r"[ \t  　]"
_PHONE_SEPARATOR = rf"(?:{_NUMBER_SPACE}*-{_NUMBER_SPACE}*|{_NUMBER_SPACE}+)?"
_SENSITIVE_NUMBER = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"(?P<ID_CARD>[0-9]{6}(?:18|19|20)[0-9]{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])[0-9]{3}[0-9Xx])"
    rf"|(?P<PHONE>1[3-9][0-9]{_PHONE_SEPARATOR}[0-9]{{4}}{_PHONE_SEPARATOR}[0-9]{{4}})"
    rf"|(?P<BANK_CARD>[0-9]{{4}}(?:{_NUMBER_SPACE}+[0-9]{{4}}){{3,}}(?:{_NUMBER_SPACE}+[0-9]{{1,3}})?|[0-9]{{16,19}})"
    r")(?![A-Za-z0-9_])"
)
_SEP = r"[ \t.·‐‑‒–—−-]*"
_IDENTIFIERS = re.compile(
    r"(?P<EMAIL>(?<![a-z0-9.!#$%&'*+/=?^_`{|}~-])[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)+)"
    r"|(?P<WECHAT>(?<![a-z0-9_.-])[a-z0-9_.-]+@(?:chatroom|im\.chatroom)|wxid_[a-z0-9_.-]+|wechat-[0-9a-f]{24})"
    rf"|(?P<PHONE>(?<![a-z0-9_])(?:\+?86{_SEP})?1{_SEP}[3-9](?:{_SEP}[0-9]){{9}}(?![a-z0-9_]))",
    re.IGNORECASE | re.ASCII,
)
_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f​-‏‪-‮⁠-⁯﻿\ud800-\udfff]")


def _valid_bank_card(number: str) -> bool:
    """去掉分组空格，只把通过 Luhn 校验的 16 至 19 位数字视作卡号。"""
    digits = re.sub(_NUMBER_SPACE, "", number)
    if not 16 <= len(digits) <= 19:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        value = int(digit) * (2 if index % 2 else 1)
        total += value if value < 10 else value - 9
    return total % 10 == 0


def _number_marker(match: re.Match[str]) -> str:
    if match.lastgroup == "BANK_CARD" and not _valid_bank_card(match[0]):
        return match[0]
    return f"[REDACTED:{match.lastgroup}]"


def _redact_numbers(text: str) -> str:
    return _SENSITIVE_NUMBER.sub(_number_marker, text)


_CREDENTIAL_BOUNDARY = re.compile(
    r'(?<=[㐀-鿿])(?=password|passwd|pwd|secret|api[_-]?key|access[_-]?token|bearer\s)', re.I,
)


def _credentials(text: str) -> tuple[str, dict[str, int]]:
    from personal_memory.harvest.redactor import redact_text

    # 通用规则将紧邻键名的汉字视为单词的一部分。仅在命中凭据时保留补入的分隔符。
    cleaned, hits = redact_text(_CREDENTIAL_BOUNDARY.sub(' ', text))
    return (cleaned if hits else text), hits


def clean_wechat_text(text: str) -> str:
    """用兼容字符副本识别敏感串，保留未命中区间的原始标点和文字。"""
    text = _CONTROLS.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = _credentials(text)[0]
    shadow = unicodedata.normalize("NFKC", text)
    if shadow != text:
        # 全角凭据键或分隔符也需屏蔽。不能把正规化后的身份作为原身份接受。
        redacted, hits = _credentials(shadow)
        if hits:
            return _IDENTIFIERS.sub(_number_marker, _redact_numbers(redacted))
    if shadow == text:
        return _IDENTIFIERS.sub(_number_marker, _redact_numbers(text))
    if not (_IDENTIFIERS.search(shadow) or _SENSITIVE_NUMBER.search(shadow)):
        return text
    # 兼容字符可能展开为多字符，只为存在命中的文本建立原文位置映射。
    pieces = [unicodedata.normalize("NFKC", char) for char in text]
    shadow = "".join(pieces)
    positions = [i for i, piece in enumerate(pieces) for _ in piece]
    spans = sorted((m.start(), m.end(), _number_marker(m)) for rule in (_IDENTIFIERS, _SENSITIVE_NUMBER)
                   for m in rule.finditer(shadow) if _number_marker(m) != m[0])
    output = []
    start = 0
    for left, right, marker in spans:
        if positions[left] < start:
            continue
        output.extend((text[start:positions[left]], marker))
        start = positions[right - 1] + 1
    return "".join(output) + text[start:]
