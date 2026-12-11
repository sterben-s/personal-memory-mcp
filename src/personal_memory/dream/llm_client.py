"""基于标准库的 DeepSeek 客户端与单次运行预算。"""

from __future__ import annotations

import json
import random
import re
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from threading import Lock
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from personal_memory.config import AppConfig
from personal_memory.dream.prompts import _unwrap_json_fence

__all__ = [
    "MAX_OUTPUT_TOKENS", "DeepSeekClient", "LLMClient", "LLMClientError", "MockLLMClient", "TokenBudgetExceeded",
    "estimate_prompt_tokens",
]

MAX_OUTPUT_TOKENS = 16_384

_LOOPBACK_HOSTS = frozenset(("127.0.0.1", "localhost", "::1"))
_MAX_ATTEMPTS = 4
_MAX_RETRY_DELAY = 60.0
_MAX_ERROR_BODY_BYTES = 65_536
_WEEKDAY = r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)"
_LONG_WEEKDAY = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
_CLOCK = r"[0-9]{2}:[0-9]{2}:[0-9]{2}"
# RFC 9110：标准 IMF-fixdate，以及接收端仍需支持的两种旧格式。
_HTTP_DATE = re.compile(
    rf"(?:{_WEEKDAY}, [0-9]{{2}} {_MONTH} [0-9]{{4}} {_CLOCK} GMT"
    rf"|{_LONG_WEEKDAY}, [0-9]{{2}}-{_MONTH}-[0-9]{{2}} {_CLOCK} GMT"
    rf"|{_WEEKDAY} {_MONTH} (?: [0-9]|[0-9]{{2}}) {_CLOCK} [0-9]{{4}})"
)


class LLMClientError(RuntimeError):
    """模型调用失败，供内置和外部客户端共用。"""


class _ServiceError(LLMClientError):
    """内置客户端生成的固定摘要，仅允许附带经过校验的 HTTP 状态码。"""


def llm_error_summary(error: LLMClientError) -> str:
    """审计只采信内置摘要。外部客户端的异常文本可能包含凭据。"""
    return str(error) if type(error) is _ServiceError else "模型调用失败。"


class TokenBudgetExceeded(LLMClientError):
    """预算已不足，当前批次须留待下次处理。"""


class LLMClient(Protocol):
    """做梦流水线依赖的最小模型接口。"""

    tokens_used: int

    def complete(self, system_prompt: str, user_prompt: str) -> str | Mapping[str, Any]:
        """返回一批提炼结果的 JSON 字符串或映射。"""
        ...


def estimate_prompt_tokens(system_prompt: str, user_prompt: str) -> int:
    """用 UTF-8 字节数及消息封装余量保守估算输入 token。"""
    return len(system_prompt.encode("utf-8")) + len(user_prompt.encode("utf-8")) + 32


class _NoRedirect(HTTPRedirectHandler):
    """禁止重定向包含认证信息的模型请求。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _ResponseBodyError(RuntimeError):
    """已经收到成功响应头，正文阶段却失败；只保存受控诊断字段。"""

    def __init__(self, status: object, *, timed_out: bool) -> None:
        self.status = status if type(status) is int and 100 <= status < 600 else None
        self.timed_out = timed_out


def _send(request: Request, timeout: float) -> bytes:
    """禁止重定向，回环绕开代理，并区分是否已收到响应头。"""
    if urlsplit(request.full_url).hostname in _LOOPBACK_HOSTS:
        opener = build_opener(_NoRedirect(), ProxyHandler({}))
    else:
        opener = build_opener(_NoRedirect())
    response = opener.open(request, timeout=timeout)
    try:
        with response:
            return response.read()
    except Exception as exc:
        raise _ResponseBodyError(response.status, timed_out=isinstance(exc, TimeoutError)) from None


def _retry_delay(retry_after: str | None, attempt: int) -> float:
    if retry_after is not None:
        value = retry_after.strip(" \t")
        if value.isascii() and value.isdecimal():
            return min(_MAX_RETRY_DELAY, float(value))
        if _HTTP_DATE.fullmatch(value):
            try:
                deadline = parsedate_to_datetime(value)
                if deadline.tzinfo is None:
                    deadline = deadline.replace(tzinfo=timezone.utc)
                return min(_MAX_RETRY_DELAY, max(0.0, deadline.timestamp() - time.time()))
            except (ValueError, OverflowError, OSError):
                pass
    # 不按当前状态码切换基数，避免 429 转 5xx/408 后退避倒退。
    return min(_MAX_RETRY_DELAY, 5 * 2 ** attempt * random.uniform(1.0, 1.25))


def _http_summary(status: int | None) -> str:
    if status is None:
        return "做梦服务 HTTP 请求失败。"
    if 500 <= status < 600:
        return f"HTTP {status} 服务端错误。"
    detail = {401: "认证失败", 403: "访问被拒绝", 408: "请求超时", 429: "限流"}
    return f"HTTP {status} {detail.get(status, '请求失败')}。"


def _reported_usage(result: Any) -> int | None:
    try:
        used = result["usage"]["total_tokens"]
    except (KeyError, TypeError):
        return None
    return used if type(used) is int and used >= 0 else None


def _http_error_usage(error: HTTPError) -> int | None:
    """完整错误正文无有效用量时返回 0，读不完整时返回 None，不能据此退还预留。"""
    try:
        with error:
            raw = error.read(_MAX_ERROR_BODY_BYTES + 1)
    except (OSError, HTTPException):
        return None
    if len(raw) > _MAX_ERROR_BODY_BYTES:
        return None
    # 有长度声明的响应也可能提前断开，但 read(n) 不一定抛 IncompleteRead。
    headers = error.headers
    if headers is not None and not headers.get("Transfer-Encoding"):
        length = headers.get("Content-Length", "").strip()
        if length.isascii() and length.isdecimal() and float(length) > len(raw):
            return None
    try:
        return _reported_usage(json.loads(raw)) or 0
    except (ValueError, RecursionError):
        return 0


class DeepSeekClient:
    """发送脱敏后的 OpenAI 兼容请求，在预算内预留并结算请求用量。"""

    def __init__(
        self, cfg: AppConfig, *, transport: Callable[[Request, float], bytes] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._cfg = cfg
        self._transport = transport or _send
        self._sleep = time.sleep if sleep_fn is None else sleep_fn
        self._budget_lock = Lock()
        self.tokens_used = 0
        self._budget_blocked = False

    def reset_budget(self) -> None:
        """清零用量，供下一次独立做梦运行复用同一客户端。"""
        with self._budget_lock:
            self.tokens_used = 0
            self._budget_blocked = False

    def _max_output(self, estimated_input: int) -> int:
        """计算下一次发送可安全预留的输出额度。"""
        remaining = self._cfg.dream.max_tokens_per_run - self.tokens_used
        if self._budget_blocked or remaining <= estimated_input:
            raise TokenBudgetExceeded("剩余 token 预算不足以处理本次请求。")
        return min(MAX_OUTPUT_TOKENS, remaining - estimated_input)

    def _settle_usage(self, reserved: int, used: int) -> None:
        self.tokens_used += used - reserved
        # 服务端总用量可含思考 token，单次预留只用于发出请求前估算。
        if self.tokens_used > self._cfg.dream.max_tokens_per_run:
            self._budget_blocked = True
            raise TokenBudgetExceeded("累计 token 用量超出本次运行总预算，已停止发送后续请求。") from None

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """在公开发送入口强制脱敏，再按逐次发送预算处理重试。"""
        from personal_memory.harvest.redactor import redact_text

        system_prompt, _ = redact_text(system_prompt)
        user_prompt, _ = redact_text(user_prompt)
        with self._budget_lock:
            return self._complete(system_prompt, user_prompt)

    def _complete(self, system_prompt: str, user_prompt: str) -> str:
        """在独占预算计算的上下文内发送已脱敏的提示词。"""
        cfg = self._cfg
        estimated = estimate_prompt_tokens(system_prompt, user_prompt)
        self._max_output(estimated)

        base_url = cfg.dream.base_url
        try:
            parsed_url = urlsplit(base_url)
            host = parsed_url.hostname
            port = parsed_url.port
            authority_host = "[::1]" if host == "::1" else host
            authority = authority_host if port is None else f"{authority_host}:{port}"
            # 核对完整回环 authority，防止 IPv6 方括号后附带其他主机字符。
            local_http = (parsed_url.scheme == "http" and host in _LOOPBACK_HOSTS
                          and parsed_url.netloc.lower() == authority)
            allowed = (
                (parsed_url.scheme == "https" or local_http)
                and bool(parsed_url.hostname)
                and parsed_url.username is None
                and parsed_url.password is None
                and (port is None or port > 0)
                and not any(c in "?#\\" or c.isspace() or ord(c) < 32 or ord(c) == 127 for c in base_url)
            )
        except ValueError:
            allowed = False
        if not allowed:
            raise _ServiceError("做梦服务地址须使用 HTTPS，只有本机回环地址允许 HTTP，且地址不可含认证信息、查询或片段。")
        url = base_url.rstrip("/") + "/chat/completions"
        try:
            key = cfg.resolve_dream_api_key()
        except (OSError, UnicodeError):
            raise _ServiceError("无法读取做梦服务密钥。") from None
        if key is None and local_http:
            key = "local-magpie" if cfg.dream.provider == "magpie" else "local-endpoint"
        if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
            raise _ServiceError("未配置有效的做梦服务密钥。")
        payload = {
            "model": cfg.dream.model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        raw, reserved = self._request(url, payload, key, estimated)
        try:
            result = json.loads(raw)
            used = _reported_usage(result)
            if not used:
                raise ValueError
        except (TypeError, ValueError, RecursionError):
            # 无 Content-Length 的截断可能只在 JSON 解析时暴露；无法确认用量就不能继续发送。
            self._budget_blocked = True
            raise _ServiceError("做梦服务未返回有效的 token 用量，已保留本次预算占用并停止本轮请求。") from None
        self._settle_usage(reserved, used)
        try:
            choice = result["choices"][0]
            content = choice["message"]["content"]
            if choice.get("finish_reason") not in (None, "stop") or not isinstance(content, str):
                raise ValueError
            content = _unwrap_json_fence(content)
            if not content.strip():
                raise ValueError
        except (KeyError, IndexError, TypeError, ValueError):
            raise _ServiceError("做梦服务未返回完整的 JSON 内容。") from None
        return content

    def _request(self, url: str, payload: dict[str, Any], key: str, estimated: int) -> tuple[bytes, int]:
        """每次发送前预留预算；收到响应头后读不完整时保留预留并停止本轮请求。"""
        for attempt in range(_MAX_ATTEMPTS):
            max_output = self._max_output(estimated)
            reserved = estimated + max_output
            request = Request(
                url, data=json.dumps({**payload, "max_tokens": max_output}, ensure_ascii=False).encode("utf-8"),
                method="POST", headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            self.tokens_used += reserved
            status = None
            retry_after = None
            last_attempt = attempt == _MAX_ATTEMPTS - 1
            try:
                return self._transport(request, self._cfg.dream.timeout_seconds), reserved
            except _ResponseBodyError as exc:
                # 已看到成功响应头，不可把正文中断当成发送失败退还预留。
                self._budget_blocked = True
                status_label = f"HTTP {exc.status} " if exc.status is not None else "做梦服务"
                detail = "正文读取超时" if exc.timed_out else "正文读取中断"
                raise _ServiceError(f"{status_label}{detail}，无法确认用量；已保留预留并停止本轮请求。") from None
            except HTTPError as exc:
                if type(exc.code) is int and 100 <= exc.code < 600:
                    status = exc.code
                used = _http_error_usage(exc)
                if used is None:
                    # 未知用量可能超过单次预留，不能把余下预算用于重试或其他批次。
                    self._budget_blocked = True
                    raise _ServiceError(
                        f"{_http_summary(status)}错误响应不完整，无法确认用量；已保留预留并停止本轮请求。"
                    ) from None
                self._settle_usage(reserved, used)
                retryable = status in (408, 429) or (status is not None and 500 <= status < 600)
                if last_attempt or not retryable:
                    raise _ServiceError(_http_summary(status)) from None
                if exc.headers is not None:
                    retry_after = exc.headers.get("Retry-After")
            except (OSError, HTTPException) as exc:
                self._settle_usage(reserved, 0)
                if last_attempt:
                    if isinstance(exc, URLError) and isinstance(exc.reason, TimeoutError):
                        summary = "做梦服务连接超时。"
                    elif isinstance(exc, TimeoutError):
                        summary = "做梦服务连接或读取超时。"
                    else:
                        summary = "做梦服务网络异常。"
                    raise _ServiceError(summary) from None
            except Exception:
                self._settle_usage(reserved, 0)
                raise _ServiceError("做梦服务传输失败。") from None
            self._max_output(estimated)
            self._sleep(_retry_delay(retry_after, attempt))
        raise AssertionError("重试循环未返回结果。")


class MockLLMClient:
    """按顺序返回测试响应，使用指定的每批 token 用量且无需网络。"""

    def __init__(
        self, responses: Iterable[tuple[str | Mapping[str, Any], int]], *, max_tokens: int | None = None
    ) -> None:
        self._responses = iter(responses)
        self._limit = max_tokens
        self.tokens_used = 0
        self.calls: list[tuple[str, str]] = []

    def reset_budget(self) -> None:
        """清零用量，本次尚未读取的响应继续按顺序提供。"""
        self.tokens_used = 0

    def complete(self, system_prompt: str, user_prompt: str) -> str | Mapping[str, Any]:
        """记录本次调用并返回预设响应。"""
        self.calls.append((system_prompt, user_prompt))
        try:
            response, used = next(self._responses)
        except StopIteration:
            raise LLMClientError("模拟做梦响应已用完。") from None
        self.tokens_used += used
        if self._limit is not None and self.tokens_used > self._limit:
            raise TokenBudgetExceeded("模拟做梦响应超出 token 预算。")
        return response
