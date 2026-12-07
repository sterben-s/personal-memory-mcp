"""基于标准库的 DeepSeek 客户端与单次运行预算。"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Mapping
from http.client import HTTPException
from threading import Lock
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from personal_memory.config import AppConfig
from personal_memory.dream.prompts import _unwrap_json_fence

__all__ = ["DeepSeekClient", "LLMClient", "LLMClientError", "MockLLMClient", "TokenBudgetExceeded", "estimate_prompt_tokens"]

_LOOPBACK_HOSTS = frozenset(("127.0.0.1", "localhost", "::1"))


class LLMClientError(RuntimeError):
    """模型调用失败，错误消息不含请求或响应正文。"""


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


def _send(request: Request, timeout: float) -> bytes:
    """禁止重定向，且回环请求不经过系统代理。"""
    if urlsplit(request.full_url).hostname in _LOOPBACK_HOSTS:
        opener = build_opener(_NoRedirect(), ProxyHandler({}))
    else:
        opener = build_opener(_NoRedirect())
    with opener.open(request, timeout=timeout) as response:
        return response.read()


class DeepSeekClient:
    """发送脱敏后的 OpenAI 兼容请求，累计确认用量及未确认的请求预留。"""

    def __init__(
        self, cfg: AppConfig, *, transport: Callable[[Request, float], bytes] | None = None
    ) -> None:
        self._cfg = cfg
        self._transport = transport or _send
        self._budget_lock = Lock()
        self.tokens_used = 0
        self._usage_overrun = False

    def reset_budget(self) -> None:
        """清零用量，供下一次独立做梦运行复用同一客户端。"""
        with self._budget_lock:
            self.tokens_used = 0
            self._usage_overrun = False

    def _max_output(self, estimated_input: int) -> int:
        """计算下一次发送可安全预留的输出额度。"""
        remaining = self._cfg.dream.max_tokens_per_run - self.tokens_used
        if self._usage_overrun or remaining <= estimated_input:
            raise TokenBudgetExceeded("剩余 token 预算不足以处理本次请求。")
        return min(8192, remaining - estimated_input)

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
            raise LLMClientError("做梦服务地址须使用 HTTPS，只有本机回环地址允许 HTTP，且地址不可含认证信息、查询或片段。")
        url = base_url.rstrip("/") + "/chat/completions"
        try:
            key = cfg.resolve_dream_api_key()
        except (OSError, UnicodeError):
            raise LLMClientError("无法读取做梦服务密钥。") from None
        if key is None and local_http:
            key = "local-magpie" if cfg.dream.provider == "magpie" else "local-endpoint"
        if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
            raise LLMClientError("未配置有效的做梦服务密钥。")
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
            used = result["usage"]["total_tokens"]
            if type(used) is not int or used <= 0:
                raise ValueError
        except (KeyError, IndexError, TypeError, ValueError):
            raise LLMClientError("做梦服务未返回有效的 token 用量，已保留本次预算占用。") from None
        self.tokens_used += used - reserved
        # 服务端总用量可含思考 token，单次预留只用于发出请求前估算。
        if self.tokens_used > cfg.dream.max_tokens_per_run:
            self._usage_overrun = True
            raise TokenBudgetExceeded("累计 token 用量超出本次运行总预算，已停止发送后续请求。")
        try:
            choice = result["choices"][0]
            content = choice["message"]["content"]
            if choice.get("finish_reason") not in (None, "stop") or not isinstance(content, str):
                raise ValueError
            content = _unwrap_json_fence(content)
            if not content.strip():
                raise ValueError
        except (KeyError, IndexError, TypeError, ValueError):
            raise LLMClientError("做梦服务未返回完整的 JSON 内容。") from None
        return content

    def _request(self, url: str, payload: dict[str, Any], key: str, estimated: int) -> tuple[bytes, int]:
        """每次发送前先记账，缺少有效用量的尝试保留全额预留。"""
        for attempt in range(4):
            max_output = self._max_output(estimated)
            reserved = estimated + max_output
            request = Request(
                url, data=json.dumps({**payload, "max_tokens": max_output}, ensure_ascii=False).encode("utf-8"),
                method="POST", headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            self.tokens_used += reserved
            try:
                return self._transport(request, self._cfg.dream.timeout_seconds), reserved
            except HTTPError as exc:
                status = exc.code
                exc.close()
                if (status != 429 and not 500 <= status < 600) or attempt == 3:
                    raise LLMClientError(f"做梦服务请求失败（HTTP {status}）。") from None
            except (URLError, OSError, HTTPException):
                if attempt == 3:
                    raise LLMClientError("做梦服务网络请求失败。") from None
            except Exception:
                raise LLMClientError("做梦服务传输失败。") from None
            self._max_output(estimated)
            time.sleep(2 ** attempt)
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
