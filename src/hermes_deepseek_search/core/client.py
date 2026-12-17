"""Async client for the DeepSeek Search & Fetch API (``/v1/tools/search``, ``/v1/tools/fetch``).

Hermes-free by design: the Hermes provider (Phase 2) and a future MCP server both wrap this.
Use as ``async with DeepSeekClient(key) as client`` — an ``httpx.AsyncClient`` is bound to the
event loop that opened it, so do not share one instance across loops.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import random
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from hermes_deepseek_search import __version__
from hermes_deepseek_search.core.errors import (
    DeepSeekError,
    MissingApiKeyError,
    NetworkError,
    ResponseParseError,
    ValidationError,
    error_from_response,
)
from hermes_deepseek_search.core.models import FetchResult, SearchResponse, SearchResult
from hermes_deepseek_search.core.validation import (
    clamp_count,
    validate_base_url,
    validate_localization,
    validate_ori_question,
    validate_query,
    validate_url,
)

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.deepseek.com"
API_KEY_ENV = "DEEPSEEK_API_KEY"
_SEARCH_PATH = "/v1/tools/search"
_FETCH_PATH = "/v1/tools/fetch"
_SEARCH_LABEL = "DeepSeek Search"
_FETCH_LABEL = "DeepSeek Fetch"
_MAX_RETRY_AFTER = 30.0
_MAX_BACKOFF_EXP = 62
_DEFAULT_MAX_RESPONSE_BYTES = 20 * 1024 * 1024
_MAX_ERROR_BODY_BYTES = 64 * 1024


def backoff_delay(
    attempt: int,
    *,
    base: float,
    cap: float,
    retry_after: float | None = None,
    rand: Callable[[], float] = random.random,
) -> float:
    """Seconds to wait before retry ``attempt`` (0-based): a server ``Retry-After`` wins (capped at 30s),
    else equal-jitter exponential backoff — half fixed, half random — so 429s never re-fire at ~0s."""
    if retry_after is not None:
        return min(max(0.0, retry_after), _MAX_RETRY_AFTER)
    ceiling = min(cap, base * (2 ** min(max(0, attempt), _MAX_BACKOFF_EXP)))
    return ceiling / 2 + rand() * ceiling / 2


def _validate_api_key(api_key: str) -> str:
    if api_key is None or (isinstance(api_key, str) and not api_key.strip()):
        raise MissingApiKeyError(f"{API_KEY_ENV} is not set.")
    if not isinstance(api_key, str):
        raise ValidationError(f"{API_KEY_ENV} must be a string.")
    stripped = api_key.strip()
    if not stripped.isascii() or any(c.isspace() or not c.isprintable() for c in stripped):
        raise ValidationError(f"{API_KEY_ENV} contains invalid characters.")
    return stripped


def _validate_float(value: float, *, name: str, positive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValidationError(f"{name} must be a finite number.")
    if (value <= 0) if positive else (value < 0):
        raise ValidationError(f"{name} must be {'greater than 0' if positive else 'non-negative'}.")
    return float(value)


def _validate_int(value: int, *, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValidationError(f"{name} must be an integer >= {minimum}.")
    return value


async def _read_limited(resp: httpx.Response, limit: int, *, label: str, truncate: bool = False) -> bytes:
    if not truncate and (cl := resp.headers.get("content-length")) is not None:
        try:
            content_length = int(cl)
        except ValueError:
            content_length = None
        if content_length is not None and content_length > limit:
            raise ResponseParseError(f"{label} response exceeded {limit} bytes.")
    buf = bytearray()
    async for chunk in resp.aiter_bytes():
        remaining = limit - len(buf)
        if len(chunk) > remaining:
            if truncate:
                buf.extend(chunk[:remaining])
                break
            raise ResponseParseError(f"{label} response exceeded {limit} bytes.")
        buf.extend(chunk)
    return bytes(buf)


class DeepSeekClient:
    """Async DeepSeek Search & Fetch client. Raises :class:`DeepSeekError` subclasses, never returns error dicts."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        search_timeout: float = 30.0,
        fetch_timeout: float = 60.0,
        max_retries: int = 2,
        backoff_base: float = 0.5,
        backoff_cap: float = 8.0,
        max_response_bytes: int = _DEFAULT_MAX_RESPONSE_BYTES,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._api_key = _validate_api_key(api_key)
        self._base_url = validate_base_url(base_url)
        self._search_timeout = _validate_float(search_timeout, name="search_timeout", positive=True)
        self._fetch_timeout = _validate_float(fetch_timeout, name="fetch_timeout", positive=True)
        self._max_retries = _validate_int(max_retries, name="max_retries", minimum=0)
        self._backoff_base = _validate_float(backoff_base, name="backoff_base", positive=False)
        self._backoff_cap = _validate_float(backoff_cap, name="backoff_cap", positive=False)
        self._max_response_bytes = _validate_int(max_response_bytes, name="max_response_bytes", minimum=1)
        self._transport = transport
        self._sleep = sleep
        self._http: httpx.AsyncClient | None = None
        self._closed = False

    @classmethod
    def from_env(cls, env_var: str = API_KEY_ENV, **kwargs: Any) -> DeepSeekClient:
        return cls(os.getenv(env_var, ""), **kwargs)

    def __repr__(self) -> str:
        return f"DeepSeekClient(base_url={self._base_url!r}, api_key='***')"

    async def __aenter__(self) -> DeepSeekClient:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the HTTP client. Terminal: later requests raise instead of silently reopening a connection."""
        self._closed = True
        http = self._http
        self._http = None
        if http is not None:
            await http.aclose()

    def _client(self) -> httpx.AsyncClient:
        if self._closed:
            raise RuntimeError("DeepSeekClient is closed")
        if self._http is None:
            self._http = httpx.AsyncClient(
                base_url=self._base_url,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Accept": "application/json",
                    "User-Agent": f"hermes-deepseek-search/{__version__}",
                },
                transport=self._transport,
            )
        return self._http

    async def search(
        self,
        query: str,
        *,
        count: int = 10,
        need_content: bool = False,
        ori_question: str | None = None,
        localization: str | None = None,
    ) -> SearchResponse:
        q, truncated = validate_query(query)
        payload: dict[str, Any] = {"query": q, "count": clamp_count(count), "need_content": bool(need_content)}
        if (oq := validate_ori_question(ori_question)) is not None:
            payload["ori_question"] = oq
        if (loc := validate_localization(localization)) is not None:
            payload["localization"] = loc
        data = await self._post(_SEARCH_PATH, payload, label=_SEARCH_LABEL, request_timeout=self._search_timeout)
        if isinstance(data, dict):
            raw = data.get("results")
            if raw is None:
                raw = []
        elif data == []:
            raw = []
        else:
            raw = None
        if not isinstance(raw, list):
            raise ResponseParseError(f"{_SEARCH_LABEL} response has no 'results' list.")
        results = [
            SearchResult.from_api(item)
            for item in raw
            if isinstance(item, dict) and isinstance(url := item.get("url"), str) and url.strip()
        ]
        logger.debug(
            "DeepSeek Search '%s': %d results (from %d raw, count %d%s)",
            q,
            len(results),
            len(raw),
            payload["count"],
            ", query truncated" if truncated else "",
        )
        return SearchResponse(query=q, query_truncated=truncated, results=results)

    async def fetch(self, url: str) -> FetchResult:
        u = validate_url(url)
        data = await self._post(_FETCH_PATH, {"url": u}, label=_FETCH_LABEL, request_timeout=self._fetch_timeout)
        if not isinstance(data, dict):
            raise ResponseParseError(f"{_FETCH_LABEL} response is not a JSON object.")
        raw_title = data.get("title")
        raw_content = data.get("content")
        if raw_title is not None and not isinstance(raw_title, str):
            raise ResponseParseError(f"{_FETCH_LABEL} response 'title' must be a string.")
        if raw_content is not None and not isinstance(raw_content, str):
            raise ResponseParseError(f"{_FETCH_LABEL} response 'content' must be a string.")
        page = FetchResult(url=u, title=raw_title or "", content=raw_content or "")
        logger.debug("DeepSeek Fetch '%s': %d chars", u, len(page.content))
        return page

    async def _post(self, path: str, payload: dict[str, Any], *, label: str, request_timeout: float) -> Any:
        attempt = 0
        while True:
            err: DeepSeekError
            try:
                async with self._client().stream("POST", path, json=payload, timeout=request_timeout) as resp:
                    if resp.status_code == 200:
                        raw = await _read_limited(resp, self._max_response_bytes, label=label)
                        try:
                            return json.loads(raw)
                        except (ValueError, UnicodeDecodeError) as exc:
                            raise ResponseParseError(f"Could not parse {label} response as JSON") from exc
                    raw_err = await _read_limited(resp, _MAX_ERROR_BODY_BYTES, label=label, truncate=True)
                    body = raw_err.decode(resp.encoding or "utf-8", errors="replace")
                    err = error_from_response(resp.status_code, body, resp.headers, label=label)
            except httpx.DecodingError as exc:  # a RequestError, not a TransportError: retrying will not help
                raise ResponseParseError(f"Could not decode {label} response: {exc}") from exc
            except httpx.TransportError as exc:
                err = NetworkError(f"Could not reach {label}: {exc}")
                err.__cause__ = exc
            except httpx.HTTPError as exc:
                raise ResponseParseError(f"Unexpected {label} HTTP error: {exc}") from exc
            if not err.retryable or attempt >= self._max_retries:
                if err.retryable:
                    logger.warning("%s giving up after %d attempt(s): %s", label, attempt + 1, err)
                raise err
            delay = backoff_delay(
                attempt,
                base=self._backoff_base,
                cap=self._backoff_cap,
                retry_after=getattr(err, "retry_after", None),
            )
            logger.warning(
                "%s attempt %d/%d failed (%s); retrying in %.2fs",
                label,
                attempt + 1,
                self._max_retries + 1,
                err,
                delay,
            )
            await self._sleep(delay)
            attempt += 1
