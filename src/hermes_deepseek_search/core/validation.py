"""Local request validation mirroring the DeepSeek API limits (rejects before spending a request)."""

from __future__ import annotations

import ipaddress
from urllib.parse import urlsplit

from hermes_deepseek_search.core.errors import ValidationError

MAX_QUERY_CHARS = 128
MAX_ORI_QUESTION_CHARS = 128
MIN_COUNT = 1
MAX_COUNT = 50
MAX_URL_CHARS = 8192
_URL_PREVIEW_CHARS = 200
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def validate_query(query: str) -> tuple[str, bool]:
    """Collapse whitespace and fit ``query`` into 128 Unicode chars → ``(query, truncated)``.

    Over-long queries are cut at the last space when that keeps at least half the budget
    (so words/operators are not split), else hard-cut. Empty/whitespace-only raises.
    """
    q = " ".join((query or "").split())
    if not q:
        raise ValidationError("Search query must not be empty or whitespace only.")
    if len(q) <= MAX_QUERY_CHARS:
        return q, False
    cut = q[:MAX_QUERY_CHARS]
    space = cut.rfind(" ")
    if space >= MAX_QUERY_CHARS // 2:
        cut = cut[:space]
    return cut.rstrip(), True


def clamp_count(count: int) -> int:
    """Coerce to int and clamp into 1..50."""
    if isinstance(count, bool) or (isinstance(count, float) and not count.is_integer()):
        raise ValidationError(f"count must be an integer between {MIN_COUNT} and {MAX_COUNT}.")
    try:
        n = int(count)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(f"count must be an integer between {MIN_COUNT} and {MAX_COUNT}.") from exc
    return max(MIN_COUNT, min(n, MAX_COUNT))


def validate_ori_question(ori_question: str | None) -> str | None:
    """Optional hint: blank → None, over-long → hard-cut to 128 chars (never rejected)."""
    if ori_question is None:
        return None
    q = " ".join(ori_question.split())
    return q[:MAX_ORI_QUESTION_CHARS] or None


def validate_localization(localization: str | None) -> str | None:
    """Optional IP address used to localize results; blank → None, invalid → ValidationError."""
    if localization is None:
        return None
    if not isinstance(localization, str):
        raise ValidationError(f"localization must be an IP address, got {localization!r}.")
    value = localization.strip()
    if not value:
        return None
    try:
        addr = ipaddress.ip_address(value)
    except ValueError as exc:
        raise ValidationError(f"localization must be an IP address, got {value!r}.") from exc
    if "%" in value or getattr(addr, "scope_id", None):
        raise ValidationError(f"localization must not include a zone ID, got {value!r}.")
    return value


def _safe_url_preview(u: str) -> str:
    """Redact any userinfo in the authority section before cutting a preview for error messages."""
    sep = u.find("://")
    start = sep + 3 if sep != -1 else 0
    end = len(u)
    for ch in ("/", "?", "#"):
        idx = u.find(ch, start)
        if idx != -1 and idx < end:
            end = idx
    at = u.rfind("@", start, end)
    if at != -1:
        u = f"{u[:start]}***{u[at:]}"
    return u[:_URL_PREVIEW_CHARS]


def validate_url(url: str) -> str:
    """http(s) URL with a host, no userinfo, valid port, ≤ 8192 chars → stripped URL."""
    if url is None or url == "":
        raise ValidationError("URL must not be empty.")
    if not isinstance(url, str):
        raise ValidationError("URL must be a string.")
    u = url.strip()
    if not u:
        raise ValidationError("URL must not be empty.")
    if len(u) > MAX_URL_CHARS:
        raise ValidationError(f"URL is longer than {MAX_URL_CHARS} characters.")
    preview = _safe_url_preview(u)
    if any(c.isspace() or not c.isprintable() for c in u):
        raise ValidationError(f"URL must not contain whitespace or control characters: {preview!r}.")
    try:
        parts = urlsplit(u)
        host = parts.hostname
        _ = parts.port
        has_userinfo = parts.username is not None or parts.password is not None
    except ValueError as exc:  # e.g. unterminated IPv6 literal, invalid/out-of-range port
        raise ValidationError(f"URL is malformed: {preview!r}.") from exc
    if has_userinfo:
        raise ValidationError("URL must not contain a username or password.")
    if parts.scheme.lower() not in ("http", "https"):
        raise ValidationError(f"Only http/https URLs can be fetched, got {preview!r}.")
    if not host:
        raise ValidationError(f"URL has no host: {preview!r}.")
    return u


def validate_base_url(base_url: str) -> str:
    """API endpoint that receives the Bearer key: https (plain http only for loopback), a host, no userinfo,
    valid port, no query/fragment, no whitespace → URL without trailing slash. Messages never echo the URL."""
    if not isinstance(base_url, str):
        raise ValidationError("base_url must be an https:// URL with a host.")
    u = base_url.strip().rstrip("/")
    try:
        parts = urlsplit(u)
        host = (parts.hostname or "").lower()
        _ = parts.port
        has_userinfo = parts.username is not None or parts.password is not None
    except ValueError as exc:
        raise ValidationError("base_url is not a valid URL.") from exc
    scheme = parts.scheme.lower()
    if not host or scheme not in ("https", "http") or any(c.isspace() or not c.isprintable() for c in u):
        raise ValidationError("base_url must be an https:// URL with a host.")
    if has_userinfo:
        raise ValidationError("base_url must not contain a username or password.")
    if parts.query or parts.fragment:
        raise ValidationError("base_url must not contain a query string or fragment.")
    if scheme == "http" and host not in _LOOPBACK_HOSTS:
        raise ValidationError(
            "base_url must use https:// (plain http is only allowed for localhost); it carries the API key."
        )
    return u
