"""User-tunable provider settings (``plugins.entries.web-deepseek.settings.*`` in config.yaml)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from hermes_deepseek_search.core import DEFAULT_BASE_URL, ValidationError
from hermes_deepseek_search.core.validation import validate_base_url

logger = logging.getLogger(__name__)

_MIN_SCORE = 0.0
_MAX_SCORE = 3.0
_MIN_RETRIES = 0
_MAX_RETRIES = 5
_MIN_CONCURRENCY = 1
_MAX_CONCURRENCY = 25  # DeepSeek Fetch account QPS limit


def _validate_number(raw: Any, key: str, kind: type, *, lo: float, hi: float) -> Any:
    try:
        value = kind(raw)
    except (TypeError, ValueError, OverflowError) as exc:  # OverflowError: YAML `.inf` → int(float("inf"))
        raise ValidationError(f"web-deepseek setting {key}={raw!r} is not a valid {kind.__name__}") from exc
    if isinstance(raw, bool) or (kind is int and isinstance(raw, float) and not raw.is_integer()):
        raise ValidationError(f"web-deepseek setting {key}={raw!r} is not a valid {kind.__name__}")
    if not lo <= value <= hi:  # also rejects NaN, which fails every comparison
        raise ValidationError(f"web-deepseek setting {key}={raw!r} is outside {lo}..{hi}")
    return value


@dataclass(frozen=True, slots=True)
class ProviderSettings:
    min_rerank_score: float = 0.0  # drop search hits below this (0–3; 1.5+ = high quality per DeepSeek)
    max_retries: int = 2
    base_url: str = DEFAULT_BASE_URL
    extract_concurrency: int = 5

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "min_rerank_score",
            _validate_number(self.min_rerank_score, "min_rerank_score", float, lo=_MIN_SCORE, hi=_MAX_SCORE),
        )
        object.__setattr__(
            self,
            "max_retries",
            _validate_number(self.max_retries, "max_retries", int, lo=_MIN_RETRIES, hi=_MAX_RETRIES),
        )
        object.__setattr__(
            self,
            "base_url",
            validate_base_url(self.base_url if isinstance(self.base_url, str) else ""),
        )
        object.__setattr__(
            self,
            "extract_concurrency",
            _validate_number(
                self.extract_concurrency, "extract_concurrency", int, lo=_MIN_CONCURRENCY, hi=_MAX_CONCURRENCY
            ),
        )

    @classmethod
    def from_ctx(cls, ctx: Any) -> ProviderSettings:
        """Read each key via ``ctx.get_config``; a missing/invalid value falls back to its default with a warning.
        Hermes builds without ``get_config`` (pre-settings releases) get all defaults."""
        get = getattr(ctx, "get_config", None)
        if not callable(get):
            return cls()
        defaults = cls()
        return cls(
            min_rerank_score=_coerce(
                get, "min_rerank_score", defaults.min_rerank_score, float, lo=_MIN_SCORE, hi=_MAX_SCORE
            ),
            max_retries=_coerce(get, "max_retries", defaults.max_retries, int, lo=_MIN_RETRIES, hi=_MAX_RETRIES),
            base_url=_coerce_url(get, defaults.base_url),
            extract_concurrency=_coerce(
                get, "extract_concurrency", defaults.extract_concurrency, int, lo=_MIN_CONCURRENCY, hi=_MAX_CONCURRENCY
            ),
        )


def _coerce(get: Any, key: str, default: Any, kind: type, *, lo: float, hi: float) -> Any:
    raw = get(key, default)
    try:
        return _validate_number(raw, key, kind, lo=lo, hi=hi)
    except ValidationError as exc:
        logger.warning("%s; using %r", exc, default)
        return default


def _coerce_url(get: Any, default: str) -> str:
    """``base_url`` receives the API key: https only (http for localhost), no credentials in the URL. The raw
    value is never logged because it may embed a password."""
    raw = get("base_url", default)
    try:
        url = validate_base_url(raw if isinstance(raw, str) else "")
    except ValidationError as exc:
        logger.warning("web-deepseek setting base_url=<hidden> is invalid (%s); using %r", exc, default)
        return default
    host = urlsplit(url).hostname
    if host != urlsplit(default).hostname:
        logger.warning("web-deepseek setting base_url points at %s — the DeepSeek API key is sent there", host)
    return url
