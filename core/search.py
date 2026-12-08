"""DuckDuckGo news search shared by the main page and Latest News.

Uses the ``ddgs`` package (the renamed successor of ``duckduckgo-search``); the old
package is still accepted if it is the only one installed. Results are untrusted:
fields are coerced to plain strings and length-limited here, and must still be
escaped when rendered.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import threading
import time
from collections import OrderedDict
from typing import Any, Iterable, Optional

try:
    from ddgs import DDGS

    DDG_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    try:
        from duckduckgo_search import DDGS  # legacy package name

        DDG_AVAILABLE = True
    except ImportError:
        DDGS = None  # type: ignore[assignment]
        DDG_AVAILABLE = False

from core.config import Settings, get_settings
from core.ratelimit import RateLimiter

logger = logging.getLogger("news_detector.search")

SEARCH_TIMEOUT_SECONDS = 10
MAX_QUERY_CHARS = 200
MAX_RESULTS_LIMIT = 10
SEARCH_CACHE_TTL_SECONDS = 10 * 60
_SEARCH_CACHE_SIZE = 64
_FIELDS = ("title", "body", "url", "source", "date")
# Longest value kept per field; a longer URL is dropped rather than cut.
FIELD_LIMITS = {"title": 300, "body": 1000, "url": 2048, "source": 100, "date": 60}

_GLOBAL_LIMITER = RateLimiter(0)
_CACHE_LOCK = threading.Lock()
_SEARCH_CACHE: "OrderedDict[tuple[str, int], tuple[float, list]]" = OrderedDict()


class SearchError(Exception):
    """A news search failed. ``user_message`` is UI-safe."""

    def __init__(self, user_message: str, *, kind: str = "unknown") -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.kind = kind


def article_id(item: dict) -> str:
    """Stable identity for a story: its URL, or title+body when there is no URL."""
    basis = (item.get("url") or "").strip() or (
        f"{item.get('title', '')}\n{item.get('body', '')}"
    )
    return hashlib.sha1(basis.encode("utf-8", "ignore")).hexdigest()[:16]


def normalize_results(raw_items: Iterable[Any]) -> list[dict]:
    """Keep well-formed stories, coerce fields to str, and drop duplicates."""
    results: list[dict] = []
    seen: set[str] = set()
    for raw in raw_items or []:
        if not isinstance(raw, dict):
            continue
        item = {name: " ".join(str(raw.get(name) or "").split()) for name in _FIELDS}
        for name, limit in FIELD_LIMITS.items():
            if len(item[name]) > limit:
                item[name] = "" if name == "url" else item[name][: limit - 1].rstrip() + "…"
        if not item["title"] and not item["url"]:
            continue
        item["id"] = article_id(item)
        if item["id"] in seen:
            continue
        seen.add(item["id"])
        results.append(item)
    return results


def clear_search_cache() -> None:
    with _CACHE_LOCK:
        _SEARCH_CACHE.clear()


def reset_rate_limits() -> None:
    _GLOBAL_LIMITER.reset()


def search_news(query: str, max_results: int = 6, *,
                settings: Optional[Settings] = None) -> list[dict]:
    """Search recent news. Raises SearchError with a UI-safe message.

    Identical searches within SEARCH_CACHE_TTL_SECONDS reuse the earlier results;
    real searches are limited by a process-wide rate limit.
    """
    if not DDG_AVAILABLE:
        raise SearchError(
            "News search is unavailable because the 'ddgs' package is not installed.",
            kind="unavailable",
        )
    query = " ".join((query or "").split())[:MAX_QUERY_CHARS]
    if not query:
        raise SearchError("Please enter a topic to search for.", kind="empty_query")
    max_results = max(1, min(int(max_results), MAX_RESULTS_LIMIT))

    key = (query.lower(), max_results)
    with _CACHE_LOCK:
        entry = _SEARCH_CACHE.get(key)
        if entry and time.monotonic() - entry[0] < SEARCH_CACHE_TTL_SECONDS:
            return copy.deepcopy(entry[1])

    settings = settings or get_settings()
    if _GLOBAL_LIMITER.acquire(settings.global_searches_per_minute):
        logger.warning("Global search rate limit reached")
        raise SearchError("The app is handling too many news searches right now. Please "
                          "wait a minute and try again.", kind="rate_limited")

    try:
        with DDGS(timeout=SEARCH_TIMEOUT_SECONDS) as ddgs:
            raw = ddgs.news(query, max_results=max_results) or []
    except Exception as exc:
        name = type(exc).__name__
        logger.warning("News search failed: %s", name)
        if "ratelimit" in name.lower():
            raise SearchError(
                "The news search service is limiting requests right now. Please wait a "
                "minute and try again.",
                kind="rate_limit",
            ) from exc
        if "timeout" in name.lower():
            raise SearchError("The news search took too long. Please try again.",
                              kind="timeout") from exc
        raise SearchError("The news search service did not respond. Please try again.",
                          kind="failed") from exc
    results = normalize_results(raw)[:max_results]
    if results:  # an empty answer may be transient, so it is not reused
        with _CACHE_LOCK:
            _SEARCH_CACHE[key] = (time.monotonic(), copy.deepcopy(results))
            _SEARCH_CACHE.move_to_end(key)
            while len(_SEARCH_CACHE) > _SEARCH_CACHE_SIZE:
                _SEARCH_CACHE.popitem(last=False)
    return results
