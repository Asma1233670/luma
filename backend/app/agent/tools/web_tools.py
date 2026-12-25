"""Live web search for current facts, using Tavily.

The tool is deliberately narrow: it searches, cleans the snippets and returns a
small, spoken-friendly structure. Luma composes the answer in her own voice and
names the source; URLs are never read aloud. Nothing from a search is written to
the graph.
"""
from __future__ import annotations

import html
import logging
import re
import threading
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Literal
from urllib.parse import urlparse

import httpx
from agents import RunContextWrapper

from backend.app.agent.context import LumaContext
from backend.app.agent.tools.base import ToolError, luma_tool
from backend.app.config import country_for_timezone, settings

log = logging.getLogger(__name__)

_ENDPOINT = "https://api.tavily.com/search"
_MAX_QUERY = 400
_MAX_SNIPPET = 400
_FRESHNESS = ("day", "week", "month", "year")
_TOPICS = ("general", "news")

_TAGS = re.compile(r"<[^>]+>")
_CHUNK = re.compile(r"</?chunk[^>]*>", re.IGNORECASE)
_ELLIPSIS = re.compile(r"\[\.\.\.\]")
_WHITESPACE = re.compile(r"\s+")


class _SearchCache:
    """A tiny in-memory cache so a repeated question does not spend more credits."""

    def __init__(self, max_items: int = 100, ttl_seconds: float | None = None) -> None:
        self.max_items = max_items
        self.ttl = timedelta(seconds=(ttl_seconds if ttl_seconds is not None
                                      else settings.web_search_cache_seconds))
        self._items: OrderedDict[tuple, tuple[dict, datetime]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple) -> dict | None:
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            value, expires = item
            if datetime.now(timezone.utc) > expires:
                self._items.pop(key, None)
                return None
            self._items.move_to_end(key)
            return value

    def put(self, key: tuple, value: dict) -> None:
        with self._lock:
            self._items[key] = (value, datetime.now(timezone.utc) + self.ttl)
            self._items.move_to_end(key)
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


_cache = _SearchCache()


def _clean(text: object) -> str:
    """Remove HTML and Tavily chunk markers, leaving plain spoken text."""
    if not text:
        return ""
    value = html.unescape(str(text))
    value = _CHUNK.sub(" ", value)
    value = _TAGS.sub(" ", value)
    value = _ELLIPSIS.sub(" ", value)
    return _WHITESPACE.sub(" ", value).strip()


def _source(url: str) -> str:
    host = (urlparse(url).netloc or "").lower()
    return host[4:] if host.startswith("www.") else host or "web"


def _error_message(status: int) -> str:
    if status in (429, 432, 433):
        return ("The web search quota or rate limit was reached. Tell the user "
                "you could not check right now.")
    if status == 401:
        return "Web search is not configured correctly."
    if status == 434:
        return ("The web search service is busy. Try once, then tell the user "
                "you could not check.")
    return f"Web search failed with status {status}. Tell the user you could not check."


def _post(payload: dict) -> dict:
    if not settings.tavily_api_key.strip():
        raise ToolError("Web search is not configured.")
    headers = {
        "Authorization": f"Bearer {settings.tavily_api_key.strip()}",
        "Content-Type": "application/json",
    }
    try:
        with httpx.Client(timeout=settings.web_search_timeout) as client:
            response = client.post(_ENDPOINT, json=payload, headers=headers)
    except httpx.TimeoutException as exc:
        raise ToolError("The web search timed out. Tell the user you could not check right now.") from exc
    except httpx.HTTPError as exc:
        raise ToolError("The web search could not be reached. Tell the user you could not check right now.") from exc
    if response.status_code != 200:
        raise ToolError(_error_message(response.status_code))
    try:
        return response.json()
    except ValueError as exc:
        raise ToolError("The web search returned an unreadable response.") from exc


def _normalise(items: object) -> list[dict]:
    results: list[dict] = []
    seen: set[str] = set()
    for item in items or []:  # type: ignore[union-attr]
        if not isinstance(item, dict):
            continue
        url = (item.get("url") or "").strip()
        if not url or url in seen:
            continue
        snippet = _clean(item.get("content"))[:_MAX_SNIPPET]
        if not snippet:
            continue
        seen.add(url)
        results.append({
            "title": _clean(item.get("title"))[:200] or "Untitled",
            "snippet": snippet,
            "source": _source(url),
            "url": url,
            "date": item.get("published_date"),
        })
    return results


def _payload(query: str, topic: str, freshness: str | None, limit: int) -> dict:
    payload = {
        "query": query,
        "search_depth": "basic",
        "max_results": limit,
        "topic": topic,
        "include_answer": False,
        "include_raw_content": False,
        "include_published_date": True,
        "safe_search": True,
        "include_usage": True,
    }
    if freshness in _FRESHNESS:
        payload["time_range"] = freshness
    country = settings.web_search_country or country_for_timezone(settings.timezone)
    if country:
        payload["country"] = country
    return payload


@luma_tool
def web_search(ctx: RunContextWrapper[LumaContext], query: str,
                topic: Literal["general", "news"] = "general",
                freshness: Literal["day", "week", "month", "year"] | None = None,
                limit: int = 5) -> dict:
    """Search the live web for current information, such as news, weather, prices or scores.

    Use this when the user asks you to search or look something up, or when the answer
    changes over time. Do not use it for the user's own memories, identity questions or
    camera questions. The answer must come from the returned snippets.

    Args:
        query: The factual question to search. Keep it short. Never include the user's
            name, address or other personal details.
        topic: "news" for current events, otherwise "general".
        freshness: Restrict results to the day, week, month or year when recency matters.
        limit: How many results to return, from 1 to 10.
    """
    text = _clean(query)[:_MAX_QUERY]
    if not text:
        return {"error": "The search query is empty."}
    limit = max(1, min(10, int(limit or 5)))
    if topic not in _TOPICS:
        topic = "general"
    if freshness not in _FRESHNESS:
        freshness = None

    key = (text.casefold(), topic, freshness, limit)
    cached = _cache.get(key)
    if cached is not None:
        return cached

    try:
        data = _post(_payload(text, topic, freshness, limit))
    except ToolError as exc:
        return {"error": str(exc)}
    except Exception:
        log.exception("unexpected web search failure")
        return {"error": "The web search failed. Tell the user you could not check right now."}

    results = _normalise(data.get("results"))[:limit]
    output = {
        "query": text,
        "results": results,
        "credits": (data.get("usage") or {}).get("credits"),
    }
    if not results:
        output["notice"] = "No useful results. Tell the user you could not find it."
    _cache.put(key, output)
    # Never log the query: it may contain private or medical details.
    log.info("web_search query_chars=%d results=%d credits=%s",
             len(text), len(results), output["credits"])
    return output
