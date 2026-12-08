"""Web search fallback through Tavily (free tier).

Privacy note: only the question text is sent to Tavily, never document contents. Results come
back in the same shape as retrieved chunks, so the answer/citation code treats them the same
way (the 'file name' is the page title; the URL is kept in `url`).
"""
from functools import lru_cache
from urllib.parse import urlparse

import httpx

from app.config import get_settings

TAVILY_URL = "https://api.tavily.com/search"


class WebSearchError(Exception):
    pass


class TavilySearch:
    def __init__(self, api_key: str, max_results: int = 4, timeout: float = 20.0):
        self.api_key, self.max_results, self.timeout = api_key, max_results, timeout

    def search(self, query: str) -> list[dict]:
        try:
            r = httpx.post(TAVILY_URL, timeout=self.timeout,
                           headers={"Authorization": f"Bearer {self.api_key}"},
                           json={"query": query[:400], "max_results": self.max_results,
                                 "search_depth": "basic"})
            r.raise_for_status()
            results = r.json().get("results", [])
        except (httpx.HTTPError, ValueError) as e:
            raise WebSearchError(f"web search failed: {e.__class__.__name__}") from e
        return [{
            "chunk_id": x["url"], "url": x["url"], "page": None, "section": None,
            "file_name": (x.get("title") or urlparse(x["url"]).netloc)[:80],
            "text": (x.get("content") or "")[:900], "score": float(x.get("score") or 0.0),
        } for x in results if x.get("url") and x.get("content")]


@lru_cache
def get_web_search() -> TavilySearch | None:
    """None when no key is configured: the agent then simply has no web fallback."""
    key = get_settings().tavily_api_key
    return TavilySearch(key) if key else None
