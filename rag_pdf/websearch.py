"""Web search, used when the document has no answer (see ChatSession).

The default searcher uses the ``ddgs`` package, a metasearch over DuckDuckGo, Wikipedia
and other engines: it needs no API key. Results are short snippets with their page title
and URL; pages themselves are never downloaded, so the app makes no requests to the
sites behind the results.

Search results are untrusted text, like document passages: prompts.web_answer wraps
them in tags and tells the model to treat them as data.
"""

import logging
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse

from .errors import WebSearchError
from .logging_utils import timed

logger = logging.getLogger(__name__)


@dataclass
class WebResult:
    title: str
    url: str
    snippet: str


class WebSearcher(Protocol):
    """Anything that turns a query into results. Tests pass a fake."""

    def search(self, query: str, max_results: int) -> list[WebResult]: ...


def _is_web_url(url: str) -> bool:
    """Only http(s) links reach the UI: a javascript: or data: URL would be a hazard."""
    return urlparse(url).scheme in {"http", "https"}


class DuckDuckGoSearcher:
    """Text search via ``ddgs``, with a timeout. Any failure, including a missing
    ``ddgs`` package, becomes ``WebSearchError``, which the chat reports as a failed
    search instead of an error."""

    def __init__(self, timeout: float = 10.0, region: str = "us-en"):
        # region must be a real language-country pair: with "wt-wt" ("no region") ddgs
        # asks for wt.wikipedia.org, which doesn't exist, and the whole search fails
        self._timeout = timeout
        self._region = region

    def search(self, query: str, max_results: int) -> list[WebResult]:
        try:
            from ddgs import DDGS  # imported here so the rest of the app doesn't need it
        except ImportError as exc:
            logger.error("web search unavailable: the ddgs package is not installed")
            raise WebSearchError(
                "Web search needs the ddgs package: run pip install -e . and restart."
            ) from exc

        with timed() as t:
            try:
                rows = DDGS(timeout=int(self._timeout)).text(
                    query, region=self._region, safesearch="moderate", max_results=max_results
                )
            except Exception as exc:  # network, rate limit, engine changes: never fatal
                logger.warning("web search failed", extra={"error": repr(exc)})
                raise WebSearchError(f"The web search failed: {exc}") from exc
        results = [
            WebResult(
                title=str(row.get("title") or "").strip(),
                url=str(row.get("href") or "").strip(),
                snippet=str(row.get("body") or "").strip(),
            )
            for row in rows or []
        ]
        results = [r for r in results if r.snippet and _is_web_url(r.url)][:max_results]
        logger.info("web search", extra={"results": len(results), "latency_ms": t["ms"]})
        return results
